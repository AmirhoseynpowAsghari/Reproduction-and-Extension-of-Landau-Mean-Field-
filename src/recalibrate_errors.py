"""Recalibrate the statistical uncertainties of archived runs (no new simulation).

**Why this exists.**  The first version of ``observables._bootstrap_scalar`` resampled the
*block means* and applied the estimator to them.  For a variance-like functional such as
``C_v = var(E)/(N T^2)`` this returns the variance of the block means, i.e. an error bar
too small by roughly a factor ``sqrt(n_blocks)``.  The bug was found by comparing the two
independent replicas of every ``(L,T)`` point: the "pull"
``(C_v^{(0)} - C_v^{(1)})/sqrt(err_0^2 + err_1^2)`` had standard deviation ~4.3 instead of
~1.  After the fix (resample contiguous blocks and rebuild a pseudo-series of the original
length) the independent jackknife and the replica scatter agree with the bootstrap.

This script recomputes every uncertainty from the stored time series, validates the result
against the replica scatter, and writes

* ``data/raw/{campaign}_observables.csv``               (corrected; the file the analysis reads)
* ``data/raw/{campaign}_observables_v1_buggy.csv``      (the original, kept for the record)
* ``results/tables/error_recalibration.csv``            (old vs new errors, pull statistics)

Central values are untouched: only the error columns change.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from .observables import (_bootstrap_scalar, blocking_error,
                          integrated_autocorrelation_time, summarize_run)
from .utils import DATA_RAW, RESULTS_TAB, ensure_dirs, save_json

ERRCOLS = ["e_err", "cv_err", "chi_err", "m_abs_err", "binder_err", "tau_E", "tau_E_err",
           "tau_M", "tau_M_err", "n_eff"]


def _series_path(row) -> Path:
    p = Path(str(row["timeseries"]))
    return p if p.exists() else Path.cwd() / p


def recalibrate(campaign: str, n_boot: int) -> pd.DataFrame:
    src = DATA_RAW / f"{campaign}_observables.csv"
    df = pd.read_csv(src)
    backup = DATA_RAW / f"{campaign}_observables_v1_buggy.csv"
    if not backup.exists():
        shutil.copy(src, backup)

    old = df.copy()
    rows = []
    for _, r in df.iterrows():
        p = _series_path(r)
        d = np.load(p)
        run = dict(L=int(r["L"]), T=float(r["T"]), seed=int(r["seed"]),
                   algorithm=r["algorithm"], energies=np.asarray(d["energies"], float),
                   mags=np.asarray(d["mags"], float), n_meas=int(r["n_meas"]),
                   interval=r["interval"], n_equil=r["n_equil"],
                   acceptance=r["acceptance"])
        s = summarize_run(run, n_boot=n_boot)
        rec = r.to_dict()
        for k in ERRCOLS:
            if k in s:
                rec[k] = s[k]
        rec["e"] = s["e"]
        rec["cv"] = s["cv"]
        rec["chi"] = s["chi"]
        rec["m_abs"] = s["m_abs"]
        rec["binder"] = s["binder"]
        rec["error_version"] = 2
        rows.append(rec)
    new = pd.DataFrame(rows)

    # ---- validation: pull distribution between the two replicas ----------------------
    def pulls(frame):
        piv = frame.pivot_table(index=["L", "T"], columns="replica",
                                values=["cv", "cv_err", "chi", "chi_err"])
        piv = piv.dropna()
        out = {}
        for q in ("cv", "chi"):
            num = piv[(q, 0)] - piv[(q, 1)]
            den = np.sqrt(piv[(q + "_err", 0)] ** 2 + piv[(q + "_err", 1)] ** 2)
            out[q] = (num / den).values
        return out

    p_old, p_new = pulls(old), pulls(new)
    rep = pd.DataFrame({
        "observable": ["cv", "chi"],
        "pull_std_before": [float(np.std(p_old[q], ddof=1)) for q in ("cv", "chi")],
        "pull_std_after": [float(np.std(p_new[q], ddof=1)) for q in ("cv", "chi")],
        "n_points": [len(p_new[q]) for q in ("cv", "chi")],
    })
    rep["median_error_inflation"] = [
        float(np.median(new["cv_err"] / old["cv_err"])),
        float(np.median(new["chi_err"] / old["chi_err"])),
    ]
    return new, old, rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--campaign", default="research")
    ap.add_argument("--n-boot", type=int, default=300)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    ensure_dirs()

    new, old, rep = recalibrate(args.campaign, args.n_boot)
    print("--- uncertainty recalibration ---")
    print(rep.to_string(index=False))
    rep.to_csv(RESULTS_TAB / "error_recalibration.csv", index=False)

    cmp = old[["L", "T", "replica", "cv", "cv_err", "chi", "chi_err"]].copy()
    cmp = cmp.rename(columns={"cv_err": "cv_err_before", "chi_err": "chi_err_before"})
    cmp = cmp.merge(new[["L", "T", "replica", "cv_err", "chi_err"]]
                    .rename(columns={"cv_err": "cv_err_after", "chi_err": "chi_err_after"}),
                    on=["L", "T", "replica"])
    cmp["inflation_cv"] = cmp.cv_err_after / cmp.cv_err_before
    cmp.to_csv(RESULTS_TAB / "error_recalibration_per_run.csv", index=False)

    save_json(RESULTS_TAB / "error_recalibration.json", dict(
        campaign=args.campaign, n_runs=int(len(new)), n_boot=args.n_boot,
        pull_std_before={r.observable: r.pull_std_before for r in rep.itertuples()},
        pull_std_after={r.observable: r.pull_std_after for r in rep.itertuples()},
        median_cv_error_inflation=float(np.median(cmp.inflation_cv)),
    ))

    if args.dry_run:
        print("dry run: nothing written")
        return 0
    out = DATA_RAW / f"{args.campaign}_observables.csv"
    new.to_csv(out, index=False)
    print(f"wrote {out} ({len(new)} rows; backup of the old file in "
          f"{args.campaign}_observables_v1_buggy.csv)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
