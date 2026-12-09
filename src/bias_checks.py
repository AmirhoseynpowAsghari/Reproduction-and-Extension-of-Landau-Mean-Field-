"""Independent tests of the two things most likely to be wrong.

1. **Is WHAM biased?**  The multi-histogram equations are exact for a converged
   self-consistent solution, but the solver is iterative and the *bootstrap* error bars can
   be optimistic.  Here every WHAM peak height is compared with the peak of the same data
   evaluated by *direct* measurement (GPR on the simulated temperatures) for the lattice
   sizes where both exist.  A systematic offset larger than the statistical error means the
   reweighted curve is not trustworthy, and the corresponding rows are flagged in
   results/tables/wham_bias_check.csv.

2. **Is the bootstrap error right?**  Sokal's window, Flyvbjerg-Petersen blocking and a
   moving-block bootstrap should agree; their ratio is recorded per run, and the
   distribution of the ratio across the whole campaign is written to
   results/tables/error_estimator_check.csv.  A ratio systematically away from 1 reveals
   either over-correlated data (block length too short) or an over-conservative estimator.

Both checks are cheap and run on the archived data only.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .observables import blocking_error, integrated_autocorrelation_time
from .utils import DATA_RAW, RESULTS_TAB, ensure_dirs, save_json


def wham_bias(df_peaks: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in df_peaks.iterrows():
        if not np.isfinite(r.get("cv_peak_wham", np.nan)) or not r.get("wham_valid", 0):
            continue
        direct = r.get("cv_peak_primary", np.nan)
        err = r.get("cv_peak_wham_err", np.nan)
        diff = r["cv_peak_wham"] - direct
        rows.append(dict(
            L=int(r["L"]), T_peak_wham=r["T_peak_wham"], T_peak_direct=r["T_peak_primary"],
            cv_wham=r["cv_peak_wham"], cv_direct=direct, difference=diff,
            difference_over_err=diff / err if np.isfinite(err) and err > 0 else np.nan,
            ratio=r["cv_peak_wham"] / direct if direct else np.nan,
        ))
    df = pd.DataFrame(rows)
    if len(df):
        df["flag"] = np.where(np.abs(df.difference_over_err) > 3, "discrepant", "ok")
    return df


def error_estimators(df_raw: pd.DataFrame, max_runs: int = 60) -> pd.DataFrame:
    rows = []
    runs = df_raw.drop_duplicates(subset=["L", "T", "seed"]).head(max_runs)
    for _, r in runs.iterrows():
        p = Path(r["timeseries"])
        if not p.exists():
            p = Path.cwd() / r["timeseries"]
        if not p.exists():
            continue
        d = np.load(p)
        E = np.asarray(d["energies"], dtype=float)
        tau, tau_err, win = integrated_autocorrelation_time(E)
        n = E.size
        naive = np.std(E, ddof=1) / np.sqrt(n)
        block = blocking_error(E)
        # moving-block bootstrap with block length ~ n/(n/(2 tau)) = 2 tau samples
        nb = max(4, int(n / max(2.0 * tau, 1.0)))
        nb = min(nb, n // 2)
        rng = np.random.default_rng(int(r["seed"]) + 991)
        bm_size = max(1, n // nb)
        vals = []
        for _ in range(200):
            idx = rng.integers(0, n - bm_size, size=nb)
            vals.append(np.concatenate([E[i:i + bm_size] for i in idx]).mean())
        boot = float(np.std(vals, ddof=1))
        rows.append(dict(L=int(r["L"]), T=float(r["T"]), algorithm=r["algorithm"],
                         n_meas=n, tau_E=tau, tau_err=tau_err, window=win,
                         err_naive=naive, err_blocking=block, err_bootstrap=boot,
                         blocking_over_bootstrap=block / boot if boot else np.nan,
                         sqrt_2tau=float(np.sqrt(max(2 * tau, 1.0)))))
    df = pd.DataFrame(rows)
    if len(df):
        df["flag"] = np.where((df.blocking_over_bootstrap > 1.6)
                              | (df.blocking_over_bootstrap < 0.62), "check", "ok")
    return df


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--campaign", default="research")
    ap.add_argument("--max-runs", type=int, default=60)
    args = ap.parse_args(argv)
    ensure_dirs()

    peaks = pd.read_csv(RESULTS_TAB / "cv_peaks.csv")
    bias = wham_bias(peaks)
    bias.to_csv(RESULTS_TAB / "wham_bias_check.csv", index=False)
    print("--- WHAM vs direct peak height ---")
    print(bias.to_string(index=False) if len(bias) else "no valid WHAM rows")

    raw = pd.read_csv(DATA_RAW / f"{args.campaign}_observables.csv")
    errs = error_estimators(raw, max_runs=args.max_runs)
    errs.to_csv(RESULTS_TAB / "error_estimator_check.csv", index=False)
    print("\n--- error estimators ---")
    print(errs[["L", "T", "tau_E", "err_blocking", "err_bootstrap",
                "blocking_over_bootstrap", "flag"]].to_string(index=False))

    summary = dict(
        wham_rows=int(len(bias)),
        wham_discrepant=int((bias.flag == "discrepant").sum()) if len(bias) else 0,
        error_rows=int(len(errs)),
        error_flagged=int((errs.flag == "check").sum()) if len(errs) else 0,
        median_blocking_over_bootstrap=float(errs.blocking_over_bootstrap.median()) if len(errs) else None,
    )
    save_json(RESULTS_TAB / "bias_checks.json", summary)
    print("\n", summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
