"""Analysis of the specific-heat / thermodynamics campaign -> tables and processed data.

Produces (all under results/):
  tables/thermo_summary.csv              observables per (L, T)
  tables/cv_peaks.csv                    peak position/height/width per L (+ GPR)
  tables/cv_peak_fits.csv                Cv_max(L) scaling fits (with/without C_reg, w/ and w/o
                                         correction terms, small-L exclusions)
  tables/tc_scaling.csv                  T_peak(L) -> (Tc, nu) fits
  tables/delta_T.csv                     Delta T(L) = |T_c^L - T_peak|
  tables/algorithm_comparison.csv        Metropolis vs Wolff at the same (L, T)
  tables/validation_exact_L3.csv         MC vs exact enumeration
  data/processed/*.npz                   arrays needed by the figure scripts

The script is deliberately split into pure functions so that every number in the report can
be traced to one call.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .ising_model import (ISING_EXPONENTS, MEAN_FIELD_EXPONENTS, TC_REF,
                          exact_thermodynamics)
from .finite_size_scaling import (background_estimate, compare_scaling_hypotheses,
                                 fit_cv_peak_scaling, fit_delta_T, fit_pseudocritical,
                                 jackknife_fit, peak_table, peak_width,
                                 peak_uncertainties)
from .utils import DATA_PROC, DATA_RAW, RESULTS_TAB, ensure_dirs, save_json


# --------------------------------------------------------------------------------------
def _campaign_files(campaign: str) -> list[Path]:
    """Raw files belonging to one campaign *family* (main pass + top-up pass)."""
    out = []
    for c in (campaign, f"{campaign}_topup"):
        p = DATA_RAW / f"{c}_observables.csv"
        if p.exists():
            out.append(p)
    return out


def load_raw(campaign="research") -> pd.DataFrame:
    """All individual runs of the campaign family, including the top-up pass.

    The top-up pass exists because two analysis upgrades came after the first pass
    (underestimated C_v error bars and a temperature grid that missed the C_v maximum at
    L = 24, 32); see configs/research_topup.yaml.  Its replicas have different base
    seeds, so concatenating the two files simply adds independent replicas.
    """
    frames = []
    for p in _campaign_files(campaign):
        df = pd.read_csv(p)
        df["source_file"] = p.name
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["L"] = df["L"].astype(int)
    return df


def load_merged(campaign="research") -> pd.DataFrame:
    """Replica-combined observables, recomputed from all raw runs.

    Two campaigns contribute independent replicas of the same ``(L,T)``: the original pass
    and the top-up pass (see ``configs/research_topup.yaml``).  The raw rows are keyed on
    ``(L, T, replica)``, so the top-up replicas are labelled 0 and 1 again; when both files
    contribute a replica 0 they are still *different chains* and must both be kept.  We
    therefore key on ``(L, T, seed)`` before combining.
    """
    from .run_campaign import merge_replicas
    df = load_raw(campaign)
    df = df.drop_duplicates(subset=["L", "T", "seed"])          # drop re-analysis duplicates
    merged = merge_replicas(df)
    return merged.sort_values(["L", "T"]).reset_index(drop=True)


# --------------------------------------------------------------------------------------
# reweighted specific heat on a fine temperature grid
# --------------------------------------------------------------------------------------
def wham_curves(df_raw: pd.DataFrame, L: int, T_grid: np.ndarray, n_boot=100, seed=0):
    """Cv(T,L) on a fine grid from multi-histogram (WHAM) reweighting.

    All stored energy time series of lattice L (every replica and every simulated
    temperature) are combined into a density of states; see src/reweighting.py.
    Statistical uncertainties come from a multinomial bootstrap of each histogram.
    """
    from .reweighting import build_hist_pairs, cv_from_wham, wham_combined
    rows = []
    for _, row in df_raw[df_raw.L == L].iterrows():
        f = Path(row["timeseries"])
        if not f.exists():
            f = Path.cwd() / row["timeseries"]
        d = np.load(f, allow_pickle=False)
        rows.append(dict(T=float(d["T"]), energies=d["energies"]))
    pairs = build_hist_pairs(rows, L)
    w = wham_combined(pairs, L=L)
    if not w["converged"]:
        w = wham_combined(pairs, L=L, max_iter=20000, tol=1e-9)
    rng = np.random.default_rng(seed)
    r = cv_from_wham(w, L, T_grid, n_boot=n_boot, rng=rng, hist_pairs=pairs,
                     n_boot_iters=800)
    # figure of merit: fraction of temperatures with overlapping support
    overlap = w["overlap"]
    r.update(converged=w["converged"], iterations=w["iterations"],
             T_sources=np.array([t for t, _ in pairs]),
             overlap_frac=float(np.mean(overlap > 0)))
    return r


def peak_from_grid(T, cv, cv_err, T_lo=4.15, T_hi=4.85):
    """Peak of a smooth Cv(T) curve: parabola through the maximum and its neighbours."""
    sel = (T >= T_lo) & (T <= T_hi) & np.isfinite(cv)
    T, cv, e = T[sel], cv[sel], cv_err[sel]
    i = int(np.argmax(cv))
    if 0 < i < len(T) - 1:
        p = np.polyfit(T[i - 1:i + 2], cv[i - 1:i + 2], 2)
        if p[0] < 0:
            tp = -p[1] / (2 * p[0])
            if T[i - 1] <= tp <= T[i + 1]:
                return float(tp), float(np.polyval(p, tp)), int(i)
    return float(T[i]), float(cv[i]), int(i)


# --------------------------------------------------------------------------------------
# main analysis
# --------------------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--campaign", default="research")
    ap.add_argument("--n-boot", type=int, default=150)
    ap.add_argument("--wham-max-L", type=int, default=16,
                    help="largest lattice for which WHAM is solved; the equations do not "
                         "converge for L>=24 with the available statistics (documented in "
                         "results/tables/peak_methods.csv and the report)")
    args = ap.parse_args(argv)
    ensure_dirs()

    df = load_merged(args.campaign)
    raw = load_raw(args.campaign)
    print(f"loaded {len(df)} merged (L,T) points, {len(raw)} individual runs")

    # ---------------- 1. summary table -------------------------------------------------
    df.to_csv(RESULTS_TAB / "thermo_summary.csv", index=False)

    # ---------------- 2. peaks (measured points, spline + GPR) -------------------------
    from .gaussian_process import compare_peak_methods, gpr_peak
    peak_rows = peak_table(df)
    peaks = pd.DataFrame(peak_rows)
    # GPR refinement + classical methods on the same data
    gpr_rows = []
    for L, g in df.groupby("L"):
        g = g[(g["T"] > 4.0) & (g["T"] < 5.2)].sort_values("T")
        if len(g) < 6:
            continue
        res = compare_peak_methods(g, n_boot=args.n_boot, seed=int(L), gpr_boot=60)
        row = dict(L=int(L))
        for k, v in res.items():
            row[f"{k}_T_peak"] = v["T_peak"]
            row[f"{k}_T_peak_err"] = v["T_peak_err"]
            row[f"{k}_cv_peak"] = v["Cv_peak"]
            row[f"{k}_cv_peak_err"] = v["Cv_peak_err"]
        row["gpr_kernel"] = res["gpr"].get("kernel", "")
        gpr_rows.append(row)
    gpr_df = pd.DataFrame(gpr_rows)
    peaks = peaks.merge(gpr_df, on="L", how="left")
    peaks.to_csv(RESULTS_TAB / "cv_peaks.csv", index=False)
    print("\n--- specific-heat peaks ---")
    print(peaks[["L", "T_peak", "T_peak_err", "cv_peak", "cv_peak_err", "fwhm"]].to_string(index=False))

    # ---------------- 7b. fine-grid reweighting cross-check + primary peak -------------
    # Primary estimator: GPR on the directly measured points (section 2).  As an
    # independent cross-check we solve the multi-histogram (WHAM) equations for the
    # lattice sizes where the resulting density of states converges (L <= 16); the
    # agreement -- or lack of it -- is reported in results/tables/peak_methods.csv.
    arrays = {"Ls": np.array(sorted(df.L.unique()))}
    rg = np.arange(4.10, 4.851, 0.005)
    wham_rows = []
    for L in sorted(df.L.unique()):
        if L > args.wham_max_L:
            wham_rows.append(dict(L=int(L), wham_converged=0, wham_iterations=0,
                                  T_peak_wham=np.nan, T_peak_wham_err=np.nan,
                                  cv_peak_wham=np.nan, cv_peak_wham_err=np.nan,
                                  wham_valid=0))
            print(f"  WHAM L={L:3d}: skipped (above --wham-max-L={args.wham_max_L})")
            continue
        r = wham_curves(raw, L, rg, n_boot=args.n_boot, seed=int(L))
        ok = np.isfinite(r["cv"])
        if ok.sum() > 10:
            arrays[f"T_{L}"] = r["T"][ok]
            arrays[f"cv_{L}"] = r["cv"][ok]
            arrays[f"cv_err_{L}"] = r["cv_err"][ok]
        tp, cp, _ = peak_from_grid(r["T"], r["cv"], r["cv_err"])
        boots = r.get("boot")
        tp_err = cp_err = np.nan
        if boots is not None and np.isfinite(boots).any():
            tps, cps = [], []
            for b in range(boots.shape[0]):
                tb, cb, _ = peak_from_grid(r["T"], boots[b], r["cv_err"])
                if np.isfinite(tb):
                    tps.append(tb); cps.append(cb)
            tp_err = float(np.nanstd(tps, ddof=1)) if len(tps) > 2 else np.nan
            cp_err = float(np.nanstd(cps, ddof=1)) if len(cps) > 2 else np.nan
        wham_rows.append(dict(L=int(L), wham_converged=int(r["converged"]),
                              wham_iterations=int(r["iterations"]),
                              T_peak_wham=tp, T_peak_wham_err=tp_err,
                              cv_peak_wham=cp, cv_peak_wham_err=cp_err,
                              wham_valid=int(r["converged"] and np.isfinite(cp) and cp > 0.5)))
        print(f"  WHAM L={L:3d}: converged={r['converged']} Cv_max={cp:.4f} at T={tp:.4f}")
    np.savez_compressed(DATA_PROC / "reweighted_cv.npz", **arrays)
    whamdf = pd.DataFrame(wham_rows)
    peaks = peaks.merge(whamdf, on="L", how="left")
    # primary estimator: GPR on measured points; fall back to the spline estimate
    peaks["T_peak_primary"] = peaks["gpr_T_peak"].fillna(peaks["T_peak"])
    peaks["T_peak_primary_err"] = peaks["gpr_T_peak_err"].fillna(peaks["T_peak_err"])
    peaks["cv_peak_primary"] = peaks["gpr_cv_peak"].fillna(peaks["cv_peak"])
    peaks["cv_peak_primary_err"] = peaks["gpr_cv_peak_err"].fillna(peaks["cv_peak_err"])
    peaks.to_csv(RESULTS_TAB / "cv_peaks.csv", index=False)
    # method comparison table
    mcomp = peaks[["L", "T_peak", "T_peak_err", "cv_peak", "cv_peak_err",
                   "gpr_T_peak", "gpr_T_peak_err", "gpr_cv_peak", "gpr_cv_peak_err",
                   "T_peak_wham", "T_peak_wham_err", "cv_peak_wham", "cv_peak_wham_err",
                   "wham_converged", "wham_valid"]]
    mcomp.to_csv(RESULTS_TAB / "peak_methods.csv", index=False)

    # ---------------- 3. Cv_max(L) scaling --------------------------------------------
    fit_rows = []
    Ls = peaks["L"].values.astype(float)
    for tag, (ycol, ecol) in dict(gpr=("cv_peak_primary", "cv_peak_primary_err"),
                                  spline=("cv_peak", "cv_peak_err")).items():
        y = peaks[ycol].values
        e = peaks[ecol].fillna(np.nanmedian(peaks[ecol])).values
        for excl in ([], [8], [8, 12]):
            for corr in (False, True):
                r = fit_cv_peak_scaling(Ls, y, e, with_correction=corr, L_exclude=excl)
                if not r.get("ok", False):
                    continue
                fit_rows.append(dict(
                    estimator=tag, correction=int(corr),
                    excluded=";".join(map(str, excl)) or "none",
                    n_points=len(r["L_used"]), L_used=";".join(f"{x:.0f}" for x in r["L_used"]),
                    alpha_over_nu=r["alpha_over_nu"], alpha_over_nu_err=r["alpha_over_nu_err"],
                    A=r["params"]["A"], C_reg=r["params"]["C"],
                    b=r["params"].get("b", np.nan),
                    chi2_red=r["chi2_red"], aicc=r["aicc"], bic=r["bic"],
                    alpha_over_nu_ising=ISING_EXPONENTS["alpha"] / ISING_EXPONENTS["nu"],
                    alpha_over_nu_meanfield=0.0))
    fits = pd.DataFrame(fit_rows)
    fits.to_csv(RESULTS_TAB / "cv_peak_fits.csv", index=False)
    print("\n--- Cv_max(L) = C_reg + A L^(alpha/nu) ---")
    print(fits[["estimator", "correction", "excluded", "alpha_over_nu", "alpha_over_nu_err",
                "C_reg", "chi2_red"]].to_string(index=False))

    # ---------------- 3b. hypothesis comparison with an external background -------------
    # The regular background is interpolated from the measured Cv at T_bg = 4.9, i.e.
    # outside the finite-size rounding region, and is therefore independent of the fit
    # range.  Three background treatments are compared (none / measured / measured*2) so
    # that the sensitivity to C_reg is explicit rather than hidden in a free parameter
    # that is degenerate with the exponent.
    T_BG = 4.9
    bg_tables = []
    Larr = np.asarray(Ls, float)
    yarr = peaks["cv_peak_primary"].values
    earr = peaks["cv_peak_primary_err"].fillna(0.05).values
    bg_meas = []
    for L in Larr:
        g = df[df.L == int(L)].sort_values("T")
        if len(g) < 2:
            bg_meas.append(np.nan)
        else:
            bg_meas.append(float(np.interp(T_BG, g["T"].values, g.cv.values)))
    bg_meas = np.asarray(bg_meas)
    bg_err = np.full_like(bg_meas, 0.03)
    no_bg = np.zeros_like(bg_meas)
    bg_tables.append(dict(name="none", L=Larr, y=yarr, y_err=earr,
                          C_reg=no_bg, C_reg_err=np.zeros_like(bg_meas)))
    bg_tables.append(dict(name=f"measured_T{T_BG}", L=Larr, y=yarr, y_err=earr,
                          C_reg=bg_meas, C_reg_err=bg_err))
    bg_tables.append(dict(name=f"twice_measured_T{T_BG}", L=Larr, y=yarr, y_err=earr,
                          C_reg=2 * bg_meas, C_reg_err=2 * bg_err))
    hyp = {}
    for excl in ([], [8], [8, 12]):
        key = "exclude_" + (";".join(map(str, excl)) or "none")
        hyp[key] = compare_scaling_hypotheses(bg_tables, L_exclude=excl)
    save_json(RESULTS_TAB / "cv_scaling_hypotheses.json", hyp)
    print("\n--- hypothesis weights for the growth of Cv_max (external background) ---")
    for ekey, block in hyp.items():
        for bname, res in block.items():
            w = {k: v.get("akaike_weight") for k, v in res.items()
                 if isinstance(v, dict) and "akaike_weight" in v}
            n = res.get("free", {}).get("params", {}).get("n")
            print(f"  {ekey:14s} bg={bname:22s} free n={n if n is not None else float('nan'):.3f}"
                  f"  weights=" + ", ".join(f"{k}:{v:.2f}" for k, v in w.items()))

    # ---------------- 4. T_peak(L) -> Tc and nu ---------------------------------------
    tc_rows = []
    for excl in ([], [8], [8, 12]):
        m = np.ones(len(Ls), bool)
        for lx in excl:
            m &= Ls != lx
        for fixed in (None, TC_REF):
            r = fit_pseudocritical(Ls[m], peaks["T_peak_primary"].values[m],
                                   peaks["T_peak_primary_err"].fillna(0.01).values[m],
                                   Tc_fixed=fixed)
            if r.get("ok", False):
                row = dict(excluded=";".join(map(str, excl)) or "none",
                           Tc_fixed=("fixed" if fixed else "free"), n_points=int(m.sum()),
                           chi2_red=r["chi2_red"])
                row.update({k: v for k, v in r["params"].items()})
                row.update({f"{k}_err": v for k, v in r["errs"].items()})
                tc_rows.append(row)
    tcdf = pd.DataFrame(tc_rows)
    tcdf.to_csv(RESULTS_TAB / "tc_scaling_from_cv.csv", index=False)
    print("\n--- T_peak(L) = Tc + A L^(-1/nu) ---")
    if len(tcdf):
        print(tcdf.to_string(index=False))

    # ---------------- 5. algorithm comparison -----------------------------------------
    comp_rows = []
    for (L, T), g in raw.groupby(["L", "T"]):
        algos = g["algorithm"].unique()
        if len(algos) > 1:
            for a in algos:
                gg = g[g.algorithm == a]
                comp_rows.append(dict(L=L, T=T, algorithm=a, n_runs=len(gg),
                                      cv=gg.cv.mean(), cv_err=np.sqrt((gg.cv_err**2).sum()) / len(gg),
                                      chi=gg.chi.mean(), tau_E=gg.tau_E.mean(),
                                      cpu=gg.cpu_seconds.sum()))
    compdf = pd.DataFrame(comp_rows)
    compdf.to_csv(RESULTS_TAB / "algorithm_comparison.csv", index=False)

    # ---------------- 6. exact validation (L = 3) -------------------------------------
    if (raw.L == 3).any():
        ex = pd.DataFrame(exact_thermodynamics(3, sorted(raw[raw.L == 3].T.unique())))
        mc = raw[raw.L == 3].groupby("T", as_index=False).agg(
            e=("e", "mean"), cv=("cv", "mean"), cv_err=("cv_err", "mean"),
            chi=("chi", "mean"), m_abs=("m_abs", "mean"), binder=("binder", "mean"))
        val = ex.merge(mc, on="T", suffixes=("_exact", "_mc"))
        val.to_csv(RESULTS_TAB / "validation_exact_L3.csv", index=False)
        print("\n--- MC vs exact enumeration (L = 3) ---")
        print(val.to_string(index=False))

    # ---------------- 7. save processed arrays for the figures ------------------------
    np.savez_compressed(
        DATA_PROC / "thermo_arrays.npz",
        L=df.L.values, T=df["T"].values, cv=df.cv.values, cv_err=df.cv_err.values,
        chi=df.chi.values, chi_err=df.chi_err.values, e=df.e.values, e_err=df.e_err.values,
        m_abs=df.m_abs.values, m_abs_err=df.m_abs_err.values, binder=df.binder.values,
        tau_E=df.tau_E.values, tau_M=df.tau_M.values)
    peaks.to_csv(RESULTS_TAB / "cv_peaks.csv", index=False)
    np.savez_compressed(DATA_PROC / "peak_arrays.npz",
                        L=peaks.L.values, T_peak=peaks.T_peak_primary.values,
                        T_peak_err=peaks.T_peak_primary_err.values,
                        cv_peak=peaks.cv_peak_primary.values,
                        cv_peak_err=peaks.cv_peak_primary_err.values,
                        fwhm=peaks.fwhm.values)
    print("\nwrote results/tables/*.csv and data/processed/*.npz")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
