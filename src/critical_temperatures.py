"""Comparison of the different finite-size critical temperatures (project section 7).

Four definitions are compared for each lattice size:

1. T_c^L (Landau): the temperature where the quadratic coefficient of the reconstructed
   finite-size free energy vanishes, A2(T_c^L, L) = 0 (paper definition).
2. T_peak^{Cv}(L): the temperature of the specific-heat maximum.
3. T_peak^{chi}(L): the temperature of the magnetic-susceptibility maximum.
4. T_c = 4.5115232(16): the thermodynamic-limit critical temperature.

For each pair we report Delta T(L) and fit Delta T(L) ~ L^{-p}.  For comparison we also
fit the conventional pseudocritical shift T_peak(L) - T_c ~ L^{-1/nu}, which must give
1/nu = 1.587 for the 3D Ising universality class.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from .finite_size_scaling import fit_delta_T, fit_pseudocritical, peak_uncertainties
from .ising_model import ISING_EXPONENTS, MEAN_FIELD_EXPONENTS, TC_REF
from .utils import DATA_PROC, RESULTS_TAB, ensure_dirs, save_json


def susceptibility_peaks(df: pd.DataFrame, smooth=True) -> pd.DataFrame:
    rows = []
    for L, g in df.groupby("L"):
        g = g.sort_values("T")
        # chi has a much weaker temperature dependence than Cv; refine with a local
        # parabola on a 3-point window around the maximum
        T, chi, e = g["T"].values, g.chi.values, g.chi_err.values
        i = int(np.argmax(chi))
        if 0 < i < len(T) - 1:
            p = np.polyfit(T[i - 1:i + 2], chi[i - 1:i + 2], 2)
            tp = -p[1] / (2 * p[0]) if p[0] < 0 else T[i]
            cp = np.polyval(p, tp)
        else:
            tp, cp = T[i], chi[i]
        r = peak_uncertainties(T, chi, e, seed=int(L) + 3, window=0.25)
        rows.append(dict(L=int(L), T_peak_chi=float(tp), T_peak_chi_spline=r["T_peak"],
                         T_peak_chi_err=r["T_peak_err"], chi_peak=float(cp),
                         chi_peak_err=r["Cv_peak_err"]))
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--thermo", default="research")
    args = ap.parse_args(argv)
    ensure_dirs()

    thermo = pd.read_csv(RESULTS_TAB / "thermo_summary.csv")
    peaks = pd.read_csv(RESULTS_TAB / "cv_peaks.csv")
    landau = pd.read_csv(RESULTS_TAB / "landau_fit_summary.csv")

    chi = susceptibility_peaks(thermo)
    peaks = peaks.merge(chi, on="L", how="left")

    tab = peaks[["L", "T_peak_primary", "T_peak_primary_err", "cv_peak_primary",
                 "cv_peak_primary_err", "fwhm", "T_peak_chi", "T_peak_chi_err",
                 "chi_peak", "chi_peak_err"]].merge(
        landau[["L", "TcL", "TcL_err"]], on="L", how="inner")
    tab = tab.rename(columns={"T_peak_primary": "T_peak_cv",
                              "T_peak_primary_err": "T_peak_cv_err",
                              "cv_peak_primary": "cv_peak",
                              "cv_peak_primary_err": "cv_peak_err"})
    tab["dT_landau_cv"] = (tab["TcL"] - tab["T_peak_cv"]).abs()
    tab["dT_landau_cv_err"] = np.sqrt(tab.TcL_err**2 + tab.T_peak_cv_err**2)
    tab["dT_landau_chi"] = (tab["TcL"] - tab["T_peak_chi"]).abs()
    tab["dT_landau_chi_err"] = np.sqrt(tab.TcL_err**2 + tab.T_peak_chi_err**2)
    tab["dT_cv_chi"] = (tab["T_peak_cv"] - tab["T_peak_chi"]).abs()
    tab["dT_cv_chi_err"] = np.sqrt(tab.T_peak_cv_err**2 + tab.T_peak_chi_err**2)
    tab["Tc_shift_cv"] = tab.T_peak_cv - TC_REF
    tab["Tc_shift_landau"] = tab.TcL - TC_REF
    tab["L^1/nu"] = tab.L ** (1.0 / ISING_EXPONENTS["nu"])
    tab.to_csv(RESULTS_TAB / "critical_temperatures.csv", index=False)
    print("--- critical temperatures ---")
    print(tab[["L", "TcL", "TcL_err", "T_peak_cv", "T_peak_cv_err", "T_peak_chi",
               "T_peak_chi_err", "dT_landau_cv", "dT_landau_cv_err"]].to_string(index=False))

    out = {}
    # Delta T(L) ~ L^-p for the two pairs, with and without an offset
    for name, col, ecol in (("landau_vs_cv", "dT_landau_cv", "dT_landau_cv_err"),
                            ("landau_vs_chi", "dT_landau_chi", "dT_landau_chi_err"),
                            ("cv_vs_chi", "dT_cv_chi", "dT_cv_chi_err")):
        for offset in (False, True):
            for drop in ([], [tab.L.min()], [tab.L.min(), sorted(tab.L.unique())[1]]):
                m = ~tab.L.isin(drop)
                r = fit_delta_T(tab.L.values[m], tab[col].values[m], tab[ecol].values[m],
                                with_offset=offset)
                key = f"{name}|offset={offset}|drop={'+'.join(map(str, drop)) or 'none'}"
                if r.get("ok", False):
                    out[key] = dict(params={k: float(v) for k, v in r["params"].items()},
                                    errs={k: float(v) for k, v in r["errs"].items()},
                                    chi2_red=float(r["chi2_red"]), dof=r["dof"],
                                    n_points=int(m.sum()))
                    print(f"  {key}: p = {r['params']['p']:.3f} +- {r['errs']['p']:.3f}"
                          f"  chi2/dof={r['chi2_red']:.2f}")

    # conventional pseudocritical shifts
    for name, col, ecol in (("cv", "T_peak_cv", "T_peak_cv_err"),
                            ("chi", "T_peak_chi", "T_peak_chi_err"),
                            ("landau", "TcL", "TcL_err")):
        r = fit_pseudocritical(tab.L.values, tab[col].values, tab[ecol].values,
                               Tc_fixed=TC_REF)
        if r.get("ok", False):
            out[f"shift_{name}|Tc_fixed"] = dict(params={k: float(v) for k, v in r["params"].items()},
                                                 errs={k: float(v) for k, v in r["errs"].items()},
                                                 chi2_red=float(r["chi2_red"]),
                                                 expected_1_over_nu=1.0 / ISING_EXPONENTS["nu"])
            print(f"  shift {name} (Tc fixed): nu = {r['params']['nu']:.4f} +- "
                  f"{r['errs']['nu']:.4f}   [1/nu = {1 / r['params']['nu']:.3f}, expected "
                  f"{1 / ISING_EXPONENTS['nu']:.3f}]")
        r2 = fit_pseudocritical(tab.L.values, tab[col].values, tab[ecol].values, Tc_fixed=None)
        if r2.get("ok", False):
            out[f"shift_{name}|free_Tc"] = dict(params={k: float(v) for k, v in r2["params"].items()},
                                                errs={k: float(v) for k, v in r2["errs"].items()},
                                                chi2_red=float(r2["chi2_red"]))
            print(f"  shift {name} (Tc free): Tc = {r2['params']['Tc']:.4f} +- "
                  f"{r2['errs']['Tc']:.4f}, nu = {r2['params']['nu']:.3f}")
    out["reference"] = dict(Tc=TC_REF, nu=ISING_EXPONENTS["nu"],
                            one_over_nu=1.0 / ISING_EXPONENTS["nu"],
                            mean_field_1_over_nu=1.0 / MEAN_FIELD_EXPONENTS["nu"])
    save_json(RESULTS_TAB / "delta_T_fits.json", out)

    # is Delta T consistent with the *difference* of two L^{-1/nu} laws?  Test the scaling
    # hypothesis Delta T = |A_Landau - A_Cv| L^{-1/nu} with the Ising exponent imposed.
    nu = ISING_EXPONENTS["nu"]
    for col, ecol in (("dT_landau_cv", "dT_landau_cv_err"), ("dT_landau_chi", "dT_landau_chi_err")):
        y = tab[col].values
        e = np.maximum(tab[ecol].values, 1e-9)
        x = tab.L.values ** (-1.0 / nu)
        w = 1.0 / e**2
        A = np.sum(w * x * y) / np.sum(w * x**2)
        A_err = 1.0 / np.sqrt(np.sum(w * x**2))
        chi2 = float(np.sum(w * (y - A * x) ** 2))
        out[f"fixed_nu_test|{col}"] = dict(p_imposed=1.0 / nu, amplitude=float(A),
                                           amplitude_err=float(A_err),
                                           chi2_red=chi2 / max(1, len(x) - 1))
        print(f"  {col} with p = 1/nu = {1/nu:.3f} imposed: amplitude = {A:.4f} +- {A_err:.4f}, "
              f"chi2/dof = {chi2 / max(1, len(x) - 1):.2f}")
    save_json(RESULTS_TAB / "delta_T_fits.json", out)

    np.savez_compressed(DATA_PROC / "critical_temperatures.npz",
                        L=tab.L.values, TcL=tab.TcL.values, TcL_err=tab.TcL_err.values,
                        T_peak_cv=tab.T_peak_cv.values, T_peak_cv_err=tab.T_peak_cv_err.values,
                        T_peak_chi=tab.T_peak_chi.values,
                        T_peak_chi_err=tab.T_peak_chi_err.values,
                        dT_landau_cv=tab.dT_landau_cv.values,
                        dT_landau_cv_err=tab.dT_landau_cv_err.values,
                        dT_landau_chi=tab.dT_landau_chi.values)
    print("\nwrote results/tables/critical_temperatures.csv, delta_T_fits.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
