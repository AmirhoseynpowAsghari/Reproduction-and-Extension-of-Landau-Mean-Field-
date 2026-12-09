"""Reproduction of the paper's Landau analysis -> Tc^L, a0(L), b(L), b'(L), m_coex(T;L).

Outputs
-------
results/tables/landau_coefficients.csv     per (L, T): A2, A4, A6, m_coex with errors
results/tables/landau_fit_summary.csv      per L: Tc^L, a0, b, b' (paper Table II analogue)
results/tables/landau_scaling_fits.csv     FSS fits of Tc^L, a0, b, b' (paper Figs. 3,4,7)
results/tables/coexistence_curve.csv       T vs m for every L (paper Fig. 5)

The finite-size critical temperature is defined exactly as in the paper: the temperature
at which the *quadratic* Landau coefficient vanishes, A2(T_c^L, L) = 0 (paper Eq. 5 and
the discussion around Fig. 2 / Table II).
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from .finite_size_scaling import _model_tc, fit_power_law
from .ising_model import ISING_EXPONENTS, TC_REF
from .landau_analysis import fit_landau_temperature_series
from .utils import DATA_PROC, DATA_RAW, RESULTS_TAB, ensure_dirs, save_json


def load(campaign="landau") -> pd.DataFrame:
    df = pd.read_csv(DATA_RAW / f"{campaign}_landau.csv")
    df["L"] = df["L"].astype(int)
    return df


def combine(df: pd.DataFrame) -> pd.DataFrame:
    """Combine replicas of the same (L,T) with errors added in quadrature."""
    rows = []
    for (L, T), g in df.groupby(["L", "T"]):
        row = dict(L=int(L), T=float(T), n_runs=len(g))
        for c in ("A2", "A4", "A6", "m_coex"):
            row[c] = float(np.mean(g[c]))
        for c, e in (("A2", "A2_err"), ("A4", "A4_err"), ("A6", "A6_err"), ("m_coex", "m_coex_err")):
            row[e] = float(np.sqrt(np.sum(g[e] ** 2)) / len(g))
        row["chi2"] = float(g["chi2"].mean())
        row["algorithm"] = g["algorithm"].iloc[0]
        row["counts"] = int(g["counts"].sum())
        rows.append(row)
    out = pd.DataFrame(rows).sort_values(["L", "T"]).reset_index(drop=True)
    # inflate the error by the observed replica scatter when it is larger
    spread = df.groupby(["L", "T"])["A2"].std().reset_index().rename(columns={"A2": "A2_spread"})
    out = out.merge(spread, on=["L", "T"], how="left")
    big = out["A2_spread"].fillna(0) > out["A2_err"]
    out.loc[big, "A2_err"] = out.loc[big, "A2_spread"]
    return out


def fit_landau_per_lattice(df: pd.DataFrame, window=0.09) -> pd.DataFrame:
    rows = []
    for L, g in df.groupby("L"):
        g = g.sort_values("T")
        r = fit_landau_temperature_series(g["T"].values, g.A2.values, g.A2_err.values,
                                         g.A4.values, g.A4_err.values, window=window)
        r["L"] = int(L)
        r["n_temps_total"] = len(g)
        r["A2_zero_check"] = float(np.interp(r["TcL"], g["T"].values, g.A2.values))
        rows.append(r)
    return pd.DataFrame(rows).sort_values("L").reset_index(drop=True)


def fit_tc_scaling(tcdf: pd.DataFrame) -> dict:
    """Tc^L = Tc + L0 L^(-1/nu) (paper Eq. before Fig. 3)."""
    L = tcdf.L.values.astype(float)
    T = tcdf.TcL.values
    e = tcdf.TcL_err.values
    f = lambda x, Tc, A, nu: Tc + A * np.power(x, -1.0 / nu)
    popt, pcov = curve_fit(f, L, T, p0=[TC_REF, 5.0, 0.63], sigma=e, absolute_sigma=True,
                           maxfev=200000, bounds=([3.0, -100, 0.05], [6.0, 100, 5.0]))
    resid = (T - f(L, *popt)) / e
    out = dict(params=dict(Tc=popt[0], L0=popt[1], nu=popt[2]),
               errs=dict(zip(["Tc", "L0", "nu"], np.sqrt(np.abs(np.diag(pcov))))),
               chi2=float(np.sum(resid**2)), dof=int(len(L) - 3),
               chi2_red=float(np.sum(resid**2) / max(1, len(L) - 3)),
               reference_Tc=TC_REF, reference_nu=ISING_EXPONENTS["nu"])
    # robustness: drop the smallest lattice
    m = L > L.min()
    p2, c2 = curve_fit(f, L[m], T[m], p0=popt, sigma=e[m], absolute_sigma=True,
                       maxfev=200000, bounds=([3.0, -100, 0.05], [6.0, 100, 5.0]))
    out["drop_smallest"] = dict(params=dict(Tc=p2[0], L0=p2[1], nu=p2[2]),
                                errs=dict(zip(["Tc", "L0", "nu"],
                                              np.sqrt(np.abs(np.diag(c2))))))
    # fixed Tc = reference -> nu only
    f2 = lambda x, A, nu: TC_REF + A * np.power(x, -1.0 / nu)
    p3, c3 = curve_fit(f2, L, T, p0=[5.0, 0.63], sigma=e, absolute_sigma=True,
                       maxfev=200000, bounds=([-100, 0.05], [100, 5.0]))
    out["Tc_fixed"] = dict(params=dict(L0=p3[0], nu=p3[1]),
                           errs=dict(zip(["L0", "nu"], np.sqrt(np.abs(np.diag(c3))))))
    return out


def fit_coefficient_scalings(tcdf: pd.DataFrame) -> pd.DataFrame:
    """a0(L) = A L^(-(gamma-1)/nu), b(L) = B L^(-(gamma-2beta)/nu), b'(L) = B' L^(-(gamma-2beta-1)/nu).

    Following the paper we *use* the known 3D Ising exponents and fit only the amplitudes;
    we also fit the exponents freely for comparison.
    """
    rows = []
    L = tcdf.L.values.astype(float)
    g, b_, nu = ISING_EXPONENTS["gamma"], ISING_EXPONENTS["beta"], ISING_EXPONENTS["nu"]
    specs = {
        "a0": dict(col="a0", err="a0_err", expo=-(g - 1) / nu, free_init=0.376),
        "b": dict(col="b", err="b_err", expo=-(g - 2 * b_) / nu, free_init=0.92),
        "bp": dict(col="bp", err="bp_err", expo=-(g - 2 * b_ - 1) / nu, free_init=-0.55),
    }
    for name, s in specs.items():
        y = tcdf[s["col"]].values
        e = np.maximum(tcdf[s["err"]].values, 1e-9)
        # fixed exponent, free amplitude
        A = np.sum(y * L ** (-s["expo"]) / e**2) / np.sum(L ** (-2 * s["expo"]) / e**2)
        A_err = 1.0 / np.sqrt(np.sum(L ** (-2 * s["expo"]) / e**2))
        chi2 = float(np.sum(((y - A * L ** (-s["expo"])) / e) ** 2))
        rows.append(dict(quantity=name, mode="fixed_exponent", exponent=s["expo"],
                         amplitude=A, amplitude_err=A_err, free_exponent=np.nan,
                         free_exponent_err=np.nan, chi2_red=chi2 / max(1, len(L) - 1),
                         reference=f"gamma={g}, beta={b_}, nu={nu}"))
        r = fit_power_law(L, np.abs(y), e, p0=[np.abs(y).max() * L.min() ** (-s["expo"]), s["expo"], 0.0])
        if r.get("ok", False):
            rows.append(dict(quantity=name, mode="free_exponent",
                             exponent=r["params"]["n"], amplitude=r["params"]["A"],
                             amplitude_err=r["errs"]["A"], free_exponent=r["params"]["n"],
                             free_exponent_err=r["errs"]["n"], chi2_red=r["chi2_red"],
                             reference="free fit of |coefficient|"))
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--campaign", default="landau")
    ap.add_argument("--window", type=float, default=0.10)
    args = ap.parse_args(argv)
    ensure_dirs()
    df = load(args.campaign)
    print(f"loaded {len(df)} runs, L = {sorted(df.L.unique())}")
    comb = combine(df)
    comb.to_csv(RESULTS_TAB / "landau_coefficients.csv", index=False)

    tcdf = fit_landau_per_lattice(comb, window=args.window)
    tcdf.to_csv(RESULTS_TAB / "landau_fit_summary.csv", index=False)
    print("\n--- Landau fits (paper Table II analogue) ---")
    print(tcdf[["L", "TcL", "TcL_err", "a0", "a0_err", "b", "b_err", "bp", "bp_err",
                "n_points", "A2_zero_check"]].to_string(index=False))

    fss = fit_tc_scaling(tcdf)
    save_json(RESULTS_TAB / "landau_tc_scaling.json", fss)
    print("\n--- Tc^L = Tc + L0 L^(-1/nu) ---")
    print("  Tc  = %.5f +- %.5f" % (fss["params"]["Tc"], fss["errs"]["Tc"]))
    print("  nu  = %.4f +- %.4f  (ref %.4f)" % (fss["params"]["nu"], fss["errs"]["nu"],
                                                ISING_EXPONENTS["nu"]))
    print("  L0  = %.3f +- %.3f ; chi2/dof = %.2f" % (fss["params"]["L0"], fss["errs"]["L0"],
                                                     fss["chi2_red"]))
    print("  dropping the smallest L: Tc=%.5f+-%.5f nu=%.4f+-%.4f" % (
        fss["drop_smallest"]["params"]["Tc"], fss["drop_smallest"]["errs"]["Tc"],
        fss["drop_smallest"]["params"]["nu"], fss["drop_smallest"]["errs"]["nu"]))
    print("  with Tc fixed to %.4f: nu=%.4f+-%.4f" % (TC_REF, fss["Tc_fixed"]["params"]["nu"],
                                                      fss["Tc_fixed"]["errs"]["nu"]))

    coef = fit_coefficient_scalings(tcdf)
    coef.to_csv(RESULTS_TAB / "landau_coefficient_scalings.csv", index=False)
    print("\n--- Landau coefficient scaling ---")
    print(coef[["quantity", "mode", "exponent", "amplitude", "amplitude_err",
                "free_exponent", "free_exponent_err", "chi2_red"]].to_string(index=False))

    # coexistence curve: m_coex(T) for each L (paper Fig. 5)
    coex = comb[comb.m_coex > 0][["L", "T", "m_coex", "m_coex_err"]].sort_values(["L", "T"])
    coex.to_csv(RESULTS_TAB / "coexistence_curve.csv", index=False)

    np.savez_compressed(DATA_PROC / "landau_arrays.npz",
                        L=comb.L.values, T=comb.T.values, A2=comb.A2.values,
                        A2_err=comb.A2_err.values, A4=comb.A4.values, A6=comb.A6.values,
                        m_coex=comb.m_coex.values)
    np.savez_compressed(DATA_PROC / "landau_fit_arrays.npz",
                        L=tcdf.L.values, TcL=tcdf.TcL.values, TcL_err=tcdf.TcL_err.values,
                        a0=tcdf.a0.values, a0_err=tcdf.a0_err.values,
                        b=tcdf.b.values, b_err=tcdf.b_err.values,
                        bp=tcdf.bp.values, bp_err=tcdf.bp_err.values)
    print("\nwrote results/tables/landau_*.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
