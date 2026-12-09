"""Generate every figure of the report from the saved data (no re-simulation).

Figures (project section 11)
---------------------------
fig01_landau_free_energy.pdf      reconstructed f(m,T;L) above/at/below T_c^L   [reproduction]
fig02_landau_coefficients.pdf     A2(T,L) and A4(T,L) with the linear fits    [reproduction]
fig03_tc_scaling.pdf              T_c^L vs 1/L with the FSS fit               [reproduction]
fig04_coefficient_scaling.pdf     a0(L), b(L), b'(L) FSS                       [reproduction]
fig05_coexistence.pdf             coexistence curve m(T;L)                     [reproduction]
fig06_energy.pdf                  energy per spin vs T                         [extension]
fig07_magnetization.pdf           |m| and Binder cumulant vs T                  [extension]
fig08_susceptibility.pdf          chi vs T                                     [extension]
fig09_specific_heat.pdf           Cv vs T for all L                            [extension]
fig10_cv_peak_height.pdf          Cv_max(L) scaling + fits                     [extension]
fig11_cv_peak_temperature.pdf     T_peak(L) and 1/nu                           [extension]
fig12_exponent_estimates.pdf      alpha/nu estimates with systematics          [extension]
fig13_collapse.pdf                data collapse, mean-field vs Ising           [extension]
fig14_collapse_quality.pdf        collapse-quality map in (alpha/nu, nu)       [extension]
fig15_tc_comparison.pdf           T_c^L vs T_peak^Cv vs T_peak^chi vs T_c       [extension]
fig16_delta_T.pdf                 Delta T(L) and its power law                 [extension]
fig17_convergence.pdf             equilibration + autocorrelation              [validation]
fig18_gpr_peaks.pdf               GPR with uncertainty band vs classical fits  [extension]
fig19_mean_field_region_schematic.pdf  schematic (T,L) mean-field window   [theory]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from . import plot_style as ps
from .ising_model import (ISING_EXPONENTS, MEAN_FIELD_EXPONENTS, TC_REF)
from .utils import DATA_PROC, DATA_RAW, RESULTS_FIG, RESULTS_TAB, ensure_dirs


# ======================================================================================
# helpers
# ======================================================================================
def _landau_coeffs():
    return pd.read_csv(RESULTS_TAB / "landau_coefficients.csv")


def _landau_fits():
    return pd.read_csv(RESULTS_TAB / "landau_fit_summary.csv")


def _thermo():
    return pd.read_csv(RESULTS_TAB / "thermo_summary.csv")


def _peaks():
    return pd.read_csv(RESULTS_TAB / "cv_peaks.csv")


# ======================================================================================
# 1. Landau free energy
# ======================================================================================
def fig_landau_free_energy():
    from .landau_analysis import free_energy_from_hist
    fits = _landau_fits()
    L = int(fits.L.max()) if 22 not in fits.L.values else 22
    # prefer a mid-size lattice for which the mean-field region is well resolved
    L = int(min(fits.L.max(), 24))
    files = sorted((DATA_RAW / "histograms").glob(f"landau_L{L}_T*.npz"))
    if not files:
        print("  [skip] no histograms for L=%d" % L); return None
    data = []
    for f in files:
        d = np.load(f)
        T = float(d["T"])
        data.append((T, d["mhists"]))
    dfit = fits[fits.L == L].iloc[0]
    tcl = dfit.TcL
    # geometric neighbours of TcL in the available temperature list
    Ts = np.array([d[0] for d in data])
    Tsel = []
    for target in (tcl - 0.03, tcl, tcl + 0.03):
        Tsel.append(Ts[np.argmin(np.abs(Ts - target))])
    fig, ax = plt.subplots(figsize=(3.5, 2.9))
    for i, T in enumerate(sorted(set(Tsel))):
        h = [d[1] for d in data if abs(d[0] - T) < 1e-9][0]
        m, f = free_energy_from_hist(h.sum(axis=0), L, T)
        f = f - f.max()
        lbl = (r"$T=%.3f$" % T) + (r" $\approx T_c^L$" if abs(T - tcl) < 0.006 else "")
        ax.plot(m, f, color=ps.colour(i), label=lbl)
    ax.axhline(0, color="0.7", lw=0.5)
    ax.set_xlabel(r"magnetization per spin  $m=M/N$")
    ax.set_ylabel(r"$f(m,T;L)-f(0,T;L)$   [$J$/spin]")
    ax.set_xlim(-0.55, 0.55)
    ax.legend(loc="lower center", ncol=1)
    ax.set_title(rf"reconstructed free energy, $L={L}$", fontsize=8)
    ps.save(fig, "fig01_landau_free_energy", RESULTS_FIG)
    plt.close(fig)
    return "fig01_landau_free_energy"


# ======================================================================================
# 2. Landau coefficients
# ======================================================================================
def fig_landau_coefficients():
    df = _landau_coeffs()
    fits = _landau_fits()
    Ls = sorted(df.L.unique())
    show = [Ls[0], Ls[len(Ls) // 2], Ls[-1]]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8))
    for i, L in enumerate(show):
        g = df[df.L == L].sort_values("T")
        f = fits[fits.L == L].iloc[0]
        c = ps.colour(i)
        axes[0].errorbar(g["T"], g.A2, yerr=g.A2_err, fmt="o", ms=2.6, lw=0.7, color=c,
                         label=ps.label_size(L))
        tg = np.linspace(f.TcL - 0.09, f.TcL + 0.09, 50)
        axes[0].plot(tg, f.a0 * (tg - f.TcL), "-", color=c, lw=0.8)
        axes[1].errorbar(g["T"], g.A4, yerr=g.A4_err, fmt="o", ms=2.6, lw=0.7, color=c)
        axes[1].plot(tg, f.b + f.bp * (tg - f.TcL), "-", color=c, lw=0.8)
        for ax in axes:
            ax.axvline(f.TcL, color=c, ls=":", lw=0.7)
    axes[0].axhline(0, color="0.6", lw=0.5)
    axes[0].set_xlabel(r"$T$  [$J/k_B$]")
    axes[0].set_ylabel(r"$A_2(T,L)$")
    axes[1].set_xlabel(r"$T$  [$J/k_B$]")
    axes[1].set_ylabel(r"$A_4(T,L)$")
    axes[0].legend(loc="lower right")
    for ax in axes:
        ax.set_xlim(4.40, 4.72)
    axes[0].set_title(r"$A_2=a_0(L)(T-T_c^L)$", fontsize=8)
    axes[1].set_title(r"$A_4=b(L)+b'(L)(T-T_c^L)$", fontsize=8)
    fig.tight_layout()
    ps.save(fig, "fig02_landau_coefficients", RESULTS_FIG)
    plt.close(fig)
    return "fig02_landau_coefficients"


# ======================================================================================
# 3. Tc^L scaling
# ======================================================================================
def fig_tc_scaling():
    import json
    fits = _landau_fits()
    fss = json.load(open(RESULTS_TAB / "landau_tc_scaling.json"))
    Tc, nu, L0 = fss["params"]["Tc"], fss["params"]["nu"], fss["params"]["L0"]
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8))
    xx = np.linspace(0.015, 0.13, 200)
    axes[0].errorbar(1 / fits.L, fits.TcL, yerr=fits.TcL_err, fmt="o", color=ps.colour(0),
                     label=r"$T_c^L$ (A$_2=0$)")
    axes[0].plot(xx, Tc + L0 * xx ** (1 / nu), "-", color=ps.colour(1),
                 label=r"fit $T_c+L_0L^{-1/\nu}$")
    axes[0].axhline(TC_REF, color="k", ls="--", lw=0.7, label=r"$T_c$ (literature)")
    axes[0].set_xlabel(r"$L^{-1}$")
    axes[0].set_ylabel(r"$T_c^L$  [$J/k_B$]")
    axes[0].legend(loc="upper left")
    axes[0].set_title(rf"$T_c={Tc:.4f}\pm{fss['errs']['Tc']:.4f}$, "
                      rf"$\nu={nu:.3f}\pm{fss['errs']['nu']:.3f}$", fontsize=8)
    # second panel: Tc^L - Tc vs L^(-1/nu) should be a straight line
    x = fits.L.values ** (-1 / nu)
    y = fits.TcL.values - Tc
    axes[1].errorbar(x, y, yerr=fits.TcL_err, fmt="o", color=ps.colour(0))
    xs = np.linspace(0, x.max() * 1.1, 50)
    axes[1].plot(xs, L0 * xs, "-", color=ps.colour(1))
    axes[1].set_xlabel(r"$L^{-1/\nu}$")
    axes[1].set_ylabel(r"$T_c^L-T_c$  [$J/k_B$]")
    axes[1].set_title(r"FSS collapse of the shift ($\nu=%.3f$)" % nu, fontsize=8)
    fig.tight_layout()
    ps.save(fig, "fig03_tc_scaling", RESULTS_FIG)
    plt.close(fig)
    return "fig03_tc_scaling"


# ======================================================================================
# 4. coefficient scaling
# ======================================================================================
def fig_coefficient_scaling():
    fits = _landau_fits()
    cfg = pd.read_csv(RESULTS_TAB / "landau_coefficient_scalings.csv")
    g, b, nu = ISING_EXPONENTS["gamma"], ISING_EXPONENTS["beta"], ISING_EXPONENTS["nu"]
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 2.7))
    specs = [("a0", "a0_err", -(g - 1) / nu, r"$a_0(L)$"),
             ("b", "b_err", -(g - 2 * b) / nu, r"$b(L)$"),
             ("bp", "bp_err", -(g - 2 * b - 1) / nu, r"$b'(L)$")]
    for ax, (col, ecol, expo, lab) in zip(axes, specs):
        ax.errorbar(1 / fits.L, fits[col], yerr=fits[ecol], fmt="o", color=ps.colour(0))
        Lmin, Lmax = float(fits.L.min()), float(fits.L.max())
        xx = np.linspace(1.0 / Lmin, 1.0 / Lmax, 200)
        # note: plotting against 1/L while the scaling law is a power of L
        xp = 1.0 / xx
        sel = cfg[(cfg.quantity == col) & (cfg.mode == "fixed_exponent")]
        if len(sel) and np.isfinite(sel.iloc[0].amplitude):
            ax.plot(xx, sel.iloc[0].amplitude * xp ** expo, "-", color=ps.colour(1),
                    label=rf"$A L^{{{expo:.3f}}}$")
        else:
            ax.text(0.03, 0.05, "amplitude fit not stable\n(see Table: coefficient scalings)",
                    transform=ax.transAxes, fontsize=6, color="0.3")
        ax.set_xlabel(r"$L^{-1}$")
        ax.set_ylabel(lab)
        ax.set_yscale("log")
        ax.legend(loc="best")
    axes[0].set_title(r"$a_0\propto L^{-(\gamma-1)/\nu}$", fontsize=8)
    axes[1].set_title(r"$b\propto L^{-(\gamma-2\beta)/\nu}$", fontsize=8)
    axes[2].set_title(r"$b'\propto L^{-(\gamma-2\beta-1)/\nu}$", fontsize=8)
    fig.tight_layout()
    ps.save(fig, "fig04_coefficient_scaling", RESULTS_FIG)
    plt.close(fig)
    return "fig04_coefficient_scaling"


# ======================================================================================
# 5. coexistence curve
# ======================================================================================
def fig_coexistence():
    coex = pd.read_csv(RESULTS_TAB / "coexistence_curve.csv")
    fig, ax = plt.subplots(figsize=(3.6, 3.0))
    Ls = sorted(coex.L.unique())
    for i, L in enumerate(Ls):
        g = coex[coex.L == L].sort_values("T")
        ax.plot(g.m_coex, g["T"], "o-", ms=2.4, lw=0.7, color=ps.colour(i),
                label=ps.label_size(L))
    # empirical thermodynamic-limit curve (paper Eq. and refs [13,49-51])
    t = np.linspace(0.001, 1.0, 400)
    m_inf = t ** 0.32694109 * (1.6919045 - 0.34357731 * t ** 0.50842026 - 0.42572366 * t)
    ax.plot(m_inf, TC_REF * (1 - t), "k-", lw=1.1, label=r"$L\to\infty$ (empirical)")
    ax.set_xlabel(r"$m_{\rm coex}$")
    ax.set_ylabel(r"$T$  [$J/k_B$]")
    ax.legend(loc="upper left", fontsize=6.6)
    ax.set_xlim(0, 1.02)
    ax.set_title("coexistence curves from the free-energy minima", fontsize=8)
    ps.save(fig, "fig05_coexistence", RESULTS_FIG)
    plt.close(fig)
    # inset-style zoom near the critical region
    fig, ax = plt.subplots(figsize=(3.6, 2.8))
    for i, L in enumerate(Ls):
        g = coex[coex.L == L].sort_values("T")
        ax.errorbar(g.m_coex, g["T"], xerr=g.m_coex_err, fmt="o", ms=2.4, lw=0.7,
                    color=ps.colour(i), label=ps.label_size(L))
    ax.set_xlabel(r"$m_{\rm coex}$")
    ax.set_ylabel(r"$T$  [$J/k_B$]")
    ax.legend(loc="upper left", fontsize=6.6)
    ax.set_title("critical region", fontsize=8)
    ps.save(fig, "fig05b_coexistence_zoom", RESULTS_FIG)
    plt.close(fig)
    return "fig05_coexistence"


# ======================================================================================
# 6-9. thermodynamic observables
# ======================================================================================
def _series_plot(ax, df, col, ecol, ylabel, logy=False):
    Ls = sorted(df.L.unique())
    for i, L in enumerate(Ls):
        g = df[df.L == L].sort_values("T")
        ax.errorbar(g["T"], g[col], yerr=g[ecol], fmt="o", ms=2.2, lw=0.5, color=ps.colour(i),
                    label=ps.label_size(L))
    ax.set_xlabel(r"$T$  [$J/k_B$]")
    ax.set_ylabel(ylabel)
    if logy:
        ax.set_yscale("log")


def fig_energy():
    df = _thermo()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8))
    _series_plot(axes[0], df, "e", "e_err", r"$e=\langle E\rangle/N$  [$J$/spin]")
    axes[0].axhline(-3.0, color="k", ls=":", lw=0.7)
    axes[0].annotate(r"$e_0=-3J$ (exact GS)", xy=(4.05, -2.9), fontsize=6.5)
    axes[0].legend(loc="lower right", ncol=2)
    axes[0].set_title("energy per spin", fontsize=8)
    # internal energy vs 1/T at low T (activated behaviour)
    for i, L in enumerate(sorted(df.L.unique())):
        g = df[df.L == L].sort_values("T")
        axes[1].plot(1 / g["T"], g.e + 3.0, "o-", ms=2.2, lw=0.5, color=ps.colour(i))
    axes[1].set_yscale("log")
    axes[1].set_xlabel(r"$1/T$  [$k_B/J$]")
    axes[1].set_ylabel(r"$e+3J$")
    axes[1].set_title("approach to the ground state", fontsize=8)
    fig.tight_layout()
    ps.save(fig, "fig06_energy", RESULTS_FIG)
    plt.close(fig)
    return "fig06_energy"


def fig_magnetization():
    df = _thermo()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8))
    _series_plot(axes[0], df, "m_abs", "m_abs_err", r"$\langle |m|\rangle$")
    t = np.linspace(0.02, 1.0, 300)
    m_inf = t ** 0.32694109 * (1.6919045 - 0.34357731 * t ** 0.50842026 - 0.42572366 * t)
    axes[0].plot(TC_REF * (1 - t), m_inf, "k-", lw=0.9, label=r"$L\to\infty$")
    axes[0].legend(loc="upper right", ncol=2, fontsize=6.5)
    axes[0].set_title(r"spontaneous magnetization", fontsize=8)
    _series_plot(axes[1], df, "binder",
                 "binder_err" if "binder_err" in df.columns else None,
                 r"$U_4=1-\langle m^4\rangle/3\langle m^2\rangle^2$")
    axes[1].axhline(2 / 3, color="k", ls=":", lw=0.7)
    axes[1].axhline(0.0, color="k", ls=":", lw=0.7)
    axes[1].set_title("Binder cumulant", fontsize=8)
    fig.tight_layout()
    ps.save(fig, "fig07_magnetization", RESULTS_FIG)
    plt.close(fig)
    return "fig07_magnetization"


def fig_susceptibility():
    df = _thermo()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8))
    _series_plot(axes[0], df, "chi", "chi_err", r"$\chi$  [$J^{-1}$]", logy=True)
    axes[0].legend(loc="upper right", ncol=2, fontsize=6.5)
    axes[0].set_title(r"magnetic susceptibility", fontsize=8)
    # finite-size scaling of chi at Tc: chi ~ L^(gamma/nu)
    peaks = pd.read_csv(RESULTS_TAB / "critical_temperatures.csv")
    axes[1].errorbar(peaks.L, peaks.chi_peak, yerr=peaks.chi_peak_err, fmt="o",
                     color=ps.colour(0))
    Lf = np.linspace(peaks.L.min(), peaks.L.max(), 100)
    a = peaks.chi_peak.iloc[-1] / peaks.L.iloc[-1] ** (ISING_EXPONENTS["gamma"] / ISING_EXPONENTS["nu"])
    axes[1].plot(Lf, a * Lf ** (ISING_EXPONENTS["gamma"] / ISING_EXPONENTS["nu"]), "-",
                 color=ps.colour(1), label=r"$L^{\gamma/\nu}$ (Ising)")
    axes[1].set_xscale("log"); axes[1].set_yscale("log")
    axes[1].set_xlabel(r"$L$"); axes[1].set_ylabel(r"$\chi_{\max}(L)$")
    axes[1].legend()
    axes[1].set_title(r"peak susceptibility", fontsize=8)
    fig.tight_layout()
    ps.save(fig, "fig08_susceptibility", RESULTS_FIG)
    plt.close(fig)
    return "fig08_susceptibility"


def fig_specific_heat():
    df = _thermo()
    peak_data = np.load(DATA_PROC / "reweighted_cv.npz") if (DATA_PROC / "reweighted_cv.npz").exists() else None
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    _series_plot(axes[0], df, "cv", "cv_err", r"$C_v$  [$k_B$/spin]")
    axes[0].legend(loc="upper right", ncol=2, fontsize=6.4)
    axes[0].set_title("specific heat from energy fluctuations", fontsize=8)
    axes[0].set_ylim(0, None)
    # right: fine-grained WHAM curves where they converge, otherwise the measured points
    peaks_tab = pd.read_csv(RESULTS_TAB / "cv_peaks.csv")
    for i, L in enumerate(sorted(df.L.unique())):
        use_wham = (peak_data is not None and peaks_tab.loc[peaks_tab.L == L, "wham_valid"].any()
                    and peaks_tab.loc[peaks_tab.L == L, "wham_valid"].iloc[0] == 1)
        if use_wham and f"T_{L}" in peak_data:
            T = peak_data[f"T_{L}"]; cv = peak_data[f"cv_{L}"]; e = peak_data[f"cv_err_{L}"]
            axes[1].errorbar(T, cv, yerr=e, fmt="-", ms=1.8, lw=0.7, color=ps.colour(i),
                             label=ps.label_size(int(L)) + " (WHAM)")
        else:
            g = df[(df.L == L) & (df["T"] > 4.15) & (df["T"] < 4.85)].sort_values("T")
            axes[1].errorbar(g["T"], g.cv, yerr=g.cv_err, fmt="o", ms=1.8, lw=0.4,
                             color=ps.colour(i), label=ps.label_size(int(L)))
    axes[1].set_xlim(4.15, 4.85)
    axes[1].set_xlabel(r"$T$  [$J/k_B$]"); axes[1].set_ylabel(r"$C_v$  [$k_B$/spin]")
    axes[1].legend(ncol=2, fontsize=6.4)
    axes[1].set_title("reweighted, critical region", fontsize=8)
    fig.tight_layout()
    ps.save(fig, "fig09_specific_heat", RESULTS_FIG)
    plt.close(fig)
    return "fig09_specific_heat"


# ======================================================================================
# 10-12. specific-heat peak scaling and exponent estimates
# ======================================================================================
def fig_cv_peak_height():
    """Peak height of Cv against L, with the measured regular background.

    The right-hand panel deliberately does *not* normalise the predictions to the largest
    lattice (that would make both curves pass through the data by construction).  The
    amplitude is instead anchored at the smallest lattice, where the statistical
    uncertainty is smallest and the asymptotic formula is least accurate, so the two
    predictions separate on the scale of the figure and the data can be seen to decide
    between them.  The measured background C_v(4.9, L) is shown as a band.
    """
    peaks = _peaks()
    th = _thermo()
    fits = pd.read_csv(RESULTS_TAB / "cv_peak_fits.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.0))
    L = peaks.L.values.astype(float)
    y = peaks.cv_peak_primary.values
    e = peaks.cv_peak_primary_err.values
    # measured regular background at T = 4.9
    bg = []
    for l in L:
        sub = th[th.L == int(l)].sort_values("T")
        bg.append(float(np.interp(4.9, sub["T"].to_numpy(float), sub["cv"].to_numpy(float))))
    bg = np.array(bg)
    for ax in axes:
        ax.errorbar(L, y, yerr=e, fmt="o", color=ps.colour(0), ms=3.5,
                    label="Monte Carlo (GPR peak)")
        ax.fill_between(L, bg - 0.03, bg + 0.03, color="0.75",
                        alpha=0.6, lw=0, label=r"$C_{\rm reg}$ measured at $T=4.9$")
        ax.set_xlabel(r"$L$")
        ax.set_ylabel(r"$C_{v,\max}(L)$  [$k_B$/spin]")
        ax.tick_params(labelsize=7)
        ax.set_xlim(0, max(L) * 1.08)
    Lf = np.linspace(min(L), max(L) * 1.3, 300)
    fam = fits[(fits.estimator == "gpr")]
    for i, (_, r) in enumerate(fam.iterrows()):
        axes[0].plot(Lf, r.C_reg + r.A * Lf ** r.alpha_over_nu, "-", lw=0.9,
                     color=ps.colour(1), alpha=0.75,
                     label=r"fit family $C_{\rm reg}+AL^{n}$" if i == 0 else None)
    ns = fam.alpha_over_nu.values
    axes[0].set_title("free power law: %d fits, $n=%.2f\ldots%.2f$" %
                      (len(fam), ns.min(), ns.max()), fontsize=8)
    a_ising = ISING_EXPONENTS["alpha"] / ISING_EXPONENTS["nu"]
    # both models are anchored at the *smallest* lattice (same starting point)
    A_i = (y[0] - bg[0]) / L[0] ** a_ising
    axes[1].plot(Lf, np.interp(Lf, L, bg) + A_i * Lf ** a_ising, "-",
                 color=ps.colour(2), lw=1.2,
                 label=r"Ising $\alpha/\nu=0.175$ (anchored at $L_{\min}$)")
    axes[1].plot(Lf, np.interp(Lf, L, bg), "--", color=ps.colour(3), lw=1.2,
                 label=r"Landau $\alpha=0$: $C_{v,\max}=C_{\rm reg}(L)$")
    axes[1].set_title("competing predictions, same anchor point", fontsize=8)
    for ax in axes:
        ax.legend(loc="lower right", fontsize=6.2)
    fig.tight_layout()
    ps.save(fig, "fig10_cv_peak_height", RESULTS_FIG)
    plt.close(fig)
    return "fig10_cv_peak_height"


def fig_cv_peak_temperature():
    peaks = _peaks()
    tc = pd.read_csv(RESULTS_TAB / "tc_scaling_from_cv.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9))
    L = peaks.L.values
    axes[0].errorbar(1 / L, peaks.T_peak_primary, yerr=peaks.T_peak_primary_err, fmt="o",
                     color=ps.colour(0), label=r"$T_{\rm peak}^{C_v}(L)$")
    xx = np.linspace(0.01, 0.14, 200)
    row = tc[(tc.excluded == "none") & (tc.Tc_fixed == "fixed")]
    if len(row):
        row = row.iloc[0]
        axes[0].plot(xx, TC_REF + row.A * xx ** (1 / row.nu), "-", color=ps.colour(1),
                     label=rf"$T_c+A L^{{-1/\nu}}$, $\nu={row.nu:.3f}$")
    axes[0].axhline(TC_REF, color="k", ls="--", lw=0.7, label=r"$T_c$ (literature)")
    axes[0].set_xlabel(r"$L^{-1}$"); axes[0].set_ylabel(r"$T$  [$J/k_B$]")
    axes[0].legend(fontsize=6.5)
    axes[0].set_title("specific-heat peak position", fontsize=8)
    # right: T_peak - Tc vs L^{-1/nu} with the Ising and mean-field exponents
    for i, (nu, lab) in enumerate([(ISING_EXPONENTS["nu"], r"Ising $\nu=0.630$"),
                                   (MEAN_FIELD_EXPONENTS["nu"], r"mean field $\nu=0.5$")]):
        x = L ** (-1 / nu)
        axes[1].plot(x, peaks.T_peak_primary - TC_REF, "o", color=ps.colour(i), label=lab)
    axes[1].set_xlabel(r"$L^{-1/\nu}$")
    axes[1].set_ylabel(r"$T_{\rm peak}-T_c$")
    axes[1].legend(fontsize=6.5)
    axes[1].set_title("collapse of the pseudocritical shift", fontsize=8)
    fig.tight_layout()
    ps.save(fig, "fig11_cv_peak_temperature", RESULTS_FIG)
    plt.close(fig)
    return "fig11_cv_peak_temperature"


def fig_exponent_estimates():
    """Two panels: (a) algebraic fits, (b) a direct lower bound on the growth of Cv_max.

    The algebraic fits C = C_reg + A L^n are ill-conditioned (A, C_reg and n are strongly
    correlated), so the right-hand panel answers a weaker but model-independent question:
    the ratio between measured peak heights, C(L2)/C(L1), is a *lower bound* on the
    singular growth because the regular background is positive,
        C(L2)/C(L1) <= (L2/L1)^{alpha/nu},
    which turns each pair of lattices into an upper bound on alpha/nu.  If some of those
    bounds fall below 0.175 the data cannot support the Ising exponent, and that is
    reported as such.
    """
    fits = pd.read_csv(RESULTS_TAB / "cv_peak_fits.csv")
    hyp = json.load(open(RESULTS_TAB / "cv_scaling_hypotheses.json"))
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.0))
    ax = axes[0]
    labels, vals, errs = [], [], []
    for _, r in fits.sort_values(["estimator", "correction", "excluded"]).iterrows():
        labels.append(f"{r.estimator}, corr={int(r.correction)}, excl={r.excluded}")
        vals.append(r.alpha_over_nu)
        errs.append(r.alpha_over_nu_err)
    y = np.arange(len(vals))
    ax.errorbar(vals, y, xerr=np.minimum(errs, 0.3), fmt="o", color=ps.colour(0), ms=3)
    ax.axvline(ISING_EXPONENTS["alpha"] / ISING_EXPONENTS["nu"], color=ps.colour(1),
               ls="-", lw=1.0, label=r"Ising $\alpha/\nu=0.175$")
    ax.axvline(0.0, color=ps.colour(2), ls="--", lw=1.0, label=r"Landau $\alpha=0$")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=5.5)
    ax.set_xlabel(r"fitted $\alpha/\nu$", fontsize=8)
    ax.legend(loc="lower right", fontsize=6)
    ax.set_title("(a) algebraic fits (error bars clipped at 0.3)", fontsize=8)
    ax.tick_params(labelsize=7)

    # (b) pairwise lower-bound analysis
    ax = axes[1]
    peaks = pd.read_csv(RESULTS_TAB / "cv_peaks.csv").sort_values("L")
    L = peaks.L.values.astype(float)
    C = peaks.cv_peak_primary.values
    eC = peaks.cv_peak_primary_err.fillna(0.05).values
    bounds, labels2 = [], []
    for i in range(len(L) - 1):
        ratio = C[i + 1] / C[i]
        er = ratio * np.sqrt((eC[i + 1] / C[i + 1]) ** 2 + (eC[i] / C[i]) ** 2)
        with np.errstate(divide="ignore", invalid="ignore"):
            b = np.log(ratio) / np.log(L[i + 1] / L[i])
            be = er / (ratio * np.log(L[i + 1] / L[i]))
        bounds.append((b, be))
        labels2.append(f"{int(L[i])}->{int(L[i+1])}")
    b = np.array([x[0] for x in bounds])
    be = np.array([x[1] for x in bounds])
    ax.errorbar(b, np.arange(len(b)), xerr=be, fmt="s", ms=3, color=ps.colour(0))
    ax.axvline(ISING_EXPONENTS["alpha"] / ISING_EXPONENTS["nu"], color=ps.colour(1),
               ls="-", lw=1.0)
    ax.axvline(0.0, color=ps.colour(2), ls="--", lw=1.0)
    ax.set_yticks(np.arange(len(labels2)))
    ax.set_yticklabels(labels2, fontsize=7)
    ax.set_xlabel(r"upper bound on $\alpha/\nu$ from  $C(L_2)/C(L_1)$", fontsize=8)
    ax.set_title("(b) model-independent pair bounds", fontsize=8)
    ax.set_xlim(-0.35, 0.55)
    ax.tick_params(labelsize=7)
    fig.tight_layout()
    ps.save(fig, "fig12_exponent_estimates", RESULTS_FIG)
    plt.close(fig)
    return "fig12_exponent_estimates"


def fig_collapse():
    from .finite_size_scaling import collapse_metric
    df = _thermo()
    fig, axes = plt.subplots(1, 3, figsize=(9.4, 2.9), sharey=False)
    sets = [
        (MEAN_FIELD_EXPONENTS["nu"], MEAN_FIELD_EXPONENTS["alpha"], "Landau / mean field"),
        (ISING_EXPONENTS["nu"], ISING_EXPONENTS["alpha"], "3D Ising"),
    ]
    # fitted effective exponents from the peak-height fit, if available
    fits = pd.read_csv(RESULTS_TAB / "cv_peak_fits.csv")
    r = fits[(fits.estimator == "gpr") & (fits.correction == 0) & (fits.excluded == "none")]
    fitted = (r.iloc[0].alpha_over_nu, r.iloc[0].alpha_over_nu_err) if len(r) else (np.nan, np.nan)
    panels = list(sets) + [(None, None, "fitted effective")]
    for ax, (nu, alpha, title) in zip(axes, panels):
        if nu is None:
            nu = ISING_EXPONENTS["nu"]
            alpha = fitted[0]
        for i, L in enumerate(sorted(df.L.unique())):
            g = df[df.L == L].sort_values("T")
            t = (g["T"].values - TC_REF) / TC_REF
            x = t * L ** (1 / nu)
            y = g.cv.values * L ** (-alpha)
            ax.plot(x, y, "o", ms=2.0, color=ps.colour(i), alpha=0.9)
        sel = np.isfinite(x) & np.isfinite(y)
        q = collapse_metric(x[sel], y[sel])["quality"] if sel.sum() > 10 else np.nan
        ax.set_title(f"{title}\n" + r"$\nu=%.3f$, $\alpha/\nu=%.3f$, $S=%.2f$"
                     % (nu, alpha, q), fontsize=7.5)
        ax.set_xlabel(r"$tL^{1/\nu}$")
        ax.set_xlim(-3, 3)
    axes[0].set_ylabel(r"$C_v L^{-\alpha/\nu}$  [$k_B$/spin]")
    fig.tight_layout()
    ps.save(fig, "fig13_collapse", RESULTS_FIG)
    plt.close(fig)
    return "fig13_collapse"


def fig_collapse_quality():
    from .finite_size_scaling import collapse_metric
    df = _thermo()
    alphas = np.linspace(-0.1, 0.45, 23)
    nus = np.linspace(0.35, 0.95, 25)
    Q = np.full((alphas.size, nus.size), np.nan)
    for i, a in enumerate(alphas):
        for j, nu in enumerate(nus):
            xs, ys = [], []
            for L in sorted(df.L.unique()):
                g = df[df.L == L]
                t = (g["T"].values - TC_REF) / TC_REF
                xs.append(t * L ** (1 / nu))
                ys.append(g.cv.values * L ** (-a))
            x = np.concatenate(xs); y = np.concatenate(ys)
            sel = np.isfinite(x) & np.isfinite(y)
            Q[i, j] = collapse_metric(x[sel], y[sel], n_bins=20)["quality"]
    fig, ax = plt.subplots(figsize=(3.6, 3.0))
    im = ax.pcolormesh(nus, alphas, Q, shading="auto", cmap="viridis")
    cb = fig.colorbar(im, ax=ax)
    cb.set_label("collapse quality $S$")
    ax.plot(ISING_EXPONENTS["nu"], ISING_EXPONENTS["alpha"] / ISING_EXPONENTS["nu"], "o",
            mfc="none", mec="w", ms=7, label="3D Ising")
    ax.plot(MEAN_FIELD_EXPONENTS["nu"], 0.0, "s", mfc="none", mec="r", ms=7,
            label="mean field")
    i, j = np.unravel_index(np.nanargmax(Q), Q.shape)
    ax.plot(nus[j], alphas[i], "x", color="w", ms=8,
            label=rf"best: $\nu={nus[j]:.2f},\ \alpha/\nu={alphas[i]:.2f}$")
    ax.set_xlabel(r"$\nu$"); ax.set_ylabel(r"$\alpha/\nu$")
    ax.legend(loc="upper right", fontsize=6.0)
    fig.tight_layout()
    ps.save(fig, "fig14_collapse_quality", RESULTS_FIG)
    plt.close(fig)
    return "fig14_collapse_quality", dict(best_nu=float(nus[j]), best_alpha=float(alphas[i]),
                                          best_quality=float(np.nanmax(Q)),
                                          alphas=alphas.tolist(), nus=nus.tolist(),
                                          Q=Q.tolist())


# ======================================================================================
# 15-16. comparison of critical temperatures and Delta T scaling
# ======================================================================================
def fig_tc_comparison():
    import json
    tab = pd.read_csv(RESULTS_TAB / "critical_temperatures.csv")
    fits = _landau_fits()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    ax = axes[0]
    ax.errorbar(1 / tab.L, tab.TcL, yerr=tab.TcL_err, fmt="o", color=ps.colour(0),
                label=r"$T_c^L$ (Landau, $A_2=0$)")
    ax.errorbar(1 / tab.L, tab.T_peak_cv, yerr=tab.T_peak_cv_err, fmt="s", color=ps.colour(1),
                label=r"$T_{\rm peak}^{C_v}$")
    ax.errorbar(1 / tab.L, tab.T_peak_chi, yerr=tab.T_peak_chi_err, fmt="^", color=ps.colour(2),
                label=r"$T_{\rm peak}^{\chi}$")
    ax.axhline(TC_REF, color="k", ls="--", lw=0.7, label=r"$T_c$ (thermodynamic limit)")
    ax.set_xlabel(r"$L^{-1}$"); ax.set_ylabel(r"$T$  [$J/k_B$]")
    ax.legend(fontsize=6.2, loc="upper left")
    ax.set_title("four definitions of the critical temperature", fontsize=8)
    ax = axes[1]
    ax.errorbar(tab.L, tab.dT_landau_cv, yerr=tab.dT_landau_cv_err, fmt="o",
                color=ps.colour(0), label=r"$|T_c^L-T_{\rm peak}^{C_v}|$")
    ax.errorbar(tab.L, tab.dT_landau_chi, yerr=tab.dT_landau_chi_err, fmt="s",
                color=ps.colour(2), label=r"$|T_c^L-T_{\rm peak}^{\chi}|$")
    Lf = np.linspace(tab.L.min() * 0.9, tab.L.max() * 1.1, 250)
    try:
        dd = json.load(open(RESULTS_TAB / "delta_T_fits.json"))
        key = "landau_vs_cv|offset=False|drop=none"
        if key in dd:
            p = dd[key]["params"]["p"]; A = dd[key]["params"]["A"]
            ax.plot(Lf, A * Lf ** (-p), "-", color=ps.colour(0), lw=0.8,
                    label=rf"$\propto L^{{-p}}$, $p={p:.2f}$")
        key2 = "fixed_nu_test|dT_landau_cv"
        if key2 in dd:
            A2_ = dd[key2]["amplitude"]; p2 = dd[key2]["p_imposed"]
            ax.plot(Lf, A2_ * Lf ** (-p2), ":", color=ps.colour(3), lw=1.0,
                    label=rf"$p=1/\nu={p2:.2f}$ imposed")
    except FileNotFoundError:
        pass
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(r"$L$"); ax.set_ylabel(r"$\Delta T(L)$  [$J/k_B$]")
    ax.legend(fontsize=6.2)
    ax.set_title(r"scaling of the difference", fontsize=8)
    fig.tight_layout()
    ps.save(fig, "fig15_tc_comparison", RESULTS_FIG)
    plt.close(fig)
    return "fig15_tc_comparison"


def fig_delta_T():
    """Delta T(L) on its own: the three pairwise differences and their power laws.

    A single-purpose companion to the right-hand panel of Fig. 15, because the scaling of
    the *difference* of two pseudocritical temperatures is the quantitative statement that
    the Landau and canonical definitions are not equivalent at finite L.
    """
    tab = pd.read_csv(RESULTS_TAB / "critical_temperatures.csv")
    dd = {}
    try:
        dd = json.load(open(RESULTS_TAB / "delta_T_fits.json"))
    except FileNotFoundError:
        pass
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    cols = [("dT_landau_cv", "dT_landau_cv_err", r"$|T_c^L-T_{\rm peak}^{C_v}|$", 0, "o"),
            ("dT_landau_chi", "dT_landau_chi_err", r"$|T_c^L-T_{\rm peak}^{\chi}|$", 2, "s"),
            ("dT_cv_chi", "dT_cv_chi_err", r"$|T_{\rm peak}^{C_v}-T_{\rm peak}^{\chi}|$", 3, "^")]
    Lf = np.logspace(np.log10(tab.L.min() * 0.9), np.log10(tab.L.max() * 1.1), 200)
    for col, ecol, lab, ci, mk in cols:
        if col not in tab.columns:
            continue
        y = tab[col].to_numpy(float)
        e = tab[ecol].to_numpy(float) if ecol in tab.columns else None
        good = np.isfinite(y) & (y > 0)
        ax.errorbar(tab.L[good], y[good], yerr=None if e is None else e[good], fmt=mk,
                    ms=3.5, color=ps.colour(ci), label=lab)
    for key, lab, ci, ls in (("landau_vs_cv|offset=False|drop=none",
                              r"fit $\propto L^{-p}$ ($T_c^L$ vs $C_v$)", 0, "-"),
                             ("cv_vs_chi|offset=False|drop=none",
                              r"fit $\propto L^{-p}$ ($C_v$ vs $\chi$)", 3, "--")):
        if key in dd and "params" in dd[key]:
            p_ = dd[key]["params"]["p"]; A_ = dd[key]["params"]["A"]
            ax.plot(Lf, A_ * Lf ** (-p_), ls, lw=0.8, color=ps.colour(ci),
                    label=lab + rf", $p={p_:.2f}$")
    ax.plot(Lf, 0.05 * Lf ** (-1 / ISING_EXPONENTS["nu"]), ":", color="0.4", lw=1.0,
            label=r"reference $L^{-1/\nu}$")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(r"$L$"); ax.set_ylabel(r"$\Delta T(L)$  [$J/k_B$]")
    ax.legend(fontsize=5.8, loc="lower left")
    ax.set_title("differences of the pseudocritical temperatures", fontsize=8)
    fig.tight_layout()
    ps.save(fig, "fig16_delta_T", RESULTS_FIG)
    plt.close(fig)
    return "fig16_delta_T"


# ======================================================================================
# 17. convergence / autocorrelation
# ======================================================================================
def fig_convergence():
    from .observables import autocorrelation
    fig, axes = plt.subplots(1, 3, figsize=(9.4, 2.8))
    # (a) equilibration traces for a few (L,T)
    ax = axes[0]
    files = sorted((DATA_RAW / "timeseries").glob("research_L*_T4.4*.npz"))[:4]
    for i, f in enumerate(files):
        d = np.load(f)
        e = d["energies"] / int(d["L"]) ** 3
        ax.plot(e - e[-1], lw=0.6, color=ps.colour(i),
                label=ps.label_size(int(d["L"])))
    ax.set_xlabel("measurement index")
    ax.set_ylabel(r"$e-\bar e_{\rm final}$")
    ax.set_yscale("symlog", linthresh=1e-3)
    ax.legend(fontsize=6.2)
    ax.set_title("thermalisation of the energy", fontsize=8)
    # (b) autocorrelation functions at T_c
    ax = axes[1]
    for i, L in enumerate(sorted({int(p.stem.split("_L")[1].split("_")[0])
                                  for p in (DATA_RAW / "timeseries").glob("research_L*_T4.51*.npz")})):
        f = DATA_RAW / "timeseries" / f"research_L{L}_T4.5115_r0.npz"
        if not f.exists():
            continue
        d = np.load(f)
        rho = autocorrelation(d["energies"])
        ax.semilogy(np.arange(1, 60), np.abs(rho[1:60]), "-", lw=0.8, color=ps.colour(i),
                    label=ps.label_size(L))
    ax.set_xlabel(r"lag $\tau$  [measurements]")
    ax.set_ylabel(r"$|\rho_E(\tau)|$")
    ax.legend(fontsize=6.2)
    ax.set_title(r"energy autocorrelation at $T_c$", fontsize=8)
    # (c) tau_E and tau_|m| versus L at Tc
    ax = axes[2]
    df = pd.read_csv(DATA_RAW / "research_merged.csv")
    g = df[np.isclose(df["T"], 4.5115)]
    ax.loglog(g.L, g.tau_E, "o-", ms=3, color=ps.colour(0), label=r"$\tau_E$")
    ax.loglog(g.L, g.tau_M, "s-", ms=3, color=ps.colour(1), label=r"$\tau_{|m|}$")
    ax.set_xlabel(r"$L$"); ax.set_ylabel(r"$\tau_{\rm int}$  [measurements]")
    ax.legend(fontsize=6.5)
    ax.set_title("integrated autocorrelation times", fontsize=8)
    fig.tight_layout()
    ps.save(fig, "fig17_convergence", RESULTS_FIG)
    plt.close(fig)
    return "fig17_convergence"


# ======================================================================================
# 18. GPR with uncertainty
# ======================================================================================
def fig_gpr():
    from .gaussian_process import gpr_peak, spline_peak, parabola_peak
    df = _thermo()
    Ls = sorted(df.L.unique())
    show = [Ls[min(len(Ls) - 1, 1)], Ls[len(Ls) // 2], Ls[-1]]
    fig, axes = plt.subplots(1, len(show), figsize=(9.2, 2.8), sharey=True)
    for ax, L in zip(np.atleast_1d(axes), show):
        g = df[df.L == L].sort_values("T")
        g = g[(g["T"] > 4.2) & (g["T"] < 4.9)]
        ax.errorbar(g["T"], g.cv, yerr=g.cv_err, fmt="o", ms=2.4, lw=0.6, color="k",
                    label="MC")
        gp = gpr_peak(g["T"].values, g.cv.values, g.cv_err.values, n_boot=25, seed=int(L))
        ax.plot(gp["T_grid"], gp["mean"], "-", color=ps.colour(0), lw=0.9, label="GPR")
        ax.fill_between(gp["T_grid"], gp["mean"] - 2 * gp["sd"], gp["mean"] + 2 * gp["sd"],
                        color=ps.colour(0), alpha=0.18, label=r"GPR $\pm2\sigma$")
        tp, cp = spline_peak(g["T"].values, g.cv.values)
        ax.axvline(gp["T_peak"], color=ps.colour(1), ls="--", lw=0.8)
        ax.plot([tp], [cp], "*", color=ps.colour(2), ms=7, label="spline peak")
        ax.set_xlabel(r"$T$  [$J/k_B$]")
        ax.set_title(rf"$L={L}$: $T_{{\rm peak}}=%.3f\pm%.3f$, $C_{{v,\max}}=%.2f\pm%.2f$"
                     % (gp["T_peak"], gp["T_peak_err"], gp["Cv_peak"], gp["Cv_peak_err"]),
                     fontsize=7.2)
        ax.legend(fontsize=6.0, loc="upper right")
    np.atleast_1d(axes)[0].set_ylabel(r"$C_v$  [$k_B$/spin]")
    fig.tight_layout()
    ps.save(fig, "fig18_gpr_peaks", RESULTS_FIG)
    plt.close(fig)
    return "fig18_gpr_peaks"


# ======================================================================================
# 19. schematic
# ======================================================================================
def fig_schematic():
    """Schematic (T, L) diagram of the mean-field region -- clearly marked as a sketch."""
    fig, ax = plt.subplots(figsize=(3.7, 3.0))
    L = np.logspace(0.7, 2.3, 300)
    # cartoon: width of the mean-field window ~ L^{-1/nu}
    for c, lab in ((1.0, "Landau window ~ L^{-1/nu}"),):
        w = c * L ** (-1 / ISING_EXPONENTS["nu"])
        ax.fill_between(L, TC_REF - w, TC_REF + w, color="C0", alpha=0.35, label=lab)
    ax.axhline(TC_REF, color="k", lw=0.8, ls="--", label=r"$T_c$")
    ax.set_xscale("log")
    ax.set_xlabel(r"$L$")
    ax.set_ylabel(r"$T$  [$J/k_B$]")
    ax.set_title("SCHEMATIC (not simulation data)", fontsize=8)
    ax.legend(loc="upper right", fontsize=6.5)
    ax.set_ylim(TC_REF - 0.15, TC_REF + 0.15)
    fig.tight_layout()
    ps.save(fig, "fig19_mean_field_region_schematic", RESULTS_FIG)
    plt.close(fig)
    return "fig19_mean_field_region_schematic"


# ======================================================================================
# driver
# ======================================================================================
ALL = dict(
    f01=fig_landau_free_energy, f02=fig_landau_coefficients, f03=fig_tc_scaling,
    f04=fig_coefficient_scaling, f05=fig_coexistence, f06=fig_energy, f07=fig_magnetization,
    f08=fig_susceptibility, f09=fig_specific_heat, f10=fig_cv_peak_height,
    f11=fig_cv_peak_temperature, f12=fig_exponent_estimates, f13=fig_collapse,
    f14=fig_collapse_quality, f15=fig_tc_comparison, f16=fig_delta_T,
    f17=fig_convergence, f18=fig_gpr,
    f19=fig_schematic,
)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", nargs="*", default=None, help="subset of keys, e.g. f09 f10")
    args = ap.parse_args(argv)
    ensure_dirs()
    keys = args.only or list(ALL)
    made = []
    for k in keys:
        fn = ALL.get(k)
        if fn is None:
            print("unknown figure", k); continue
        try:
            r = fn()
            print("made", r)
            made.append(r)
        except Exception as exc:
            print("FAILED", k, repr(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
