"""Finite-size scaling analysis: peak scaling, exponent fits, data collapse, metrics.

Everything here is model-agnostic: the same routines are applied with

* classical / Landau exponents   alpha = 0,  beta = 0.5,  gamma = 1,    nu = 0.5
* 3D Ising exponents             alpha = 0.110, beta = 0.326, gamma = 1.237, nu = 0.630
* free (fitted) effective exponents

so that the comparison required by the project is quantitative and not visual.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import curve_fit
from scipy.interpolate import UnivariateSpline

from .ising_model import ISING_EXPONENTS, MEAN_FIELD_EXPONENTS, TC_REF


# --------------------------------------------------------------------------------------
# generic power-law fitting
# --------------------------------------------------------------------------------------
def _model_reg(x, A, n, C):
    return C + A * np.power(x, n)


def _model_reg_corr(x, A, n, C, b, omega):
    return C + A * np.power(x, n) * (1.0 + b * np.power(x, -omega))


def _model_tc(x, Tc, A, nu):
    return Tc + A * np.power(x, -1.0 / nu)


def fit_power_law(x, y, sigma=None, with_correction=False, p0=None, bounds=None,
                  omega=1.0):
    """Least-squares fit of y = C + A x^n  (optionally *(1 + b x^-omega)).

    Returns dict with parameters, covariance, chi2/dof, AIC, BIC, and the model name.
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if sigma is None:
        sigma = np.ones_like(y)
    sigma = np.maximum(np.asarray(sigma, float), 1e-12)
    if with_correction:
        f = lambda x, A, n, C, b: _model_reg_corr(x, A, n, C, b, omega)
        p0 = p0 or [1.0, 0.5, 0.0, 0.1]
        names = ["A", "n", "C", "b"]
    else:
        f = _model_reg
        p0 = p0 or [1.0, 0.5, 0.0]
        names = ["A", "n", "C"]
    try:
        popt, pcov = curve_fit(f, x, y, p0=p0, sigma=sigma, absolute_sigma=True,
                               maxfev=200000, bounds=bounds or (-np.inf, np.inf))
    except Exception as exc:  # pragma: no cover
        return dict(ok=False, error=repr(exc), names=names)
    resid = (y - f(x, *popt)) / sigma
    chi2 = float(np.sum(resid**2))
    dof = max(1, len(y) - len(popt))
    n = len(y)
    aicc = chi2 + 2 * len(popt) + 2 * len(popt) * (len(popt) + 1) / max(1, n - len(popt) - 1)
    return dict(ok=True, names=names, params=dict(zip(names, popt)),
                errs=dict(zip(names, np.sqrt(np.abs(np.diag(pcov))))),
                cov=pcov, chi2=chi2, dof=dof, chi2_red=chi2 / dof,
                p_value=float(1 - __import__("scipy.stats", fromlist=["chi2"]).chi2.cdf(chi2, dof)),
                aicc=float(aicc), bic=float(chi2 + len(popt) * np.log(n)),
                model="power+corr" if with_correction else "power")


def fit_pseudocritical(x, Tpeak, sigma=None, Tc_fixed=None):
    """Fit T_peak(L) = Tc + A L^(-1/nu); optionally fix Tc and fit nu only."""
    x = np.asarray(x, float)
    T = np.asarray(Tpeak, float)
    sigma = np.ones_like(T) if sigma is None else np.maximum(np.asarray(sigma, float), 1e-12)
    if Tc_fixed is None:
        f = _model_tc
        p0 = [TC_REF, 5.0, 0.63]
        bounds = ([3.0, -100, 0.05], [6.0, 100, 5.0])
        names = ["Tc", "A", "nu"]
    else:
        f = lambda x, A, nu: Tc_fixed + A * np.power(x, -1.0 / nu)
        p0 = [5.0, 0.63]
        bounds = ([-100, 0.05], [100, 5.0])
        names = ["A", "nu"]
    try:
        popt, pcov = curve_fit(f, x, T, p0=p0, sigma=sigma, absolute_sigma=True,
                               maxfev=200000, bounds=bounds)
    except Exception as exc:  # pragma: no cover
        return dict(ok=False, error=repr(exc))
    resid = (T - f(x, *popt)) / sigma
    chi2 = float(np.sum(resid**2))
    dof = max(1, len(T) - len(popt))
    return dict(ok=True, names=names, params=dict(zip(names, popt)),
                errs=dict(zip(names, np.sqrt(np.abs(np.diag(pcov))))), cov=pcov,
                chi2=chi2, dof=dof, chi2_red=chi2 / dof)


def jackknife_fit(fitter, x, y, sigma=None, **kwargs):
    """Delete-one-point jackknife of any fitter(x, y, sigma, **kwargs) -> params dict."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    n = len(x)
    full = fitter(x, y, sigma, **kwargs)
    if not full.get("ok", False):
        return full
    names = list(full["params"].keys())
    vals = {k: [] for k in names}
    for i in range(n):
        mask = np.ones(n, bool)
        mask[i] = False
        r = fitter(x[mask], y[mask],
                   None if sigma is None else np.asarray(sigma)[mask], **kwargs)
        if r.get("ok", False):
            for k in names:
                vals[k].append(r["params"][k])
    jk = {k: float(np.sqrt((n - 1) / n * np.sum((np.asarray(v) - np.mean(v)) ** 2)))
          for k, v in vals.items()}
    full["errs_jackknife"] = jk
    return full


# --------------------------------------------------------------------------------------
# specific-heat peak analysis
# --------------------------------------------------------------------------------------
def peak_from_curve(T, Cv, kind="spline", tmin=None, tmax=None):
    """Locate the maximum of Cv(T) using a cubic spline on the measured points.

    Returns (T_peak, Cv_peak).  For the GPR-based estimate use
    ``src.gaussian_process.gpr_peak``; the two are compared in the report.
    """
    T = np.asarray(T, float)
    Cv = np.asarray(Cv, float)
    order = np.argsort(T)
    T, Cv = T[order], Cv[order]
    if tmin is not None and tmax is not None:
        sel = (T >= tmin) & (T <= tmax)
        T, Cv = T[sel], Cv[sel]
    i = int(np.argmax(Cv))
    # local quadratic refinement on the three points around the maximum
    if 0 < i < len(T) - 1:
        p = np.polyfit(T[i - 1:i + 2], Cv[i - 1:i + 2], 2)
        if p[0] < 0:
            tp = -p[1] / (2 * p[0])
            if T[i - 1] <= tp <= T[i + 1]:
                return float(tp), float(np.polyval(p, tp))
    return float(T[i]), float(Cv[i])


def peak_uncertainties(T, Cv, Cve, n_boot=300, seed=0, window=None):
    """Bootstrap the peak position/height from the error bars of Cv (Gaussian noise).

    ``window`` defaults to 2.5 local grid spacings around the measured maximum.  A wide
    window (e.g. +-0.25 in T) is *wrong* for the coarser grids used here: a global
    parabola through 15+ points is dominated by the wings and can put the "peak" at
    T = 4.35 instead of 4.50 (this happened at L = 32 with the first temperature grid).
    """
    rng = np.random.default_rng(seed)
    T = np.asarray(T, float)
    Cv = np.asarray(Cv, float)
    Cve = np.asarray(Cve, float)
    order = np.argsort(T)
    T, Cv, Cve = T[order], Cv[order], Cve[order]
    dT = float(np.median(np.diff(T))) if T.size > 1 else 0.02
    win = 2.5 * dT if window is None else float(window)
    i = int(np.argmax(Cv))
    sel = np.abs(T - T[i]) <= win
    Tp, Cp = [], []
    for _ in range(n_boot):
        sim = Cv[sel] + rng.normal(0, np.maximum(Cve[sel], 1e-6))
        t, c = peak_from_curve(T[sel], sim)
        Tp.append(t)
        Cp.append(c)
    tp, cp = peak_from_curve(T[sel], Cv[sel])
    return dict(T_peak=tp, T_peak_err=float(np.std(Tp, ddof=1)),
                Cv_peak=cp, Cv_peak_err=float(np.std(Cp, ddof=1)),
                T_peak_boot=np.array(Tp), Cv_peak_boot=np.array(Cp))


def peak_table(df, temperature_window=(4.0, 5.2)):
    """Per-lattice specific-heat peak: position, height and bootstrap uncertainties.

    ``df`` must contain columns L, T, cv, cv_err.  Only measured points are used (no
    synthetic interpolation); the maximum is refined by a local parabola.
    """
    rows = []
    for L, g in df.groupby("L"):
        g = g.sort_values("T")
        sel = (g["T"] >= temperature_window[0]) & (g["T"] <= temperature_window[1])
        g = g[sel]
        if len(g) < 3:
            continue
        r = peak_uncertainties(g["T"].values, g.cv.values, g.cv_err.values, seed=int(L) * 31 + 7)
        # width of the peak: half-maximum full width from a spline of Cv(T)
        width = peak_width(g["T"].values, g.cv.values, r["Cv_peak"])
        rows.append(dict(L=int(L), T_peak=r["T_peak"], T_peak_err=r["T_peak_err"],
                         cv_peak=r["Cv_peak"], cv_peak_err=r["Cv_peak_err"],
                         fwhm=width, n_points=len(g),
                         dT_grid=float(np.min(np.diff(np.sort(g["T"].values)))),
                         T_window=(float(g["T"].min()), float(g["T"].max()))))
    return rows


def peak_width(T, Cv, Cv_peak):
    """Full width at half maximum of the Cv(T) peak (linear interpolation)."""
    T = np.asarray(T, float)
    Cv = np.asarray(Cv, float)
    order = np.argsort(T)
    T, Cv = T[order], Cv[order]
    half = 0.5 * (Cv_peak + np.min(Cv))
    i = int(np.argmax(Cv))
    left = None
    for j in range(i, 0, -1):
        if Cv[j] <= half <= Cv[j - 1]:
            left = T[j] + (T[j - 1] - T[j]) * (half - Cv[j]) / (Cv[j - 1] - Cv[j])
            break
    right = None
    for j in range(i, len(T) - 1):
        if Cv[j] <= half <= Cv[j + 1]:
            right = T[j] + (T[j + 1] - T[j]) * (half - Cv[j]) / (Cv[j + 1] - Cv[j])
            break
    if left is None or right is None:
        return float("nan")
    return float(right - left)


def fit_cv_peak_scaling(L, Cv_max, Cv_max_err, with_correction=False, n_fit_min=3,
                        L_exclude=()):
    """Fit Cv_max(L) = C_reg + A L^(alpha/nu)  (optionally with a (1+b L^-omega) factor).

    Returns the fit plus the implied alpha/nu with its uncertainty, and the comparison
    values alpha/nu = 0 (Landau) and 0.175 (3D Ising).
    """
    L = np.asarray(L, float)
    y = np.asarray(Cv_max, float)
    e = np.asarray(Cv_max_err, float)
    mask = np.ones_like(L, bool)
    for lx in L_exclude:
        mask &= L != lx
    mask &= L >= n_fit_min
    res = fit_power_law(L[mask], y[mask], e[mask], with_correction=with_correction,
                        p0=[1.0, 0.175, 0.0, 0.1])
    if not res.get("ok", False):
        return res
    res["alpha_over_nu"] = res["params"]["n"]
    res["alpha_over_nu_err"] = res["errs"]["n"]
    res["L_used"] = L[mask].tolist()
    res["alpha_implied_meanfield"] = res["alpha_over_nu"] * MEAN_FIELD_EXPONENTS["nu"]
    res["alpha_implied_ising"] = res["alpha_over_nu"] * ISING_EXPONENTS["nu"]
    return res


def compare_scaling_hypotheses(bg_tables, L_exclude=(), omega=0.83):
    """Score nested hypotheses for the growth of the specific-heat maximum.

    ``bg_tables`` is a list of dicts, one per estimate of the *regular background*:
    ``dict(name=str, L=array, y=array, y_err=array, C_reg=array, C_reg_err=array)``.  The
    background is interpolated from the measured $C_v(T=4.9,L)$, i.e. outside the
    finite-size rounding region, so it is independent of the fit range and common to all
    hypotheses.  The hypotheses differ *only* in how the singular part grows:

    ==================  ===================================  ========  ======
    hypothesis          singular part                        params    meaning
    ==================  ===================================  ========  ======
    ``landau``          $A$                                  1         jump, no growth
    ``landau_plus_1_over_L``  $c_1/L$                        1         jump + rounding
    ``ising``           $A L^{\alpha/\nu}$, $\alpha/\nu$ fija 1         Ising
    ``free``            $A L^{n}$                            2         free exponent
    ==================  ===================================  ========  ======

    Returns, per background model, the chi^2, dof, BIC, AIC and Akaike weight of each
    hypothesis (weights sum to 1 across the four).  Note that the constant ``A`` is free in
    the Landau hypothesis: the test is whether the *growth* is consistent with zero, not
    whether the singular part is absent.
    """
    L = np.asarray(bg_tables[0]["L"], float)
    y = np.asarray(bg_tables[0]["y"], float)
    e = np.asarray(bg_tables[0]["y_err"], float)
    mask = np.ones_like(L, bool)
    for lx in L_exclude:
        mask &= L != lx
    out = {}
    nfix = ISING_EXPONENTS["alpha"] / ISING_EXPONENTS["nu"]

    def fit1(x, yy, ee, model, p0):
        popt, pcov = curve_fit(lambda xx, A: model(xx, A), x, yy, p0=p0, sigma=ee,
                               absolute_sigma=True, maxfev=200000)
        chi = float(np.sum(((yy - model(x, *popt)) / ee) ** 2))
        return popt, chi

    for bg in bg_tables:
        C = np.asarray(bg["C_reg"], float)[mask]
        Ce = np.asarray(bg["C_reg_err"], float)[mask]
        x, yy = L[mask], y[mask]
        ee = np.sqrt(e[mask] ** 2 + Ce ** 2)
        n = len(x)
        res = {}
        # H: Landau jump -> singular part constant (amplitude free)
        f_const = lambda xx, A: C + A
        p, chi = fit1(x, yy, ee, f_const, [float(np.mean(yy - C))])
        res["landau"] = dict(params=dict(A=p[0]), chi2=chi, dof=n - 1,
                             chi2_red=chi / max(1, n - 1), n_params=1,
                             bic=chi + np.log(n), aic=chi + 2)
        # H: jump + 1/L rounding
        f_inv = lambda xx, A: C + A / xx
        p, chi = fit1(x, yy, ee, f_inv, [1.0])
        res["landau_plus_1_over_L"] = dict(params=dict(A=p[0]), chi2=chi, dof=n - 1,
                                           chi2_red=chi / max(1, n - 1), n_params=1,
                                           bic=chi + np.log(n), aic=chi + 2)
        # H: Ising exponent fixed
        f_is = lambda xx, A: C + A * np.power(xx, nfix)
        p, chi = fit1(x, yy, ee, f_is, [0.1])
        res["ising"] = dict(params=dict(A=p[0]), alpha_over_nu=nfix, chi2=chi, dof=n - 1,
                            chi2_red=chi / max(1, n - 1), n_params=1, bic=chi + np.log(n),
                            aic=chi + 2)
        # H: free exponent
        f_free = lambda xx, A, nn: C + A * np.power(xx, nn)
        try:
            p3, c3 = curve_fit(f_free, x, yy, p0=[0.1, nfix], sigma=ee, absolute_sigma=True,
                               maxfev=200000, bounds=([-np.inf, -1.0], [np.inf, 2.0]))
            chi3 = float(np.sum(((yy - f_free(x, *p3)) / ee) ** 2))
            res["free"] = dict(params=dict(A=p3[0], n=p3[1]),
                               errs=dict(A=float(np.sqrt(c3[0, 0])),
                                         n=float(np.sqrt(c3[1, 1]))),
                               chi2=chi3, dof=n - 2, chi2_red=chi3 / max(1, n - 2),
                               n_params=2, bic=chi3 + 2 * np.log(n), aic=chi3 + 4)
        except Exception as exc:                                    # pragma: no cover
            res["free"] = dict(error=repr(exc))
        keys = [k for k, v in res.items() if "chi2" in v]
        best = min(res[k]["aic"] for k in keys)
        w = {k: float(np.exp(-0.5 * (res[k]["aic"] - best))) for k in keys}
        norm = sum(w.values())
        for k in keys:
            res[k]["akaike_weight"] = w[k] / norm
            res[k]["delta_chi2_vs_landau"] = res[k]["chi2"] - res["landau"]["chi2"]
        res["background_model"] = bg["name"]
        res["L_used"] = x.tolist()
        res["n_points"] = n
        out[bg["name"]] = res
    return out


# --------------------------------------------------------------------------------------
# delta-T(L) = |Tc_Landau(L) - T_peak(L)|
# --------------------------------------------------------------------------------------
def fit_delta_T(L, dT, dT_err, with_offset=False):
    """Fit Delta T(L) = C + A L^(-p) (offset optional) and return p with uncertainty."""
    L = np.asarray(L, float)
    dT = np.asarray(dT, float)
    e = np.maximum(np.asarray(dT_err, float), 1e-9)
    if with_offset:
        f = lambda x, A, p, C: C + A * np.power(x, -p)
        p0 = [0.5, 0.6, 0.0]
        bounds = ([0, 0.05, -1], [100, 5.0, 1])
        names = ["A", "p", "C"]
    else:
        f = lambda x, A, p: A * np.power(x, -p)
        p0 = [0.5, 0.6]
        bounds = ([0, 0.05], [100, 5.0])
        names = ["A", "p"]
    # fit in log space for stability (dT > 0 required)
    ok = dT > 0
    if ok.sum() < 3:
        return dict(ok=False, error="fewer than 3 positive points")
    popt, pcov = curve_fit(f, L[ok], dT[ok], p0=p0, sigma=e[ok], absolute_sigma=True,
                           maxfev=100000, bounds=bounds)
    resid = (dT[ok] - f(L[ok], *popt)) / e[ok]
    return dict(ok=True, names=names, params=dict(zip(names, popt)),
                errs=dict(zip(names, np.sqrt(np.abs(np.diag(pcov))))),
                chi2=float(np.sum(resid**2)), dof=int(ok.sum() - len(popt)),
                chi2_red=float(np.sum(resid**2) / max(1, ok.sum() - len(popt))))


# --------------------------------------------------------------------------------------
# data collapse and its quality metric
# --------------------------------------------------------------------------------------
def collapse_metric(x, y, n_bins=25, min_per_bin=3):
    """Objective quality metric of a data collapse.

    The scaled data (x_i, y_i) are sorted by x, binned, and the mean-squared deviation
    of y from the bin means is compared with the total variance of y:

        S = 1 - ( MS_within / MS_total )        (i.e. an R^2-like collapse quality)

    A perfect collapse gives S -> 1; a failed collapse gives S -> 0.  ``MS_within`` is
    normalised by the number of degrees of freedom inside the bins.  Because the metric
    is computed on *scaled* data, it can be compared between different exponent choices.
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    order = np.argsort(x)
    x, y = x[order], y[order]
    edges = np.quantile(x, np.linspace(0, 1, n_bins + 1))
    ss_within, n_within = 0.0, 0
    for a, b in zip(edges[:-1], edges[1:]):
        m = (x >= a) & (x <= b)
        if m.sum() >= min_per_bin:
            ss_within += float(np.sum((y[m] - y[m].mean()) ** 2))
            n_within += int(m.sum()) - 1
    ss_total = float(np.sum((y - y.mean()) ** 2))
    if ss_total <= 0 or n_within <= 0:
        return dict(quality=float("nan"), ms_within=float("nan"), ms_total=ss_total)
    ms_within = ss_within / n_within
    ms_total = ss_total / max(1, len(y) - 1)
    return dict(quality=float(1.0 - ms_within / ms_total), ms_within=ms_within,
                ms_total=ms_total, n_bins=n_bins)


def collapse_scan(T, Cv, L, alphas_over_nu, nus, Tc=TC_REF, C_reg=None,
                  weight=None, n_bins=25):
    """Scan (alpha/nu, nu) and return the collapse quality for each pair.

    Scaled variables (project specification):
        x = t L^(1/nu),      y = [Cv(T,L) - C_reg] L^(-alpha/nu),    t = (T-Tc)/Tc
    ``C_reg`` may be a per-temperature array (background estimated from the largest L)
    or None (no background subtraction).
    """
    T = np.asarray(T, float)
    Cv = np.asarray(Cv, float)
    L = np.asarray(L, float)
    t = (T - Tc) / Tc
    out = np.full((len(alphas_over_nu), len(nus)), np.nan)
    for i, a in enumerate(alphas_over_nu):
        for j, nu in enumerate(nus):
            x = t * np.power(L, 1.0 / nu)
            y = (Cv if C_reg is None else Cv - C_reg) * np.power(L, -a)
            sel = np.isfinite(x) & np.isfinite(y)
            if sel.sum() < 20:
                continue
            out[i, j] = collapse_metric(x[sel], y[sel], n_bins=n_bins)["quality"]
    return out


def background_estimate(T_grid, Cv, L, degree=2):
    """Regular part of Cv(T) estimated from the largest available lattice.

    The background is smooth in T; we fit a low-order polynomial to the largest-L data
    *outside* the critical window |T - Tc| < 0.25 (where the singular part dominates).
    This is the standard way of separating C_reg from the critical contribution, and the
    sensitivity of the final exponents to that choice is reported explicitly.
    """
    T_grid = np.asarray(T_grid, float)
    Cv = np.asarray(Cv, float)
    L = np.asarray(L, float)
    lmax = L.max()
    sel = (L == lmax) & (np.abs(T_grid - TC_REF) > 0.25)
    if sel.sum() < degree + 1:
        return lambda T: np.zeros_like(np.asarray(T, float))
    coef = np.polyfit(T_grid[sel], Cv[sel], degree)
    return lambda T: np.polyval(coef, np.asarray(T, float))
