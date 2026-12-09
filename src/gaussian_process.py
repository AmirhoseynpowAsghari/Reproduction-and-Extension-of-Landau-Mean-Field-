"""Gaussian-process regression and classical interpolation for specific-heat peaks.

The task: given noisy Cv(T) at discrete temperatures, estimate (i) the peak height, (ii)
the peak position and (iii) their uncertainties.  Four methods are compared on the *same*
Monte Carlo data:

1. local parabola through the three points around the maximum (``spline_method``/naive),
2. cubic spline interpolation of the measured points,
3. conventional nonlinear least squares (a skewed Lorentzian / pseudo-critical form),
4. Gaussian process regression with a squared-exponential kernel plus white noise
   (``gpr_peak``), where the noise level is given by the Monte Carlo error bars,
5. histogram reweighting from a nearby simulation temperature (``reweight_peak``),
   which uses extra information and is therefore expected to win when the natural
   temperature spacing is coarse.

GPR is used strictly as an interpolator/smoother: the physical interpretation of the
peak and of its L-dependence is done with finite-size scaling, not with the regressor.
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import UnivariateSpline, interp1d
from scipy.optimize import curve_fit
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel, Matern


# --------------------------------------------------------------------------------------
# 1-3: classical estimators
# --------------------------------------------------------------------------------------
def parabola_peak(T, Cv):
    T = np.asarray(T, float)
    Cv = np.asarray(Cv, float)
    i = int(np.argmax(Cv))
    if i == 0 or i == len(T) - 1:
        return float(T[i]), float(Cv[i])
    p = np.polyfit(T[i - 1:i + 2], Cv[i - 1:i + 2], 2)
    if p[0] >= 0:
        return float(T[i]), float(Cv[i])
    tp = -p[1] / (2 * p[0])
    return float(tp), float(np.polyval(p, tp))


def spline_peak(T, Cv, wieghts=None, s_factor=1.0, n_grid=4000):
    """Cubic smoothing spline peak.  ``s`` is scaled to the data noise level."""
    T = np.asarray(T, float)
    Cv = np.asarray(Cv, float)
    order = np.argsort(T)
    T, Cv = T[order], Cv[order]
    noise = np.std(np.diff(Cv)) / np.sqrt(2) if len(Cv) > 3 else 0.0
    s = s_factor * len(T) * max(noise, 1e-6) ** 2
    spl = UnivariateSpline(T, Cv, k=3, s=s)
    tg = np.linspace(T.min(), T.max(), n_grid)
    cg = spl(tg)
    i = int(np.argmax(cg))
    return float(tg[i]), float(cg[i])


def skewed_peak_model(T, A, Tpeak, w, a):
    """Phenomenological skewed peak: A / (1 + ((T-Tpeak)/w)^2 * (1 + a*sign))"""
    d = (T - Tpeak) / w
    return A / (1.0 + d**2 * (1.0 + a * np.tanh(d)))


def nonlinear_peak(T, Cv, Cve=None, p0=None):
    T = np.asarray(T, float)
    Cv = np.asarray(Cv, float)
    sig = np.ones_like(Cv) if Cve is None else np.maximum(np.asarray(Cve, float), 1e-6)
    i = int(np.argmax(Cv))
    p0 = p0 or [Cv[i], T[i], 0.15, 0.0]
    try:
        popt, pcov = curve_fit(skewed_peak_model, T, Cv, p0=p0, sigma=sig,
                               absolute_sigma=True, maxfev=200000,
                               bounds=([0, T.min(), 1e-3, -0.99], [10 * Cv.max(), T.max(), 5, 0.99]))
    except Exception:
        return float("nan"), float("nan"), float("nan")
    return float(popt[1]), float(popt[0]), float(np.sqrt(abs(pcov[1, 1])))


# --------------------------------------------------------------------------------------
# 4: Gaussian process regression
# --------------------------------------------------------------------------------------
def gpr_fit(T, Cv, Cve, kernel="rbf", length_scale=0.2, n_restarts=3, normalize=True):
    """GPR with a squared-exponential (or Matern) kernel + white noise.

    The white-noise level is initialised at the mean Monte Carlo variance and bounded
    to remain of that order, which prevents the GP from interpolating the noise.
    Returns the fitted model and a predictive callable.
    """
    T = np.asarray(T, float)
    Cv = np.asarray(Cv, float)
    Cve = np.maximum(np.asarray(Cve, float), 1e-6)
    X = (T - T.mean()) / T.std()
    y = Cv
    sigma_y = Cve
    base = ConstantKernel(y.var() + 1e-9, (1e-6, 1e6))
    if kernel == "rbf":
        k = base * RBF(length_scale=length_scale, length_scale_bounds=(0.02, 5.0))
    else:
        k = base * Matern(length_scale=length_scale, length_scale_bounds=(0.02, 5.0), nu=1.5)
    k += WhiteKernel(noise_level=np.mean(sigma_y**2), noise_level_bounds=(1e-8, 10.0))
    gp = GaussianProcessRegressor(kernel=k, alpha=1e-8, normalize_y=True,
                                  n_restarts_optimizer=n_restarts, random_state=0)
    gp.fit(X[:, None], y)
    tmean, tstd = T.mean(), T.std()

    def predict(Tq):
        Xq = (np.asarray(Tq, float) - tmean) / tstd
        mu, sd = gp.predict(Xq[:, None], return_std=True)
        return mu, sd

    return dict(gp=gp, predict=predict, kernel=str(gp.kernel_), tmean=tmean, tstd=tstd,
                X=X, y=y)


def gpr_peak(T, Cv, Cve, n_grid=3000, n_boot=300, seed=0, **kwargs):
    """GPR peak estimate with a bootstrap over the Monte Carlo error bars."""
    rng = np.random.default_rng(seed)
    fit = gpr_fit(T, Cv, Cve, **kwargs)
    tg = np.linspace(np.min(T), np.max(T), n_grid)
    mu, sd = fit["predict"](tg)
    i = int(np.argmax(mu))
    tp, cp = float(tg[i]), float(mu[i])
    # bootstrap: resample the data within their error bars and refit
    T = np.asarray(T, float)
    Cv = np.asarray(Cv, float)
    Cve = np.asarray(Cve, float)
    tps, cps = [], []
    for _ in range(n_boot):
        ysim = Cv + rng.normal(0, Cve)
        try:
            f2 = gpr_fit(T, ysim, Cve, **kwargs)
            m2, _ = f2["predict"](tg)
            j = int(np.argmax(m2))
            tps.append(tg[j])
            cps.append(float(m2[j]))
        except Exception:  # pragma: no cover
            continue
    return dict(T_peak=tp, T_peak_err=float(np.std(tps, ddof=1)) if tps else np.nan,
                Cv_peak=cp, Cv_peak_err=float(np.std(cps, ddof=1)) if cps else np.nan,
                T_grid=tg, mean=mu, sd=sd, fit=fit, kernel=fit["kernel"],
                T_peak_boot=np.array(tps), Cv_peak_boot=np.array(cps))


# --------------------------------------------------------------------------------------
# 5: histogram reweighting peak
# --------------------------------------------------------------------------------------
def reweight_peak(hist_pairs, L, T_query, Cve_scale=1.0):
    """Cv(T) from combined single-histogram reweighting of (T0, E-histogram) pairs.

    ``hist_pairs`` is a list of (T0, ehist) tuples; the histograms are combined with
    their own Boltzmann factors.  Returns Cv at every requested T.
    """
    N = L**3
    out = np.zeros_like(np.asarray(T_query, float))
    for k, T in enumerate(np.atleast_1d(T_query)):
        Z = None
        E = None
        acc = []
        for T0, ehist in hist_pairs:
            E = np.arange(ehist.shape[0]) * 2.0 - 3 * N
            w = ehist.astype(float) * np.exp(-E * (1.0 / T - 1.0 / T0))
            acc.append(w)
        w = np.sum(acc, axis=0)
        Z = w.sum()
        if Z <= 0:
            out[k] = np.nan
            continue
        p = w / Z
        e1 = (p * E).sum()
        e2 = (p * E**2).sum()
        out[k] = (e2 - e1**2) / (N * T * T)
    return out


# --------------------------------------------------------------------------------------
# comparison harness
# --------------------------------------------------------------------------------------
def compare_peak_methods(df_LT, n_boot=150, seed=0, gpr_boot=60):
    """Run every peak estimator on one lattice size and tabulate the results."""
    T = np.asarray(df_LT["T"] if "T" in getattr(df_LT, "columns", []) else df_LT.T, float)
    T = np.asarray(df_LT["T"], float) if hasattr(df_LT, "columns") else np.asarray(T, float)
    Cv = np.asarray(df_LT.cv, float)
    Ce = np.asarray(df_LT.cv_err, float)
    order = np.argsort(T)
    T, Cv, Ce = T[order], Cv[order], Ce[order]
    res = {}
    tp, cp = parabola_peak(T, Cv)
    res["parabola"] = dict(T_peak=tp, Cv_peak=cp, T_peak_err=np.nan, Cv_peak_err=np.nan)
    tp, cp = spline_peak(T, Cv)
    res["spline"] = dict(T_peak=tp, Cv_peak=cp, T_peak_err=np.nan, Cv_peak_err=np.nan)
    tp, cp, tpe = nonlinear_peak(T, Cv, Ce)
    res["nonlinear"] = dict(T_peak=tp, Cv_peak=cp, T_peak_err=tpe, Cv_peak_err=np.nan)
    g = gpr_peak(T, Cv, Ce, seed=seed, n_boot=gpr_boot)
    res["gpr"] = dict(T_peak=g["T_peak"], Cv_peak=g["Cv_peak"],
                      T_peak_err=g["T_peak_err"], Cv_peak_err=g["Cv_peak_err"],
                      kernel=g["kernel"], T_grid=g["T_grid"], mean=g["mean"], sd=g["sd"])
    # bootstrap the classical estimators as well, for a fair comparison
    rng = np.random.default_rng(seed)
    boot = {k: [] for k in ("parabola", "spline", "nonlinear")}
    for _ in range(n_boot):
        ysim = Cv + rng.normal(0, np.maximum(Ce, 1e-6))
        boot["parabola"].append(parabola_peak(T, ysim))
        boot["spline"].append(spline_peak(T, ysim))
        r = nonlinear_peak(T, ysim, Ce)
        boot["nonlinear"].append((r[0], r[1]))
    for k in boot:
        arr = np.array(boot[k], dtype=float)
        res[k]["T_peak_err"] = float(np.nanstd(arr[:, 0], ddof=1))
        res[k]["Cv_peak_err"] = float(np.nanstd(arr[:, 1], ddof=1))
    return res


def interpolation_error_analysis(T, Cv, Cve, delta_grid=(0.02, 0.05, 0.1, 0.2), seed=0):
    """Sensitivity of the peak estimate to the temperature resolution.

    The measured grid is thinned by keeping every k-th point (k chosen so that the
    spacing matches ``delta_grid``), and every estimator is re-run.  This measures how
    much of the peak-height error is due to finite temperature resolution.
    """
    T = np.asarray(T, float)
    Cv = np.asarray(Cv, float)
    Cve = np.asarray(Cve, float)
    order = np.argsort(T)
    T, Cv, Cve = T[order], Cv[order], Cve[order]
    dT = np.median(np.diff(T))
    rows = []
    for d in delta_grid:
        step = max(1, int(round(d / max(dT, 1e-6))))
        Ts, Cs, Ces = T[::step], Cv[::step], Cve[::step]
        if len(Ts) < 6:
            continue
        r = compare_peak_methods(_df(Ts, Cs, Ces), seed=seed, gpr_boot=25)
        rows.append(dict(dT_target=d, dT_actual=float(np.median(np.diff(Ts))), n_points=len(Ts),
                         **{f"{k}_{p}": r[k][p] for k in r for p in ("T_peak", "Cv_peak")}))
    return rows


class _df:
    """Tiny dataframe-like container (avoids a pandas import cycle in this module)."""

    def __init__(self, T, cv, cv_err):
        self.T = T
        self.cv = cv
        self.cv_err = cv_err
