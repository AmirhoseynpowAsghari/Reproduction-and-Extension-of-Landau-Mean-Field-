"""Fluctuation observables, autocorrelation analysis and uncertainty estimation.

All estimators work on time series of the *total* energy E (integer, units of J) and
magnetization m = M/N obtained from a single Markov chain.  Correlated samples are
handled in three independent ways so that the uncertainty estimate itself can be
cross-checked:

* blocking  (Flyvbjerg-Petersen blocking transformation, ``blocking_error``),
* jackknife over blocks (``jackknife``),
* moving-block bootstrap (``bootstrap``).

Thermodynamic relations used (J = k_B = 1):

    C_v = (<E^2> - <E>^2) / (N T^2)
    chi = N (<m^2> - <|m|>^2) / T
    U_4 = 1 - <m^4> / (3 <m^2>^2)
"""

from __future__ import annotations

import numpy as np

# --------------------------------------------------------------------------------------
# autocorrelation
# --------------------------------------------------------------------------------------
def autocorrelation(x: np.ndarray) -> np.ndarray:
    """Normalised autocorrelation function rho(t), t = 0 .. len(x)-1 (FFT based)."""
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean()
    n = x.size
    pad = 1 << int(np.ceil(np.log2(2 * n)))
    f = np.fft.rfft(x, pad)
    acf = np.fft.irfft(f * np.conjugate(f), pad)[:n]
    acf /= acf[0]
    return acf


def integrated_autocorrelation_time(x: np.ndarray, c: float = 5.0) -> tuple[float, float, int]:
    """Integrated autocorrelation time with Sokal's automatic windowing.

    Returns (tau_int, tau_int_error, window).  ``tau_int`` is in units of the sampling
    interval, so the number of effectively independent samples is n/(2 tau_int).
    """
    rho = autocorrelation(x)
    n = rho.size
    if n < 4:
        return 0.5, float("nan"), 0
    tau = 0.5
    for t in range(1, n):
        tau += rho[t]
        if t >= c * tau:
            break
    window = t
    # Sokal's error estimate for the truncated sum
    err = tau * np.sqrt(2.0 * (2.0 * window + 1.0) / n)
    return float(tau), float(err), int(window)


# --------------------------------------------------------------------------------------
# error estimators
# --------------------------------------------------------------------------------------
def blocking_error(x: np.ndarray, n_blocks: int | None = None) -> float:
    """Standard error from Flyvbjerg-Petersen blocking (robust to correlations)."""
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    if n < 8:
        return float(np.std(x, ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
    if n_blocks is None:
        n_blocks = max(4, min(40, n // 20))
    # binary blocking as long as the block length divides nicely
    while n % 2 == 0 and n // 2 >= n_blocks:
        x = 0.5 * (x[0::2] + x[1::2])
        n = x.size
    return float(np.std(x, ddof=1) / np.sqrt(n))


def block_means(x: np.ndarray, n_blocks: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    edges = np.linspace(0, x.size, n_blocks + 1).astype(int)
    return np.array([x[a:b].mean() for a, b in zip(edges[:-1], edges[1:]) if b > a])


def jackknife(estimator, samples: np.ndarray, blocks: int = 32) -> tuple[float, float]:
    """Delete-one-block jackknife. ``estimator`` maps an array -> scalar."""
    bm = block_means(samples, blocks)
    n = bm.size
    vals = np.array([estimator(np.delete(bm, i)) for i in range(n)])
    theta = estimator(bm)
    err = np.sqrt((n - 1) / n * np.sum((vals - vals.mean()) ** 2))
    return float(theta), float(err)


def bootstrap(estimator, *arrays: np.ndarray, n_boot: int = 400, n_blocks: int = 32,
              seed: int = 12345) -> tuple[float, float, np.ndarray]:
    """Moving-block bootstrap of a scalar estimator of one or several series."""
    rng = np.random.default_rng(seed)
    blocks = [block_means(a, n_blocks) for a in arrays]
    n = blocks[0].size
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        vals.append(estimator(*[b[idx] for b in blocks]))
    vals = np.array(vals)
    theta = estimator(*[b.mean() for b in blocks])
    return float(theta), float(vals.std(ddof=1)), vals


# --------------------------------------------------------------------------------------
# observables
# --------------------------------------------------------------------------------------
def specific_heat(energies: np.ndarray, L: int, T: float) -> float:
    """C_v(T, L) = (<E^2> - <E>^2) / (N T^2)."""
    N = L**3
    return float((np.var(energies, ddof=1)) / (N * T * T))


def susceptibility(mags: np.ndarray, L: int, T: float) -> float:
    N = L**3
    return float(N * (np.mean(mags**2) - np.mean(np.abs(mags)) ** 2) / T)


def abs_magnetization(mags: np.ndarray) -> float:
    return float(np.mean(np.abs(mags)))


def binder_cumulant(mags: np.ndarray) -> float:
    m2 = np.mean(mags**2)
    m4 = np.mean(mags**4)
    return float(1.0 - m4 / (3.0 * m2 * m2))


def energy_per_spin(energies: np.ndarray, L: int) -> float:
    return float(np.mean(energies) / L**3)


def summarize_run(run: dict, n_boot: int = 300) -> dict:
    """Full observable set + uncertainties for one (L, T, replica) run."""
    L, T = run["L"], run["T"]
    N = L**3
    E = np.asarray(run["energies"], dtype=np.float64)
    M = np.asarray(run["mags"], dtype=np.float64)

    e = E.mean() / N
    e_err = blocking_error(E / N)
    cv = specific_heat(E, L, T)
    chi = susceptibility(M, L, T)
    mabs = abs_magnetization(M)
    u4 = binder_cumulant(M)

    tau_E, tau_E_err, _ = integrated_autocorrelation_time(E / N)
    tau_M, tau_M_err, _ = integrated_autocorrelation_time(np.abs(M))
    n_eff = E.size / (2.0 * max(tau_E, 0.5))

    def cv_est(e_block):
        # e_block are block means of E/N -> Cv = N var(e)/T^2 (bias-corrected)
        return N * np.var(e_block, ddof=1) / (T * T)

    def chi_est(m_block):
        return N * (np.mean(m_block**2) - np.mean(np.abs(m_block)) ** 2) / T

    # block bootstrap over the individual sample series (blocks internally averaged)
    cv_boot = _bootstrap_scalar(E / N, lambda x: cv_est(x), seed=hash((L, T, run.get("seed", 0))) % 2**32, n_boot=n_boot)
    chi_boot = _bootstrap_scalar(M, lambda x: chi_est(x), seed=hash((L, T, 7, run.get("seed", 0))) % 2**32, n_boot=n_boot)

    return dict(
        L=L, T=T, seed=run.get("seed", -1), algorithm=run.get("algorithm", "metropolis"),
        n_meas=len(E), n_equil=run.get("n_equil", -1), interval=run.get("interval", 1),
        acceptance=run.get("acceptance", float("nan")),
        e=e, e_err=e_err, cv=cv, cv_err=cv_boot[1], chi=chi, chi_err=chi_boot[1],
        m_abs=mabs, m_abs_err=blocking_error(np.abs(M)), binder=u4,
        binder_err=blocking_error(1.0 - M**4 / (3.0 * np.mean(M**2) ** 2)),
        tau_E=tau_E, tau_E_err=tau_E_err, tau_M=tau_M, tau_M_err=tau_M_err,
        n_eff=n_eff,
        # unnormalised moments for reweighting / cross-checks
        E_mean=float(E.mean()), E_var=float(np.var(E, ddof=1)),
        m2=float(np.mean(M**2)), m4=float(np.mean(M**4)),
    )


def _bootstrap_scalar(x: np.ndarray, estimator, seed: int, n_boot: int = 300,
                      n_blocks: int = 40, return_samples: bool = False):
    """Moving-block bootstrap of a *non-linear* functional of the series.

    Resampling the block means and applying the estimator to them is WRONG for
    variance-like functionals (it returns the variance *of the block means*, i.e. a
    factor ~n_blocks too small).  Here contiguous blocks of the original series are
    resampled with replacement and concatenated back into a pseudo-series of the original
    length, and the estimator is applied to that pseudo-series.

    With ``return_samples`` the bootstrap distribution is returned as well.
    """
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    n_blocks = int(min(max(4, n_blocks), max(4, n // 4)))
    block_len = n // n_blocks
    starts = np.arange(n_blocks) * block_len
    vals = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n_blocks, size=n_blocks)
        pseudo = np.concatenate([x[s:s + block_len] for s in starts[idx]])
        vals[i] = estimator(pseudo)
    out = (float(estimator(x)), float(vals.std(ddof=1)))
    return (*out, vals) if return_samples else out


def combine_replicas(runs: list[dict]) -> dict:
    """Combine independent replica summaries with inverse-variance weights."""
    cvs = np.array([r["cv"] for r in runs])
    cverr = np.array([r["cv_err"] for r in runs])
    chis = np.array([r["chi"] for r in runs])
    chierr = np.array([r["chi_err"] for r in runs])
    es = np.array([r["e"] for r in runs])
    eerr = np.array([r["e_err"] for r in runs])

    def wmean(v, err):
        """Inverse-variance mean with the error inflated by the observed scatter.

        With n replicas and reduced chi^2 > 1 the quoted errors are too small (or the
        replicas differ), so the error is inflated by sqrt(chi2_red); this is the standard
        PDG prescription and it is conservative by construction.
        """
        w = 1.0 / np.maximum(err, 1e-12) ** 2
        mu = np.sum(w * v) / np.sum(w)
        stat = np.sqrt(1.0 / np.sum(w))
        chi2_red = float(np.sum(w * (v - mu) ** 2) / max(1, len(v) - 1))
        return float(mu), float(max(stat, np.sqrt(chi2_red) * stat))

    cv, cv_err = wmean(cvs, cverr)
    chi, chi_err = wmean(chis, chierr)
    e, e_err = wmean(es, eerr)
    out = dict(runs[0])
    # uncertainties of the (unweighted) averages of the remaining observables
    def sem(key):
        v = np.array([r.get(key, np.nan) for r in runs], float)
        n = np.isfinite(v).sum()
        return float(np.nanstd(v, ddof=1) / np.sqrt(n)) if n > 1 else float("nan")

    out.update(
        n_replicas=len(runs),
        cv=cv, cv_err=cv_err, chi=chi, chi_err=chi_err, e=e, e_err=e_err,
        m_abs_err=sem("m_abs"), binder_err=sem("binder"),  # scatter between replicas
        cv_replicas=list(cvs), cv_replica_errs=list(cverr),
        chi_replicas=list(chis), chi_replica_errs=list(chierr),
        m_abs=float(np.mean([r["m_abs"] for r in runs])),
        binder=float(np.mean([r["binder"] for r in runs])),
        tau_E=float(np.mean([r["tau_E"] for r in runs])),
        tau_M=float(np.mean([r["tau_M"] for r in runs])),
        n_meas=int(np.sum([r["n_meas"] for r in runs])),
        seeds=[r["seed"] for r in runs],
    )
    return out


# --------------------------------------------------------------------------------------
# histogram reweighting (Ferrenberg-Swendsen in the energy variable)
# --------------------------------------------------------------------------------------
def reweight_cv_from_hist(hist: np.ndarray, E_grid: np.ndarray, L: int, T0: float,
                          T: float) -> tuple[float, float]:
    """C_v(T) from an energy histogram collected at T0 (via single-histogram reweighting).

    Returns (Cv, relative overlap weight) where the weight ~ exp(-(T-T0)^2) is a crude
    figure of merit for the reweighting range.
    """
    w = hist.astype(np.float64) * np.exp(-E_grid * (1.0 / T - 1.0 / T0))
    Z = w.sum()
    if Z <= 0:
        return float("nan"), 0.0
    p = w / Z
    e1 = (p * E_grid).sum()
    e2 = (p * E_grid**2).sum()
    N = L**3
    var = e2 - e1**2
    overlap = float(np.exp(-0.5 * ((T - T0) / (0.12 * T0)) ** 2))
    return float(var / (N * T * T)), overlap
