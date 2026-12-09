"""Finite-size Landau free energy f(m, T; L) reconstruction (the paper's method).

Paper method (Olascoaga-Rodriguez, Sastre & Romero-Rochin, Physica A 697 (2026) 131734)
----------------------------------------------------------------------------------------
A *standard* Metropolis chain is run, but instead of averaging an observable, every
single-spin-flip attempt is recorded in a histogram of magnetization states,

    Z_N(N, T, M) = number of configurations in the Markov sequence with magnetization M,

counting a configuration once per attempted flip, i.e. the current configuration is
counted again whenever the trial move is rejected.  Since all states with the same
(E, M) are equally probable, the ratio Z_N(N,T,M) / Z_N(N,T,M') converges to the exact
ratio Z(N,T,M)/Z(N,T,M') (paper Eq. 4), so the histogram is proportional to the partial
partition function at fixed magnetization,

    Z(N,T,M) = sum_E Omega(E,M) exp(-E/T) .

The free energy per spin follows up to an *unknown, M-independent* constant,

    f(m, T; L) = -(T/N) ln Z + const(m) = f0(T,L) + A2 m^2 + A4 m^4 + A6 m^6 + ...

The finite-size critical temperature is defined by A2(T_c^L, L) = 0 (paper Eq. 5 and the
text around Figs. 1-2 and Table II).

Key physical point reproduced here: the *constant* f0(T, L) contains the unknown factor
zeta(N, N, T) of the paper's Appendix, so derivatives with respect to T -- entropy and
therefore the specific heat -- cannot be obtained from this construction.  That is why the
project's extension computes C_v from energy fluctuations in the canonical ensemble.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from .ising_model import build_neighbors, total_energy, total_magnetization
from .metropolis import checkerboard_indices, seed_numba, _sweep_checkerboard
from .wolff import _one_cluster


# --------------------------------------------------------------------------------------
# counting kernel
# --------------------------------------------------------------------------------------
@njit(cache=True)
def counting_run(nb, even, odd, spins, beta, n_equil, n_blocks, sweeps_per_block,
                 mhists, ehists):
    """Sweeps with per-configuration counting into magnetization and energy histograms.

    ``mhists`` has shape (n_blocks, 2N+1); entry [b, M+N] counts every spin-flip attempt
    (accepted or rejected) whose *current* configuration has magnetization M -- this is
    exactly the paper's Z_N(N,T,M) (their Eq. 4 and Fig. 6).  ``ehists`` (n_blocks, 3N+1)
    counts the same configurations by energy, index (E+3N)/2, which enables single-
    histogram reweighting in temperature.
    """
    N = spins.shape[0]
    threeN = 3 * N
    E = total_energy(spins, nb)
    M = total_magnetization(spins)
    for _ in range(n_equil):
        _sweep_checkerboard(spins, nb, even, odd, beta)
        E = total_energy(spins, nb)
        M = total_magnetization(spins)

    for b in range(n_blocks):
        hm = mhists[b]
        he = ehists[b]
        for _ in range(sweeps_per_block):
            for colour in range(2):
                sites = even if colour == 0 else odd
                m = sites.shape[0]
                for t in range(m):
                    i = sites[t]
                    s = spins[i]
                    ssum = 0
                    for k in range(6):
                        ssum += spins[nb[i, k]]
                    dE = 2 * s * ssum
                    if dE <= 0 or np.random.random() < np.exp(-beta * dE):
                        spins[i] = -s
                        E += dE
                        M -= 2 * s
                    hm[M + N] += 1
                    he[int(round((E + threeN) / 2.0))] += 1
    return 0


def run_counting(T: float, L: int, n_equil: int, n_blocks: int, sweeps_per_block: int,
                 seed: int, spins0: np.ndarray | None = None) -> dict:
    """Run the paper's counting simulation; return per-block M and E histograms."""
    rng = np.random.default_rng(seed)
    nb = build_neighbors(L)
    even, odd = checkerboard_indices(L)
    N = L**3
    if spins0 is None:
        spins0 = (2 * rng.integers(0, 2, size=N, dtype=np.int8) - 1).astype(np.int8)
    spins = spins0.copy()
    seed_numba(seed * 2 + 3)
    mhists = np.zeros((n_blocks, 2 * N + 1), dtype=np.int64)
    ehists = np.zeros((n_blocks, 3 * N + 1), dtype=np.int64)
    counting_run(nb, even, odd, spins, 1.0 / T, n_equil, n_blocks, sweeps_per_block,
                 mhists, ehists)
    return dict(T=T, L=L, seed=seed, mhists=mhists, ehists=ehists, n_blocks=n_blocks,
                sweeps_per_block=sweeps_per_block, n_equil=n_equil,
                n_configs=n_blocks * sweeps_per_block * N, spins=spins)


def run_counting_wolff(T: float, L: int, n_configs: int, n_blocks: int, seed: int,
                       n_equil: int = 300, spins0: np.ndarray | None = None) -> dict:
    """Cluster-update variant of the counting estimator (one count per cluster flip).

    Each Wolff cluster flip produces a new configuration; counting those configurations
    in the magnetization histogram reproduces the same estimator at a much smaller
    autocorrelation time.  Cross-validated against exact enumeration for L = 3 in
    validation_report.md.
    """
    rng = np.random.default_rng(seed)
    nb = build_neighbors(L)
    even, odd = checkerboard_indices(L)
    N = L**3
    if spins0 is None:
        spins0 = (2 * rng.integers(0, 2, size=N, dtype=np.int8) - 1).astype(np.int8)
    spins = spins0.copy()
    seed_numba(seed * 2 + 5)
    beta = 1.0 / T
    for _ in range(n_equil):
        _sweep_checkerboard(spins, nb, even, odd, beta)
    per_block = max(1, n_configs // n_blocks)
    mhists = np.zeros((n_blocks, 2 * N + 1), dtype=np.int64)
    ehists = np.zeros((n_blocks, 3 * N + 1), dtype=np.int64)
    wolff_counting(nb, spins, beta, n_blocks, per_block, mhists, ehists)
    return dict(T=T, L=L, seed=seed, mhists=mhists, ehists=ehists, n_blocks=n_blocks,
                n_configs=n_blocks * per_block, spins=spins)


# --------------------------------------------------------------------------------------
# free energy and Landau fits
# --------------------------------------------------------------------------------------
def free_energy_from_hist(mhist: np.ndarray, L: int, T: float, sym: float = 0.5):
    """f(m, T; L) from the magnetization histogram:  f = -(T/N) ln Z_N(M).

    Returns m, f restricted to visited magnetizations.  The additive constant is
    arbitrary (it is the unknown f0(T,L) of the paper): only the m-dependence is physical.

    ``sym`` : fraction of symmeterisation, Z(M) -> (1-s)*Z(M) + s*Z(-M);  the exact
    distribution is symmetric, so a small value (default 0.5) trades a negligible bias
    for a useful variance reduction at the edges of the visited range.
    """
    N = L**3
    ZM = mhist.astype(np.float64)
    if sym > 0:
        ZM = (1.0 - sym) * ZM + sym * ZM[::-1]
    valid = ZM > 0
    M = np.arange(-N, N + 1, dtype=np.float64)[valid]
    f = -(T / N) * np.log(ZM[valid])
    return M / N, f


def reweight_energy_hist(ehist: np.ndarray, L: int, T0: float, T: float):
    """Reweighted energy distribution Z(E; T) from a histogram collected at T0.

    Returns (E, p(E)) with p unnormalised; used only for diagnostics/cross-checks of the
    specific heat (single-histogram reweighting, Ferrenberg & Swendsen 1989).
    """
    N = L**3
    E = np.arange(ehist.shape[0]) * 2.0 - 3 * N
    w = ehist.astype(np.float64) * np.exp(-E * (1.0 / T - 1.0 / T0))
    return E, w


def free_energy_statistical_error(mhist: np.ndarray, L: int, T: float, sym: float = 0.5):
    """Delta-method error of f(m,T;L) from counting statistics.

    Z_N(M) is the number of counts in a histogram built from a correlated chain, so the
    *statistical* relative error of Z_N(M) is taken as 1/sqrt(n_eff(M)) with
    n_eff = Z_N(M) / (2 tau_int) estimated conservatively (tau ~ 1 in cluster units).
    Returns (m, f, sigma_f) where sigma_f = T/(N) * sigma_Z/Z.
    """
    N = L**3
    ZM = mhist.astype(np.float64)
    if sym > 0:
        ZM = (1.0 - sym) * ZM + sym * ZM[::-1]
    valid = ZM > 0
    M = np.arange(-N, N + 1, dtype=np.float64)[valid]
    Zv = ZM[valid]
    f = -(T / N) * np.log(Zv)
    # effective number of independent counts: conservative factor 2 (tau_int ~ 1)
    n_eff = Zv / 2.0
    sigma_f = (T / N) / np.sqrt(np.maximum(n_eff, 1.0))
    return M / N, f, sigma_f


def adaptive_u_max(mhist: np.ndarray, L: int, T: float = 0.0, frac: float = 0.95,
                   u_floor: float = 0.02, sym: float = 0.5) -> float:
    """Data-driven Landau fit window in u = m^2.

    The paper fits f(m) to high order over the range where the histogram has support; the
    exponentially small tails are the least converged part.  We therefore fit over the
    interval that contains a fraction ``frac`` (default 95 %) of the *sampled*
    magnetizations -- i.e. the weighted percentile of |m| -- with a floor ``u_floor``.
    """
    N = L**3
    h = mhist.astype(np.float64)
    if sym > 0:
        h = (1.0 - sym) * h + sym * h[::-1]
    tot = h.sum()
    if tot <= 0:
        return u_floor
    M = np.arange(-N, N + 1, dtype=np.float64)
    absm = np.abs(M) / N
    order = np.argsort(absm)                 # increasing |m|
    cum = np.cumsum(h[order]) / tot
    idx = int(np.searchsorted(cum, frac))
    idx = min(idx, len(order) - 1)
    m_cut = absm[order][idx]
    return float(max(u_floor, m_cut**2))


def fit_landau_coefficients(m: np.ndarray, f: np.ndarray, order: int = 3,
                            u_max: float = 0.36, sigma: np.ndarray | None = None):
    """Weighted fit f = c0 + sum_{k=1..order} c_k u^k with u = m^2, on 0 < u <= u_max.

    Returns the coefficient vector ``c`` (c[1] = A2, c[2] = A4, c[3] = A6), its
    covariance and the reduced chi^2.  Weighting by the statistical error of f matters:
    the counts in Z_N(M) fall off exponentially with m^2, and an unweighted fit is
    dominated by the poorly determined tails.
    """
    u = m**2
    sel = (u <= u_max) & (u > 0)
    uu, ff = u[sel], f[sel]
    A = np.vander(uu, order + 1, increasing=True)
    if sigma is not None:
        sig = np.maximum(sigma[sel], 1e-12)
        Aw = A / sig[:, None]
        fw = ff / sig
    else:
        Aw, fw = A, ff
    coef, *_ = np.linalg.lstsq(Aw, fw, rcond=None)
    resid = Aw @ coef - fw
    dof = max(1, len(ff) - (order + 1))
    chi2 = float(np.sum(resid**2) / dof)
    try:
        cov = np.linalg.inv(Aw.T @ Aw)
        if sigma is None:
            cov = cov * chi2
    except np.linalg.LinAlgError:
        cov = np.full((order + 1, order + 1), np.nan)
    return dict(c=coef, cov=cov, chi2=chi2, dof=dof,
                rms=float(np.sqrt(np.mean(resid**2))), n_points=int(sel.sum()),
                u_max=u_max, order=order)


def landau_coefficients_with_errors(mhists: np.ndarray, L: int, T: float,
                                    order: int = 3, u_max: float = 0.36,
                                    n_boot: int = 200, seed: int = 0,
                                    sym: float = 0.5):
    """A2(T,L), A4(T,L), ... with uncertainties (delta-method + block bootstrap).

    The two error estimates are independent: the delta method uses counting statistics,
    the bootstrap resamples whole chain segments and therefore also captures residual
    correlation.  The larger of the two is reported in ``c_err``.
    """
    rng = np.random.default_rng(seed)
    n_blocks = mhists.shape[0]
    total = mhists.sum(axis=0)
    m, f, sf = free_energy_statistical_error(total, L, T, sym=sym)
    fit = fit_landau_coefficients(m, f, order=order, u_max=u_max, sigma=sf)
    c_sigma = np.sqrt(np.maximum(np.diag(fit["cov"]), 0))

    boots = np.empty((n_boot, order + 1))
    for b in range(n_boot):
        idx = rng.integers(0, n_blocks, size=n_blocks)
        mb, fb, sb = free_energy_statistical_error(mhists[idx].sum(axis=0), L, T, sym=sym)
        boots[b] = fit_landau_coefficients(mb, fb, order=order, u_max=u_max, sigma=sb)["c"]
    c_boot = boots.std(axis=0, ddof=1)
    err = np.maximum(c_sigma, c_boot)
    return dict(c=fit["c"], c_err=err, c_sigma=c_sigma, c_boot=c_boot, boot=boots,
                chi2=fit["chi2"], dof=fit["dof"], rms=fit["rms"], order=order,
                u_max=u_max, n_points=fit["n_points"])


def fit_landau_temperature_series(Ts: np.ndarray, A2: np.ndarray, A2e: np.ndarray,
                                  A4: np.ndarray, A4e: np.ndarray,
                                  window: float = 0.12, min_points: int = 4,
                                  n_iter: int = 6):
    """Fit A2 = a0 (T - TcL) and A4 = b + b'(T - TcL), as in the paper (Figs. 2, 4).

    The fit window is refined iteratively: the weighted linear fit is repeated on the
    points within +-window of the current estimate of TcL, which adapts the window to
    the (L-dependent) size of the critical region instead of imposing a fixed one.
    Returns TcL, a0, b, b' with uncertainties and the number of points used.
    """
    Ts = np.asarray(Ts, dtype=float)
    A2 = np.asarray(A2, dtype=float)
    A2e = np.maximum(np.asarray(A2e, dtype=float), 1e-12)
    A4 = np.asarray(A4, dtype=float)
    A4e = np.maximum(np.asarray(A4, dtype=float), 1e-12)
    # initial estimate: unweighted all-points fit
    sel = np.ones_like(Ts, dtype=bool)
    tc = np.sum(Ts * A2) / np.sum(A2) if np.sum(A2) != 0 else Ts.mean()
    cov = None
    for _ in range(n_iter):
        s = np.abs(Ts - tc) <= window
        if s.sum() < min_points:
            order = np.argsort(np.abs(Ts - tc))[:min_points]
            s = np.zeros_like(Ts, dtype=bool)
            s[order] = True
        p, cov = np.polyfit(Ts[s], A2[s], 1, w=1.0 / A2e[s], cov=True)
        a0, b0 = p
        if a0 == 0:
            break
        tc_new = -b0 / a0
        if abs(tc_new - tc) < 1e-6:
            tc = tc_new
            break
        tc = tc_new
        sel = s
    sig = np.sqrt(np.diag(cov))
    a0, b0 = p
    a0_err = sig[0]
    b0_err = sig[1]
    tc_err = abs(tc) * np.sqrt((b0_err / b0) ** 2 + (a0_err / a0) ** 2)
    # A4: intercept at TcL and local slope.  The window adapts to the available points
    # (small lattices have fewer temperatures inside the critical region).
    for width in (max(window, 1.5 * window), 3 * window, 0.25, 1.0):
        s4 = np.abs(Ts - tc) <= width
        if s4.sum() >= 3:
            break
    else:
        s4 = np.zeros_like(Ts, dtype=bool)
        s4[np.argsort(np.abs(Ts - tc))[:3]] = True
    try:
        p4, cov4 = np.polyfit(Ts[s4] - tc, A4[s4], 1, w=1.0 / A4e[s4], cov=True)
        bp, b = p4
        b_err = float(np.sqrt(abs(cov4[1, 1])))
        bp_err = float(np.sqrt(abs(cov4[0, 0])))
    except np.linalg.LinAlgError:
        bp, b, bp_err, b_err = np.nan, float(np.mean(A4[s4])), np.nan, float(np.std(A4[s4]))
    return dict(TcL=float(tc), TcL_err=float(tc_err), a0=float(a0), a0_err=float(a0_err),
                b=float(b), b_err=b_err, bp=float(bp), bp_err=bp_err,
                window=float(window), n_points=int(s.sum()), n_points_A4=int(s4.sum()))


def coexistence_minima(m: np.ndarray, f: np.ndarray, s_max: float = 0.05):
    """Locate the two minima of f(m) (spontaneous magnetization) by a local parabola fit.

    Returns +m_coex.  For T >= TcL the single minimum is at m = 0 and the returned
    value is 0.
    """
    order = np.argsort(m)
    m, f = m[order], f[order]
    # global minima of f on the two halves
    left = m < 0
    right = m > 0
    out = []
    for side in (left, right):
        if side.sum() < 5:
            out.append(0.0)
            continue
        ms, fs = m[side], f[side]
        i = int(np.argmin(fs))
        lo, hi = max(0, i - 3), min(fs.size, i + 4)
        if hi - lo < 4:
            out.append(float(ms[i]))
            continue
        p = np.polyfit(ms[lo:hi], fs[lo:hi], 2)
        if p[0] <= 0:
            out.append(float(ms[i]))
        else:
            out.append(float(-p[1] / (2 * p[0])))
    mc = 0.5 * (abs(out[0]) + abs(out[1]))
    if abs(out[0]) < 0.02 and abs(out[1]) < 0.02:
        mc = 0.0
    return mc


def analyze_temperature(T: float, L: int, mhists: np.ndarray, order: int = 2,
                        u_max: float | None = None, n_boot: int = 120, seed: int = 0,
                        sym: float = 0.5) -> dict:
    """One (L, T) analysis: Landau coefficients with errors, m_coex and A6.

    ``u_max=None`` selects the fit window automatically from the histogram support
    (``adaptive_u_max``), which is essential because the accessible |m| range shrinks
    with L: a fixed u_max would either overshoot into the noisy tails at large L or
    discard half of the data at small L.
    """
    if u_max is None:
        u_max = adaptive_u_max(mhists.sum(axis=0), L, T, sym=sym)
    res = landau_coefficients_with_errors(mhists, L, T, order=order, u_max=u_max,
                                          n_boot=n_boot, seed=seed, sym=sym)
    total = mhists.sum(axis=0)
    m, f = free_energy_from_hist(total, L, T, sym=sym)
    mc = coexistence_minima(m, f)
    # bootstrap uncertainty of m_coex from the same blocks
    rng = np.random.default_rng(seed + 1)
    nb = mhists.shape[0]
    mcs = []
    for _ in range(min(n_boot, 60)):
        idx = rng.integers(0, nb, size=nb)
        mm, ff = free_energy_from_hist(mhists[idx].sum(axis=0), L, T, sym=sym)
        mcs.append(coexistence_minima(mm, ff))
    c = res["c"]
    return dict(T=T, L=L, A2=float(c[1]), A2_err=float(res["c_err"][1]),
                A4=float(c[2]), A4_err=float(res["c_err"][2]),
                A6=float(c[3]) if order >= 3 else float("nan"),
                A6_err=float(res["c_err"][3]) if order >= 3 else float("nan"),
                A0=float(c[0]), chi2=float(res["chi2"]), dof=int(res["dof"]),
                rms=float(res["rms"]), u_max=u_max, order=order,
                m_coex=float(mc), m_coex_err=float(np.std(mcs, ddof=1)))


@njit(cache=True)
def wolff_counting(nb, spins, beta, n_blocks, per_block, mhists, ehists):
    """Wolff cluster sampling with per-configuration counting (one count per flip)."""
    N = spins.shape[0]
    prob = 1.0 - np.exp(-2.0 * beta)
    mask = np.zeros(N, dtype=np.uint8)
    stack = np.empty(N, dtype=np.int64)
    cluster = np.empty(N, dtype=np.int64)
    threeN = 3 * N
    E = total_energy(spins, nb)
    M = total_magnetization(spins)
    for b in range(n_blocks):
        hm = mhists[b]
        he = ehists[b]
        for _ in range(per_block):
            _sz, dE = _one_cluster(nb, spins, mask, prob, stack, cluster)
            E += dE
            M = total_magnetization(spins)
            hm[M + N] += 1
            he[int(round((E + threeN) / 2.0))] += 1
    return 0
