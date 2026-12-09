"""Multi-histogram (WHAM) reweighting of the energy histograms.

Each simulated temperature T_k contributes an energy histogram n_k(E) of N_k samples.
The (unknown) dimensionless free energies f_k = -ln Z(T_k) are fixed by the
self-consistency equations of Ferrenberg & Swendsen (1989),

    Omega(E) = sum_k n_k(E) / sum_j N_j exp(f_j - beta_j E)          (density of states)
    exp(-f_k) = sum_E Omega(E) exp(-beta_k E)                        (normalisation),

which are solved by fixed-point iteration.  Once Omega(E) is known, *any* canonical
observable follows at *any* temperature inside the overlap region:

    <E^n>_T = sum_E Omega(E) E^n exp(-beta E) / sum_E Omega(E) exp(-beta E)
    C_v(T) = (<E^2>_T - <E>_T^2) / (N T^2).

This is used (i) to obtain Cv(T, L) on a fine temperature grid without extra simulation
cost and (ii) as one of the peak estimators compared with GPR/splines in the report.
"""

from __future__ import annotations

import numpy as np


def _logsumexp(a, axis=None):
    a = np.asarray(a, float)
    m = np.max(a, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    return (m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True))).squeeze(axis) \
        if axis is not None else (m + np.log(np.sum(np.exp(a - m))))


def wham_combined(hist_pairs, max_iter=20000, tol=1e-11, L=None, N=None):
    """Solve the WHAM equations; all quantities are kept in log space (no underflow).

    Returns
    -------
    dict with
        E          energy grid (J units)
        log_omega  natural log of the (unnormalised) density of states, -inf off support
        f          dimensionless free energies -ln Z(T_k), fixed up to an additive constant
        overlap    number of histograms with support at each E
        converged, iterations
    """
    betas = np.array([1.0 / T for T, _ in hist_pairs])
    hist = np.array([h.astype(np.float64) for _, h in hist_pairs])
    Nk = hist.sum(axis=1)
    keep = Nk > 0
    hist, betas, Nk = hist[keep], betas[keep], Nk[keep]
    nE = hist.shape[1]
    if N is None:
        N = L**3 if L is not None else (nE - 1) // 3
    assert nE == 3 * N + 1, f"histogram length {nE} inconsistent with N={N} (expected {3*N+1})"
    E = np.arange(nE) * 2.0 - 3.0 * N
    counts = hist.sum(axis=0)
    support = counts > 0
    logN = np.log(Nk)
    k0 = len(betas) // 2

    # initial guess for f: the reference histogram's Boltzmann slope
    pk = hist[k0] / Nk[k0]
    f = -(betas - betas[k0]) * float((pk * E).sum())
    f -= f[k0]

    converged = False
    log_omega = np.full(nE, -np.inf)
    for it in range(max_iter):
        # log denominator: log sum_j N_j exp(f_j - beta_j E)
        logterms = logN[:, None] + f[:, None] - np.outer(betas, E)
        log_denom = _logsumexp(logterms, axis=0)
        log_omega = np.where(support, np.log(np.maximum(counts, 1e-300)) - log_denom, -np.inf)
        # normalisation: f_k = -log sum_E omega(E) exp(-beta_k E)
        lnZ = _logsumexp(log_omega[None, :] - np.outer(betas, E), axis=1)
        f_new = -lnZ
        f_new -= f_new[k0]
        delta = np.max(np.abs(f_new - f))
        f = 0.5 * f + 0.5 * f_new
        if delta < tol:
            converged = True
            break
    # recompute log_omega with the final f
    logterms = logN[:, None] + f[:, None] - np.outer(betas, E)
    log_denom = _logsumexp(logterms, axis=0)
    log_omega = np.where(support, np.log(np.maximum(counts, 1e-300)) - log_denom, -np.inf)
    log_omega -= np.max(log_omega)
    return dict(E=E, log_omega=log_omega, omega=np.exp(log_omega), f=f,
                overlap=(hist > 0).sum(axis=0), converged=converged, iterations=it + 1,
                n_samples=Nk, betas=betas, N=N)


def cv_from_wham(wham: dict, L: int, T_query, n_boot=None, rng=None, hist_pairs=None,
                 n_boot_iters=2000):
    """Cv(T) and its bootstrap uncertainty from the WHAM density of states."""
    E = wham["E"]
    log_omega = wham["log_omega"]
    N = L**3
    Tg = np.atleast_1d(np.asarray(T_query, float))
    cv = np.full(Tg.size, np.nan)
    for k, T in enumerate(Tg):
        lt = log_omega - E / T
        m = np.max(lt)
        if not np.isfinite(m):
            continue
        p = np.exp(lt - m)
        Z = p.sum()
        if Z <= 0:
            continue
        p /= Z
        e1 = (p * E).sum()
        e2 = (p * E**2).sum()
        cv[k] = (e2 - e1**2) / (N * T * T)
    out = dict(T=Tg, cv=cv)
    if n_boot is not None and hist_pairs is not None:
        rng = rng or np.random.default_rng(0)
        boots = np.full((n_boot, Tg.size), np.nan)
        for b in range(n_boot):
            newpairs = []
            for T0, h in hist_pairs:
                n = int(h.sum())
                if n <= 0:
                    newpairs.append((T0, h)); continue
                p = h / n
                newpairs.append((T0, rng.multinomial(n, p).astype(np.float64)))
            w = wham_combined(newpairs, max_iter=n_boot_iters, tol=1e-7, L=L)
            if w["converged"]:
                boots[b] = cv_from_wham(w, L, Tg)["cv"]
        out["cv_err"] = np.nanstd(boots, axis=0, ddof=1)
        out["boot"] = boots
    return out


def build_hist_pairs(rows, L: int):
    """Turn a table of (T, energy time series) into (T, histogram) pairs on a common grid.

    ``rows`` is an iterable of dicts with keys ``T`` and ``energies`` (integer array).
    """
    N = L**3
    pairs = []
    for r in rows:
        E = np.asarray(r["energies"], float)
        idx = np.round((E + 3 * N) / 2).astype(int)
        h = np.bincount(idx, minlength=3 * N + 1).astype(np.float64)
        pairs.append((float(r["T"]), h))
    # merge equal temperatures
    merged = {}
    for T, h in pairs:
        merged[T] = merged.get(T, 0) + h
    return sorted(merged.items())
