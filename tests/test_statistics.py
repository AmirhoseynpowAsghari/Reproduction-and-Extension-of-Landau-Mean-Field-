"""Statistical-hygiene tests: seed independence and error-estimator consistency."""

from __future__ import annotations

import numpy as np

from src.metropolis import run_metropolis


def test_seed_scrambling_gives_independent_chains():
    """Nearby integer seeds must not produce correlated Markov chains."""
    runs = {}
    for s in (9, 10, 11, 12):
        r = run_metropolis(T=4.9, L=6, n_equil=200, n_meas=800, interval=1, seed=s)
        runs[s] = r["energies"]
    corrs = []
    keys = sorted(runs)
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            corrs.append(np.corrcoef(runs[a], runs[b])[0, 1])
    corrs = np.array(corrs)
    # independent chains: |corr| < 0.1 under the null for n = 800
    assert np.max(np.abs(corrs)) < 0.12, corrs


def test_metropolis_reproducible_with_same_seed():
    a = run_metropolis(T=4.5, L=6, n_equil=100, n_meas=200, interval=1, seed=42)
    b = run_metropolis(T=4.5, L=6, n_equil=100, n_meas=200, interval=1, seed=42)
    assert np.array_equal(a["energies"], b["energies"])


def test_bootstrap_error_of_a_variance_is_not_the_variance_of_block_means():
    """Regression test for the block-bootstrap bug (see src/recalibrate_errors.py).

    For a variance-like functional the bootstrap error must be comparable to the naive
    error on independent data, not a factor sqrt(n_blocks) smaller.
    """
    from src.observables import _bootstrap_scalar

    rng = np.random.default_rng(0)
    x = rng.normal(size=4000)
    var = lambda a: float(np.var(a, ddof=1))
    # for n iid normal samples the standard error of the sample variance is sqrt(2/n)
    theory = float(np.sqrt(2.0 / x.size))
    val, err = _bootstrap_scalar(x, var, seed=1, n_boot=400, n_blocks=40)
    assert abs(val - 1.0) < 0.05
    assert 0.6 * theory < err < 1.8 * theory, (err, theory)


def test_jackknife_and_bootstrap_agree_on_cv_error():
    from src.observables import _bootstrap_scalar
    from src.metropolis import run_metropolis

    r = run_metropolis(T=4.6, L=6, n_equil=300, n_meas=2000, interval=1, seed=5)
    E = r["energies"].astype(float)
    N, T = 6**3, 4.6
    cv = lambda a: float(np.var(a, ddof=1) / (N * T * T))
    _, err_boot = _bootstrap_scalar(E, cv, seed=2, n_boot=300, n_blocks=20)
    nb = 20
    edges = np.linspace(0, E.size, nb + 1).astype(int)
    vals = np.array([cv(np.concatenate([E[:a], E[b:]]))
                     for a, b in zip(edges[:-1], edges[1:])])
    err_jk = float(np.sqrt((nb - 1) / nb * np.sum((vals - vals.mean()) ** 2)))
    assert 0.5 < err_boot / err_jk < 2.0, (err_boot, err_jk)
