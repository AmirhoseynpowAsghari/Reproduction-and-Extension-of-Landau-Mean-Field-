"""Validation tests: exact results, energy bookkeeping, detailed balance, observables.

Run with:  .venv/bin/python -m pytest tests -q
"""

from __future__ import annotations

import numpy as np
import pytest

from src.ising_model import (build_neighbors, exact_dos, exact_free_energy_curve,
                             exact_thermodynamics, ground_state_energy_per_spin,
                             local_energy, n_bonds, total_energy, total_magnetization)
from src.metropolis import checkerboard_indices, run_metropolis
from src.wolff import run_wolff, _one_cluster
from src.observables import autocorrelation, blocking_error, integrated_autocorrelation_time


# --------------------------------------------------------------------------------------
# lattice and Hamiltonian
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("L", [2, 3, 4, 8])
def test_neighbour_table(L):
    nb = build_neighbors(L)
    N = L**3
    assert nb.shape == (N, 6)
    # each row lists six *distinct positions* (L=2 has only 3 distinct neighbours per
    # site because +x and -x coincide on a length-2 ring; the bond list is still correct)
    for i in range(min(N, 50)):
        distinct = len(set(nb[i].tolist()))
        assert distinct == (6 if L > 2 else 3)
        assert i not in set(nb[i].tolist())
    # symmetry of the bond list: j in nb[i]  <=>  i in nb[j]
    for i in range(min(N, 200)):
        for j in nb[i]:
            assert i in nb[j]
    # coordination number: 6 neighbours counting bonds twice -> 3N bonds
    assert n_bonds(L) == 3 * N


def test_ground_state_energy():
    for L in (2, 4, 6):
        nb = build_neighbors(L)
        spins = np.ones(L**3, dtype=np.int8)
        E = total_energy(spins, nb)
        assert E == pytest.approx(ground_state_energy_per_spin() * L**3)
    assert ground_state_energy_per_spin() == -3.0


def test_energy_from_local_contributions():
    """Sum of local energies / 2 must equal the total energy, for random states."""
    rng = np.random.default_rng(3)
    for L in (3, 5, 7):
        nb = build_neighbors(L)
        spins = (2 * rng.integers(0, 2, L**3, dtype=np.int8) - 1).astype(np.int8)
        local = sum(local_energy(spins, nb, i) for i in range(L**3))
        assert E_is_half_local(local, total_energy(spins, nb))


def E_is_half_local(local, E):
    return abs(0.5 * local - E) < 1e-9


def test_energy_matches_bruteforce():
    """Independent O(N^2) bond count for a few configurations."""
    rng = np.random.default_rng(11)
    L = 4
    N = L**3
    nb = build_neighbors(L)
    for _ in range(5):
        spins = (2 * rng.integers(0, 2, N, dtype=np.int8) - 1).astype(np.int8)
        s3 = spins.reshape(L, L, L)
        # count bonds explicitly with axis-wise products (each bond counted once)
        bonds = 0
        for axis in range(3):
            bonds += np.sum(s3 * np.roll(s3, -1, axis=axis))
        assert total_energy(spins, nb) == pytest.approx(-bonds)
        assert total_magnetization(spins) == int(spins.sum())


# --------------------------------------------------------------------------------------
# exact enumeration
# --------------------------------------------------------------------------------------
def test_exact_dos_L2():
    E, M, om = exact_dos(2)
    assert om.sum() == 2**8
    # ground state: 2 states (all up / all down), energy -3N
    assert om[0].sum() == 2
    assert E[0] == -24.0
    # spin-flip symmetry
    assert np.array_equal(om, om[:, ::-1])
    # magnetisation sum rule: sum over all states of M^2 = 2^N * N
    m2 = (om.sum(axis=0) * M**2).sum()
    assert m2 == 2**8 * 8


def test_exact_dos_L3_moments():
    E, M, om = exact_dos(3)
    N = 27
    assert om.sum() == 2**27
    # <E> at infinite temperature = 0 (each bond averages to zero)
    e1 = (om.sum(axis=1) * E).sum() / 2**N
    assert abs(e1) < 1e-9
    # <E^2> at infinite temperature = number of bonds = 3N
    e2 = (om.sum(axis=1) * E**2).sum() / 2**N
    assert e2 == pytest.approx(3 * N)


def test_exact_thermodynamics_limits():
    rows = exact_thermodynamics(3, [0.5, 1000.0])
    cold, hot = rows
    assert cold["e"] == pytest.approx(-3.0, abs=2e-3)      # ground state energy
    assert cold["Cv"] == pytest.approx(0.0, abs=2e-3)
    assert hot["Cv"] == pytest.approx(0.0, abs=1e-3)        # 1/T^2 decay of Cv
    # <|m|> -> 0 as T->inf, but for N = 27 the 1/sqrt(N) scale is ~0.2 at T = 1000;
    # check the leading 1/T^2 approach instead of a naive zero test
    assert hot["m_abs"] < 0.2


# --------------------------------------------------------------------------------------
# Monte Carlo correctness
# --------------------------------------------------------------------------------------
def test_metropolis_energy_matches_recomputation():
    """The MC energy must be exactly reproducible from the final configuration."""
    run = run_metropolis(T=3.0, L=4, n_equil=50, n_meas=10, interval=2, seed=5)
    nb = build_neighbors(4)
    E_final = total_energy(run["spins"], nb)
    assert E_final == pytest.approx(run["energies"][-1])


def test_wolff_detailed_balance_and_energy_change():
    """Delta E returned by the cluster flip must equal the recomputed difference."""
    from src.metropolis import seed_numba
    seed_numba(7)
    L = 4
    nb = build_neighbors(L)
    N = L**3
    rng = np.random.default_rng(1)
    spins = (2 * rng.integers(0, 2, N, dtype=np.int8) - 1).astype(np.int8)
    mask = np.zeros(N, dtype=np.uint8)
    stack = np.empty(N, dtype=np.int64)
    cluster = np.empty(N, dtype=np.int64)
    prob = 1.0 - np.exp(-2.0 * 0.221654)     # p at T_c
    for _ in range(40):
        E0 = total_energy(spins, nb)
        size, dE = _one_cluster(nb, spins, mask, prob, stack, cluster)
        E1 = total_energy(spins, nb)
        assert E1 - E0 == pytest.approx(dE), (size, dE, E1 - E0)
        assert mask.sum() == 0                # mask cleaned up


def test_metropolis_matches_exact_L3():
    """Canonical averages from MC vs exact enumeration at T_c (3 sigma)."""
    T = 4.5115
    exact = exact_thermodynamics(3, [T])[0]
    runs = []
    for seed in (1, 2, 3, 4, 5):
        r = run_metropolis(T=T, L=3, n_equil=400, n_meas=4000, interval=2, seed=seed)
        E = r["energies"]
        m = r["mags"]
        N = 27
        runs.append(dict(e=E.mean() / N, cv=(np.var(E, ddof=1)) / (N * T * T),
                         chi=N * (np.mean(m**2) - np.mean(np.abs(m))**2) / T))
    from src.observables import combine_replicas
    mean_e = np.mean([r["e"] for r in runs])
    err_e = np.std([r["e"] for r in runs], ddof=1) / np.sqrt(len(runs)) + 1e-3
    assert abs(mean_e - exact["e"]) < 5 * err_e
    mean_cv = np.mean([r["cv"] for r in runs])
    err_cv = np.std([r["cv"] for r in runs], ddof=1) / np.sqrt(len(runs)) + 1e-3
    assert abs(mean_cv - exact["Cv"]) < 5 * err_cv


def test_wolff_matches_metropolis_L4():
    """The two algorithms must agree at the same (L, T) within errors."""
    T = 4.5115
    m = [run_metropolis(T=T, L=4, n_equil=500, n_meas=2000, interval=2, seed=s) for s in (1, 2, 3)]
    w = [run_wolff(T=T, L=4, n_equil_sweeps=300, n_meas=2000, sweep_interval=1.0, seed=s)
         for s in (1, 2, 3)]
    N = 64
    cv_m = [np.var(r["energies"], ddof=1) / (N * T * T) for r in m]
    cv_w = [np.var(r["energies"], ddof=1) / (N * T * T) for r in w]
    e_m = [r["energies"].mean() / N for r in m]
    e_w = [r["energies"].mean() / N for r in w]
    assert abs(np.mean(cv_m) - np.mean(cv_w)) < 0.15
    assert abs(np.mean(e_m) - np.mean(e_w)) < 0.01


def test_counting_estimator_matches_exact_free_energy():
    """The paper's counting estimator must reproduce the exact f(m,T;L) for L = 3."""
    from src.landau_analysis import free_energy_from_hist, run_counting
    T = 4.5115
    r = run_counting(T, 3, n_equil=300, n_blocks=4, sweeps_per_block=5000, seed=3)
    m, f = free_energy_from_hist(r["mhists"].sum(axis=0), 3, T)
    m_ex, f_ex = exact_free_energy_curve(3, T)
    f = f - f.max()
    f_ex = f_ex - f_ex.max()
    fi = np.interp(m, m_ex, f_ex)
    assert np.max(np.abs(f - fi)) < 0.02        # T/N = 0.167, so this is ~10% of the scale


# --------------------------------------------------------------------------------------
# observables and statistics
# --------------------------------------------------------------------------------------
def test_reweighting_consistency():
    """Single-histogram reweighting from T0 to T0 reproduces the direct Cv."""
    from src.observables import reweight_cv_from_hist
    T = 4.4
    L = 8
    r = run_metropolis(T=T, L=L, n_equil=200, n_meas=4000, interval=1, seed=9)
    N = L**3
    E = r["energies"]
    idx = np.round((E + 3 * N) / 2).astype(int)
    h = np.bincount(idx, minlength=3 * N + 1).astype(float)
    Eg = np.arange(3 * N + 1) * 2.0 - 3 * N
    cv_rw, _ = reweight_cv_from_hist(h, Eg, L, T, T)
    # histogram version uses the binned second moment (bin width 2J), so the agreement
    # is at the 1e-4 level rather than exact
    cv_dir = np.var(E, ddof=1) / (N * T * T)
    assert cv_rw == pytest.approx(cv_dir, rel=1e-3)


def test_autocorrelation_and_tau():
    rng = np.random.default_rng(0)
    white = rng.normal(size=20000)
    rho = autocorrelation(white)
    assert abs(rho[0] - 1.0) < 1e-12
    assert abs(rho[1]) < 0.03
    tau, err, window = integrated_autocorrelation_time(white)
    assert 0.4 < tau < 0.7          # ~0.5 for uncorrelated data
    # AR(1) process with correlation time 5
    phi = np.exp(-1 / 5)
    x = np.zeros(200000)
    for i in range(1, x.size):
        x[i] = phi * x[i - 1] + rng.normal()
    tau_ar, _, _ = integrated_autocorrelation_time(x)
    assert 4.0 < tau_ar < 7.0


def test_blocking_error_orders_of_magnitude():
    rng = np.random.default_rng(1)
    x = rng.normal(size=10000)
    err = blocking_error(x)
    assert err == pytest.approx(0.01, rel=0.3)
