"""Single-spin-flip Metropolis Monte Carlo for the 3D Ising model (numba accelerated).

Two entropy-free optimisations matter for throughput:

1. checkerboard (even/odd sub-lattice) decomposition: one sub-lattice is conditionally
   independent given the other, so a full sweep is two vectorisable loops without
   data races;
2. the energy is recomputed from scratch (exact integer arithmetic) **only at the
   measurement steps**, never inside the sweep loop.

Reduced units J = 1, k_B = 1, beta = 1/T, energies are integers.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from .ising_model import build_neighbors, total_energy, total_magnetization


@njit(cache=True)
def seed_numba(seed: int):
    """Seed numba's internal RNG with a scrambled 32-bit state.

    Numba's Mersenne-Twister seeding ignores the upper 31 bits of the seed, and nearby
    seeds give (*empirically*) correlated streams; a SplitMix64-style scramble is applied
    here so that different ``seed`` arguments really do produce statistically
    independent chains.  Verified in tests/test_statistics.py.
    """
    z = np.uint64(seed) + np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    np.random.seed(np.int64(z & np.uint64(0x7FFFFFFF)))


@njit(cache=True)
def _sweep_checkerboard(spins, nb, even, odd, beta):
    """One full Metropolis sweep (N spin-flip attempts); returns #accepted."""
    accepted = 0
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
            if dE <= 0:
                spins[i] = -s
                accepted += 1
            elif np.random.random() < np.exp(-beta * dE):
                spins[i] = -s
                accepted += 1
    return accepted


@njit(cache=True)
def metropolis_run(nb, even, odd, spins, beta, n_equil, n_meas, interval,
                   energies, absmags, mags, equil_trace, trace_every):
    """Equilibrate, then record ``n_meas`` measurements separated by ``interval`` sweeps."""
    N = spins.shape[0]
    n_trace = equil_trace.shape[0]
    for s in range(n_equil):
        _sweep_checkerboard(spins, nb, even, odd, beta)
        if n_trace > 0 and s % trace_every == 0 and s // trace_every < n_trace:
            equil_trace[s // trace_every] = total_energy(spins, nb) / N

    accepted = 0
    for m in range(n_meas):
        for _ in range(interval):
            accepted += _sweep_checkerboard(spins, nb, even, odd, beta)
        E = total_energy(spins, nb)
        M = total_magnetization(spins)
        energies[m] = E
        mags[m] = M / N
        absmags[m] = abs(M) / N
    return accepted / float(n_meas * interval * N)


def checkerboard_indices(L: int):
    """Even and odd sub-lattice index arrays for the L^3 lattice."""
    idx = np.arange(L**3).reshape(L, L, L)
    parity = np.indices((L, L, L)).sum(axis=0) % 2
    even = idx[parity == 0].astype(np.int64)
    odd = idx[parity == 1].astype(np.int64)
    return even, odd


def run_metropolis(T: float, L: int, n_equil: int, n_meas: int, interval: int,
                   seed: int, spins0: np.ndarray | None = None,
                   n_trace: int = 200) -> dict:
    """Run a Metropolis simulation and return raw time series (energies in units of J)."""
    rng = np.random.default_rng(seed)
    nb = build_neighbors(L)
    even, odd = checkerboard_indices(L)
    N = L**3
    if spins0 is None:
        spins0 = (2 * rng.integers(0, 2, size=N, dtype=np.int8) - 1).astype(np.int8)
    spins = spins0.copy()

    seed_numba(seed * 2 + 1)
    energies = np.zeros(n_meas, dtype=np.float64)
    absmags = np.zeros(n_meas, dtype=np.float64)
    mags = np.zeros(n_meas, dtype=np.float64)
    trace_every = max(1, n_equil // max(1, n_trace))
    equil_trace = np.zeros(min(n_trace, max(1, n_equil // trace_every)), dtype=np.float64)

    acc = metropolis_run(nb, even, odd, spins, 1.0 / T, n_equil, n_meas, interval,
                         energies, absmags, mags, equil_trace, trace_every)
    return dict(
        algorithm="metropolis", T=T, L=L, seed=seed, n_equil=n_equil, n_meas=n_meas,
        interval=interval, acceptance=float(acc), energies=energies,
        absmags=absmags, mags=mags, equil_trace=equil_trace, trace_every=trace_every,
        spins=spins,
    )
