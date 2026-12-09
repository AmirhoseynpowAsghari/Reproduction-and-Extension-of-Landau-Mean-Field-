"""Wolff single-cluster Monte Carlo for the 3D Ising model (numba accelerated).

The Wolff algorithm [U. Wolff, PRL 62, 361 (1989)] grows a cluster from a random seed
spin: every *satisfied* (parallel) bond is activated with probability
p = 1 - exp(-2 beta J), and the whole cluster is flipped.  The energy change is exact,

    Delta E = 2 * sum_{bonds crossing the cluster boundary} s_i s_j ,

and is accumulated incrementally by the kernel; it is resynchronised against an O(N)
recomputation at every measurement.

A Metropolis "sweep" corresponds to N / <|C|> cluster flips.  Because <|C|> is strongly
state dependent, the driver (i) equilibrates with cheap Metropolis sweeps, (ii) measures
<|C|> in an *equilibrium* pilot, and only then converts requested sweeps into clusters.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from .ising_model import build_neighbors, total_energy, total_magnetization
from .metropolis import seed_numba, _sweep_checkerboard, checkerboard_indices


@njit(cache=True)
def _one_cluster(nb, spins, mask, prob, stack, cluster):
    """Grow and flip one Wolff cluster. Returns (size, Delta E in J units)."""
    N = spins.shape[0]
    root = np.random.randint(0, N)
    mask[root] = 1
    stack[0] = root
    top = 1
    ncl = 1
    cluster[0] = root
    while top > 0:
        top -= 1
        i = stack[top]
        si = spins[i]
        for k in range(6):
            j = nb[i, k]
            if mask[j] == 0 and spins[j] == si:
                if np.random.random() < prob:
                    mask[j] = 1
                    stack[top] = j
                    top += 1
                    cluster[ncl] = j
                    ncl += 1
    dE = 0
    for t in range(ncl):
        i = cluster[t]
        si = spins[i]
        for k in range(6):
            j = nb[i, k]
            if mask[j] == 0:
                dE += 2 * si * spins[j]
    for t in range(ncl):
        i = cluster[t]
        spins[i] = -spins[i]
        mask[i] = 0
    return ncl, dE


@njit(cache=True)
def wolff_sample(nb, spins, beta, n_warm_clusters, n_meas, interval,
                 energies, absmags, mags, csize_out):
    """Warm up with clusters, then sample every ``interval`` clusters."""
    N = spins.shape[0]
    prob = 1.0 - np.exp(-2.0 * beta)
    mask = np.zeros(N, dtype=np.uint8)
    stack = np.empty(N, dtype=np.int64)
    cluster = np.empty(N, dtype=np.int64)

    E = total_energy(spins, nb)
    for _ in range(n_warm_clusters):
        _sz, dE = _one_cluster(nb, spins, mask, prob, stack, cluster)
        E += dE

    csum = 0.0
    nc = 0
    for m in range(n_meas):
        for _ in range(interval):
            sz, dE = _one_cluster(nb, spins, mask, prob, stack, cluster)
            E += dE
            csum += sz
            nc += 1
        E = total_energy(spins, nb)  # exact resync
        M = total_magnetization(spins)
        energies[m] = E
        mags[m] = M / N
        absmags[m] = abs(M) / N
        csize_out[m] = E
    return csum / float(max(1, nc))


def run_wolff(T: float, L: int, n_equil_sweeps: float, n_meas: int,
              sweep_interval: float, seed: int, spins0: np.ndarray | None = None,
              pilot_clusters: int = 400) -> dict:
    """Simulate with Wolff; the run length is expressed in Metropolis-equivalent sweeps."""
    rng = np.random.default_rng(seed)
    nb = build_neighbors(L)
    even, odd = checkerboard_indices(L)
    N = L**3
    if spins0 is None:
        spins0 = (2 * rng.integers(0, 2, size=N, dtype=np.int8) - 1).astype(np.int8)
    spins = spins0.copy()
    seed_numba(seed * 2 + 2)
    beta = 1.0 / T

    # (i) cheap Metropolis thermalisation so that <|C|> is measured in equilibrium
    n_metro = max(20, int(round(n_equil_sweeps * 0.5)))
    for _ in range(n_metro):
        _sweep_checkerboard(spins, nb, even, odd, beta)

    # (ii) equilibrium pilot for the mean cluster size
    pe = np.zeros(pilot_clusters)
    pa = np.zeros(pilot_clusters)
    pm = np.zeros(pilot_clusters)
    pc = np.zeros(pilot_clusters)
    mean_cluster = wolff_sample(nb, spins, beta, 0, pilot_clusters, 1, pe, pa, pm, pc)
    mean_cluster = max(1.0, mean_cluster)
    clusters_per_sweep = N / mean_cluster

    n_warm = int(round(0.5 * n_equil_sweeps * clusters_per_sweep))
    interval = max(1, int(round(sweep_interval * clusters_per_sweep)))

    energies = np.zeros(n_meas)
    absmags = np.zeros(n_meas)
    mags = np.zeros(n_meas)
    csize = np.zeros(n_meas)
    mean_c = wolff_sample(nb, spins, beta, n_warm, n_meas, interval,
                          energies, absmags, mags, csize)
    return dict(
        algorithm="wolff", T=T, L=L, seed=seed, n_equil=n_warm + n_metro,
        n_meas=n_meas, interval=interval, acceptance=float("nan"),
        energies=energies, absmags=absmags, mags=mags, equil_trace=np.zeros(1),
        mean_cluster=float(mean_c), clusters_per_sweep=float(clusters_per_sweep),
        n_warm_clusters=int(n_warm), clusters_between_meas=int(interval), spins=spins,
    )
