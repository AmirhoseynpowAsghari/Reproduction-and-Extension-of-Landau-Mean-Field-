"""Ising Hamiltonian, cubic lattice, neighbour tables and exact small-system results.

Conventions (identical to the paper, reduced units)
---------------------------------------------------
    H = -J * sum_{<ij>} s_i s_j - h * sum_i s_i ,     s_i = +-1
    periodic boundary conditions on an L x L x L simple cubic lattice
    J = 1, k_B = 1, h = 0 by default

The total energy is an *integer* multiple of J for h = 0, which we exploit to keep the
Monte Carlo bookkeeping exact (no floating point drift).

Ground-state energy per spin:  e_0 = -3 J  (six bonds per site / two).
Thermodynamic critical point reference: T_c = 4.5115232(16) J/k_B, i.e.
K_c = J/(k_B T_c) = 0.22165463(2).
"""

from __future__ import annotations

import itertools
import math

import numpy as np
from numba import njit

J_DEFAULT = 1.0
KB_DEFAULT = 1.0

#: Reference thermodynamic-limit critical temperature (J = k_B = 1)
TC_REF = 4.5115232
#: Inverse critical temperature K_c = J/(k_B T_c)
KC_REF = 1.0 / TC_REF

#: Reference 3D Ising critical exponents (Campostrini et al. 2002; Hasenbusch 2010;
#: Ferrenberg, Xu & Landau 2018 -- see report/bibliography.bib)
ISING_EXPONENTS = dict(alpha=0.11008, beta=0.32627, gamma=1.2372, nu=0.63002, eta=0.0363)
#: Classical (Landau / mean-field) exponents
MEAN_FIELD_EXPONENTS = dict(alpha=0.0, beta=0.5, gamma=1.0, nu=0.5, eta=0.0)


# --------------------------------------------------------------------------------------
# lattice geometry
# --------------------------------------------------------------------------------------
def build_neighbors(L: int) -> np.ndarray:
    """Return an (N, 6) int32 table of nearest neighbours, periodic boundaries.

    Column ordering is (+x, -x, +y, -y, +z, -z).  Every bond appears twice in the table
    (once from each endpoint); ``total_energy`` divides by two accordingly.
    """
    idx = np.arange(L * L * L, dtype=np.int64).reshape(L, L, L)
    nb = np.empty((L * L * L, 6), dtype=np.int64)
    for axis in range(3):
        nb[:, 2 * axis] = np.roll(idx, -1, axis=axis).ravel()
        nb[:, 2 * axis + 1] = np.roll(idx, +1, axis=axis).ravel()
    return nb


def n_bonds(L: int) -> int:
    """Number of nearest-neighbour bonds on a periodic L^3 lattice."""
    return 3 * L**3


def ground_state_energy_per_spin() -> float:
    """Exact ground-state energy per spin of the simple cubic Ising ferromagnet."""
    return -3.0 * J_DEFAULT


@njit(cache=True)
def total_energy(spins: np.ndarray, nb: np.ndarray) -> float:
    """Total energy E = -sum_<ij> s_i s_j  (computed from scratch, O(N))."""
    N = spins.shape[0]
    acc = 0
    for i in range(N):
        si = spins[i]
        for k in range(6):
            acc += si * spins[nb[i, k]]
    return -0.5 * acc


@njit(cache=True)
def total_magnetization(spins: np.ndarray) -> int:
    N = spins.shape[0]
    acc = 0
    for i in range(N):
        acc += spins[i]
    return acc


@njit(cache=True)
def local_energy(spins: np.ndarray, nb: np.ndarray, i: int) -> int:
    """Energy contribution of site i:  -s_i * sum_{j n.n. i} s_j."""
    acc = 0
    si = spins[i]
    for k in range(6):
        acc += si * spins[nb[i, k]]
    return -acc


def random_spins(L: int, rng: np.random.Generator) -> np.ndarray:
    """Random initial configuration, s_i = +-1, int8."""
    return (2 * rng.integers(0, 2, size=L**3, dtype=np.int8) - 1).astype(np.int8)


def ordered_spins(L: int, value: int = 1) -> np.ndarray:
    return np.full(L**3, value, dtype=np.int8)


def enumerate_all_states(L: int):
    """Iterator over all 2^N spin configurations (only for L <= 3 in practice)."""
    N = L**3
    if N > 20:
        raise ValueError("full enumeration is limited to N <= 20 here")
    for bits in itertools.product((-1, 1), repeat=N):
        yield np.array(bits, dtype=np.int8)


# --------------------------------------------------------------------------------------
# exact enumeration of the (E, M) density of states
# --------------------------------------------------------------------------------------
@njit(cache=True)
def _gray_hist(nb, N, hist, M_offset):
    """Accumulate the (E, M) histogram over all 2^N states using Gray-code ordering.

    Each successive Gray-code step flips a single spin, so the energy and magnetization
    are updated in O(1); the full enumeration is O(2^N) instead of O(2^N * N).
    """
    spins = np.ones(N, dtype=np.int8)
    nbonds = 3 * N
    E = -float(nbonds)  # all spins up
    M = N
    nstates = np.int64(1) << np.int64(N)
    for step in range(nstates):
        hist[int(round((E + 3 * N) / 2.0)), M + M_offset] += 1
        if step == nstates - 1:
            break
        # bit that changes between Gray(step) and Gray(step+1)
        k = 0
        s = step
        while s & 1:
            k += 1
            s >>= 1
        si = spins[k]
        ssum = 0
        for j in range(6):
            ssum += spins[nb[k, j]]
        E += 2 * si * ssum
        M -= 2 * si
        spins[k] = -si
    return 0


def exact_dos(L: int):
    """Exact density of states Omega(E, M) (L <= 3: at most 2^27 = 1.34e8 states).

    Returns ``(E_values, M_values, omega)`` with omega[i, j] the number of states of
    energy ``E_values[i] = -3N + 2 i`` and magnetization ``M_values[j] = -N + j``.
    """
    N = L**3
    if N > 27:
        raise ValueError("exact enumeration implemented for N <= 27 (L <= 3)")
    nb = build_neighbors(L)
    n_E = (6 * N) // 2 + 1
    n_M = 2 * N + 1
    hist = np.zeros((n_E, n_M), dtype=np.int64)
    _gray_hist(nb, N, hist, N)
    E_values = np.arange(n_E) * 2.0 - 3 * N
    M_values = np.arange(n_M) - N
    return E_values, M_values, hist


def exact_thermodynamics(L: int, temperatures: np.ndarray) -> list[dict]:
    """Canonical thermodynamics of the finite lattice from exact enumeration."""
    E, M, om = exact_dos(L)
    N = L**3
    Ev = E[:, None]
    Mv = M[None, :]
    rows = []
    for T in np.atleast_1d(temperatures):
        w = om * np.exp(-Ev / T)
        Z = w.sum()
        p = w / Z
        e1 = (p * Ev).sum()
        e2 = (p * Ev**2).sum()
        m_abs = (p * np.abs(Mv)).sum()
        m2 = (p * Mv**2).sum()
        m4 = (p * Mv**4).sum()
        rows.append(dict(T=float(T), e=float(e1 / N),
                         Cv=float((e2 - e1**2) / (N * T * T)),
                         m_abs=float(m_abs / N), chi=float(N * (m2 - m_abs**2) / N**2 / T),
                         binder=float(1.0 - m4 / (3.0 * m2**2)),
                         Z=float(Z)))
    return rows


def exact_free_energy(L: int, T: float) -> float:
    """Exact total free energy -T ln Z of the finite lattice (L <= 3)."""
    E, M, om = exact_dos(L)
    w = om * np.exp(-E[:, None] / T)
    return float(-T * math.log(w.sum()))


def exact_free_energy_curve(L: int, T: float):
    """Exact f(m, T; L) = -(T/N) ln Z(N, M, T) for every allowed magnetization.

    This is the *benchmark* against which the Landau free-energy reconstruction of the
    paper (and of this project) is validated for L = 2, 3.
    """
    E, M, om = exact_dos(L)
    N = L**3
    w = om * np.exp(-E[:, None] / T)          # (n_E, n_M)
    ZM = w.sum(axis=0)                        # partial partition function at fixed M
    valid = ZM > 0
    m = M[valid] / N
    f = -(T / N) * np.log(ZM[valid])
    return m, f
