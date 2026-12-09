"""Reproduction and extension of Olascoaga-Rodriguez, Sastre & Romero-Rochin (2026).

Package layout
--------------
ising_model.py        Hamiltonian, lattice, neighbours, exact enumeration
metropolis.py         single-spin Metropolis Monte Carlo (numba)
wolff.py              Wolff cluster Monte Carlo (numba)
observables.py        fluctuation observables, error bars, autocorrelation
landau_analysis.py    finite-size Landau free energy f(m, T; L) reconstruction
finite_size_scaling.py FSS fits, exponents, data collapse, quality metrics
gaussian_process.py    GPR / spline / polynomial peak estimation
report_builder.py      Markdown -> LaTeX and Markdown -> PDF report renderer
"""

__version__ = "1.0.0"
