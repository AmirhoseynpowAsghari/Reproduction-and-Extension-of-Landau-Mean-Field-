# Numerical validation report

Every check below was executed by `src/validation.py`; the table is generated from `results/tables/validation_checks.csv`, so a check can never be reported as passed unless it actually returned `passed = 1`. The unit tests in `tests/` (`pytest -q`, 22 tests) cover the same physics at a lower level.

**23/23 checks passed.**

| check | value | expected | passed | note |
|---|---|---|---|---|
| ground-state energy/spin | -3.0 | -3.0 | 1 | all-up configuration, periodic boundaries |
| high-T energy/spin (T=200) | -0.005375 | 0.0 | 1 | each bond averages to zero |
| high-T Cv (T=200) | 6.883194097048524e-05 | 7.5e-05 | 1 | Cv -> 3N kb/T^2 * (J^2) = 3/T^2 per spin |
| low-T energy/spin (L=3, T=2.5) vs exact enumeration | -2.8785 | -2.8810 | 1 | exact sum over 2^27 states, MC error 0.0037 |
| low-T activated asymptote (L=4, T=2.5) | -2.8807 | -2.9012 | 1 | single-flip form -3J + 12J exp(-12J/T); the pair term contributes ~0.02 and is the dominant discrepancy |
| energy recomputation | match | match | 1 | E from the saved configuration equals the last recorded energy |
| Wolff dE vs recomputation | 0.0 | 0.0 | 1 | 60 random cluster flips |
| Metropolis acceptance ratio | 0.36787944117144233 | 0.36787944117144233 | 1 | a(dE)/a(-dE) = exp(-beta dE) for dE = 4J |
| enumeration state count | 134217728 | 134217728 | 1 | L = 2 and L = 3 complete enumeration |
| MC vs exact e (L=3) | -1.4366+-0.0047 | -1.4345 | 1 | -- |
| MC vs exact Cv (L=3) | 0.7869+-0.0106 | 0.7854 | 1 | -- |
| MC vs exact chi (L=3) | 0.4414+-0.0055 | 0.4424 | 1 | -- |
| counting estimator f(m) vs exact (L=3) | 0.0035 | < 0.02 J/spin | 1 | paper's Z_N(N,T,M) method; scale is T/N = 0.167 |
| Metropolis vs Wolff Cv (L=8, T=4.9) | 1.583% | < 10% | 1 | -- |
| equilibration: last-quarter mean vs long-run mean | z = 1.72 | z < 3 | 1 | 4 seeds, L=8, T=4.9, 600-sweep equilibration; \|z\| in units of the block standard error |
| Metropolis vs Wolff <e> at T_c^L (L=8) | metro -1.107, wolff -1.106 | agreement within 2% | 1 | single-spin flips cannot tunnel between phases at T_c^L, but in 8000 sweeps the residual bias of the energy is at the 1% level |
| Metropolis vs Wolff <\|m\|> at T_c^L (L=8) | metro 0.377, wolff 0.374 | metro >= wolff | 1 | Metropolis over-orders: metastable domains survive |
| tau_E at T_c (L=8) | 0.64 | finite and < n/50 | 1 | Metropolis, 1 sweep between measurements |
| bootstrap/blocking error ratio | 1.09 | 0.5 - 2 | 1 | independent estimators of the same error |
| peak estimator spread (L=12) | 0.0753 | < 0.112 (2.5 x grid spacing) | 1 | GPR vs spline vs parabola; the grid, not the interpolator, sets the resolution of T_peak |
| energy/magnetization bounds | ok | \|E\|<=3N, \|m\|<=1 | 1 | periodic boundary conditions give -3N <= E <= 3N |
| energy is an integer multiple of J | ok | ok | 1 | no floating-point drift in the enthalpy bookkeeping |
| replica scatter of C_v (sqrt of mean reduced chi^2, ~1) | 1.13 | 0.6 < value < 1.6 | 1 | 123 (L,T) points with >=2 independent replicas; >>1 means the error bars are underestimated (see src/recalibrate_errors.py) |