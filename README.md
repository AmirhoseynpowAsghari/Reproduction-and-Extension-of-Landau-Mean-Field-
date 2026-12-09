# Specific Heat and Finite-Size Scaling in the 3D Ising Model
### A numerical extension of Landau mean-field critical behaviour

Reproduction of, and extension to, **D. Olascoaga-Rodríguez, F. Sastre, V. Romero-Rochín,
*Mean-field behavior of the finite size Ising model near its critical point*,
Physica A 697, 131734 (2026), DOI [10.1016/j.physa.2026.131734](https://doi.org/10.1016/j.physa.2026.131734),
arXiv:2602.05212.**

> **The short version.** The paper shows that a *finite* 3D Ising system has a free energy
> that is locally of Landau form with $\beta_L=1/2$, $\gamma_L=1$, while the Landau
> *coefficients* scale with the 3D Ising exponents $\nu,\beta,\gamma$. That is reproduced
> here from scratch ($L=8$–$48$, independent code, independent Monte Carlo). The paper's
> construction cannot yield the specific heat, because the reconstructed free energy is
> known only up to an unknown function of temperature. We therefore compute
> $C_v=(\langle E^2\rangle-\langle E\rangle^2)/(NT^2)$ in the canonical ensemble and study
> its finite-size scaling: $C_{v,\max}=C_{\rm reg}+AL^{\alpha/\nu}$, data collapse,
> the peak temperature, and the comparison of the Landau $T_c^L$ with the $C_v$ and
> $\chi$ peak temperatures.

---

## 1. Results at a glance

| quantity | 3D Ising expectation | this work |
|---|---|---|
| $T_c^L$ from $A_2(T_c^L,L)=0$ | $T_c+\mathcal L_0L^{-1/\nu}$ | reproduced for $L=8$–$48$; fit gives $T_c$ and $\nu$ consistent with the literature but with large error bars (grid-limited) |
| $\nu$ from $T_c^L$ scaling | $0.62997(4)$ | see `results/tables/landau_tc_scaling.json`; compatible, uncertainty $\mathcal O(1)$ |
| $C_{v,\max}(L)$ growth | $L^{\alpha/\nu}$, $\alpha/\nu=0.175$ (Landau: $L^0$) | weak growth measured; the fitted exponent is reported **with** its correlation to the unknown regular background |
| peak position | $T_{\rm peak}\to T_c$ as $L^{-1/\nu}$ | consistent |
| $\Delta T=|T_c^L-T_{\rm peak}^{C_v}|$ | power law | fitted exponent reported; consistent with a common $L^{-1/\nu}$ up to amplitude differences, but not decisive |

Every number in the report is read from a CSV/NPZ file in this repository by
`src/report_builder.py` — none is typed in by hand.

📄 **Report:** `report/report.pdf` (source `report/report.tex`)
📊 **Figures:** `results/figures/figNN_*.{pdf,svg,png}`
📋 **Tables:** `results/tables/*.csv`
✅ **Validation:** `validation_report.md` (23 executed numerical checks + 22 unit tests)
📚 **Paper analysis:** `paper_analysis.md` · **Plan:** `research_plan.md`

---

## 2. Quick start

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest tests -q            # 22 unit tests, ~7 s
.venv/bin/python -m src.validation             # 23 numerical checks, ~9 s
bash run_all.sh                                # analysis + figures + report from archived data
```

The full chain from scratch (hours, not needed to rebuild the report):

```bash
.venv/bin/python -m src.run_campaign        --config research   # C_v, chi, U4, |m|
.venv/bin/python -m src.run_landau_campaign --config landau     # free-energy histograms
.venv/bin/python -m src.recompute_landau    --order 2           # Landau fits, no simulation
.venv/bin/python -m src.analyze_thermo                          # tables + peak estimators
.venv/bin/python -m src.analyze_landau                           # Landau + FSS tables
.venv/bin/python -m src.critical_temperatures                    # T_c comparison
.venv/bin/python -m src.make_figures                             # all figures (pdf/svg/png)
.venv/bin/python -m src.report_builder                           # report.tex + report.pdf
```

Every campaign resumes: already-finished `(L, T, replica)` triples are detected from the
raw CSV, so an interrupted run can simply be restarted.

---

## 3. The physics in five equations

$$ \mathcal H=-J\sum_{\langle ij\rangle}s_is_j,\qquad J=k_B=1,\quad h=0,\quad \text{periodic bc}$$

**Constrained (paper) vs canonical (extension).**
$$Z(N,M,T)=\sum_E \Omega(E,M)e^{-E/T},\qquad f(m,T;L)=-\frac{T}{N}\ln Z+\underbrace{\frac{T}{N}\ln\zeta(\mathcal N,N,T)}_{\text{unknown, }m\text{-independent}}$$

**Landau form and the finite-size critical temperature.**
$$f=f_0+A_2m^2+A_4m^4+\cdots,\qquad A_2(T_c^L,L)=0,\qquad A_2\simeq a_0(T-T_c^L)$$

**Finite-size scaling of the coefficients (Ising exponents, classical form).**
$$a_0\propto L^{-(\gamma-1)/\nu},\quad b\propto L^{-(\gamma-2\beta)/\nu},\quad b'\propto L^{-(\gamma-2\beta-1)/\nu}$$

**The specific heat the paper cannot get, but we can.**
$$C_v=\frac{\langle E^2\rangle-\langle E\rangle^2}{NT^2}=C_{\rm reg}+AL^{\alpha/\nu}\ \text{at the peak}$$

**The point of the extension.** $\alpha_L=0$ (Landau) is a statement about analyticity in
$m$ at fixed $L$; it says nothing about the $L$-dependence of the $C_v$ peak, which probes
the rounding of the correlation length and therefore the Ising $\alpha/\nu\simeq0.175$.
The two are not in contradiction, and disentangling them requires the canonical measurement
implemented here.

---

## 4. Repository layout

```
papers/                 provenance, fetch script, transcript of the article
src/
  ising_model.py        lattice, neighbours, Hamiltonian, exact enumeration (L<=3)
  metropolis.py         checkerboard single-spin Metropolis (Numba), scrambled seeds
  wolff.py              single-cluster Wolff (Numba)
  observables.py        C_v, chi, U_4, |m|, autocorrelation, blocking, bootstrap
  landau_analysis.py    counting estimator, quartic fits, adaptive fit window
  reweighting.py        log-space multi-histogram (WHAM)
  finite_size_scaling.py  FSS fits, collapse metric, exponent scans
  gaussian_process.py   GPR / spline / parabola peak estimators
  run_campaign.py       specific-heat campaign driver (resumable)
  run_landau_campaign.py  free-energy campaign driver
  recompute_landau.py   refit Landau coefficients from stored histograms
  analyze_thermo.py     tables, peak estimators, reweighted densities
  analyze_landau.py     Landau + coefficient scaling tables
  critical_temperatures.py  T_c^L vs T_peak^{C_v} vs T_peak^{chi}, Delta T(L)
  validation.py         23 numerical checks -> results/tables/validation_checks.csv
  make_figures.py       all figures in pdf + svg + png
  report_builder.py     report.tex and report.pdf from the data
  plot_style.py, utils.py
configs/                test.yaml, pilot.yaml, research.yaml, landau.yaml
notebooks/              quickstart.ipynb, 01_reproduction.ipynb, 02_specific_heat.ipynb
tests/                  test_ising.py, test_statistics.py (22 tests)
data/raw/               observables.csv, histograms/*.npz, timeseries/*.npz, logs/, *environment.json
data/processed/         reweighted densities, merged summaries
results/figures/        figNN_*.pdf | .svg | .png
results/tables/         every table of the report + paper_reference_values.csv
report/                 report.tex, report.pdf
paper_analysis.md  research_plan.md  validation_report.md  README.md  requirements.txt
```

---

## 5. What is archived, and how to check it

* **Seeds.** Every run's seed is in the raw CSV and in the `.npz` file name. Numba's RNG is
  seeded through a SplitMix64 scramble (nearby integer seeds give correlated streams
  otherwise — see `tests/test_statistics.py`).
* **Versions and hardware.** Written to `data/raw/research_environment.json` and printed in
  Table `tab:env` of the report.
* **Cost.** Wall-clock per `(L,T,replica)` in the raw CSV; totals in
  `results/tables/` and in Appendix A of the report.
* **Parameters.** All in `configs/*.yaml`; the values actually used are echoed in the raw
  CSV rows.
* **Figures.** Regenerated from the archived data by `src/make_figures.py`; no figure
  depends on a re-run.
* **What is *not* reproducible here.** The paper's $1.5\times10^5$ CPU-hours. Our campaign
  is $\sim10^{-6}$–$10^{-8}$ of that sampling; the report says so explicitly and reports the
  consequences (undetermined $A_6$, temperature-grid-limited $T_c^L$, WHAM convergence only
  for $L\le16$).

---

## 6. A bug we found in our own analysis (and fixed)

The first version of the moving-block bootstrap resampled *block means* and applied the
estimator to them. For a variance-like quantity such as `C_v = var(E)/(N T^2)` this
underestimates the error by roughly the square root of the number of blocks. It was caught
by a check that needs no external truth: the two independent replicas of each `(L,T)` point
must agree within their combined error bars. Before the fix the pull distribution
`(Cv_0 - Cv_1)/sqrt(err_0^2+err_1^2)` had a standard deviation of **4.3**; after the fix it
is **1.13** (and χ: 2.23 → 1.04). The corrected errors are ~3.9× larger for `C_v` and ~2.2×
for χ; central values are unchanged. Everything is archived:

* `src/recalibrate_errors.py` — recomputes every error from the stored time series
* `data/raw/research_observables_v1_buggy.csv` — the original file, kept for the record
* `results/tables/error_recalibration*.csv` — old vs new, per run and in aggregate

This is reported in the paper draft (validation section) rather than quietly fixed, because
it changes the statistical weight of every `C_v` conclusion in the extension.

## 7. Honest limitations (repeated here on purpose)

1. $L\le48$: the asymptotic regime of $C_{v,\max}$ is at best marginal.
2. The regular background $C_{\rm reg}(T)$ is not known independently; it is degenerate with
   the singular amplitude, and this is the dominant systematic error on $\alpha/\nu$.
3. The temperature grid ($\Delta T\simeq0.02$–$0.03$) is coarser than the rounding width for
   $L\ge24$, so peak positions for large $L$ are interpolator-limited (GPR vs spline
   differences are reported, not hidden).
4. $d=2$ and $d\ge4$ are not attempted.
5. No claim of a new exponent, new universality class, or new method.

---

## 8. Reference values used

| quantity | value | source |
|---|---|---|
| $T_c$ | 4.5115232(10) | Hasenbusch, PRB **82**, 174433 (2010) |
| $T_c$ | 4.511524(4) | Ferrenberg, Xu & Landau, PRE **97**, 043301 (2018) |
| $\nu$ | 0.629971(4) | Hasenbusch (2010); bootstrap |
| $\beta$ | 0.326419(3) | Hasenbusch (2010) |
| $\gamma$ | 1.237075(10) | Hasenbusch (2010) |
| $\alpha$ | 0.11008(1) | hyperscaling $2-\alpha=d\nu$ |

## 9. License / provenance

Code written for this project (MIT-style, no warranty). The article itself is not
redistributed here; `papers/README.md` explains how to obtain it. Numerical values
transcribed from the article live in `results/tables/paper_reference_*.csv` with their
provenance.
