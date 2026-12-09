# Research plan

**Project:** reproduction and extension of *Mean-field behavior of the finite size Ising
model near its critical point* (Olascoaga-Rodríguez, Sastre & Romero-Rochín, Physica A
**697**, 131734 (2026); arXiv:2602.05212).

**Extension title:** *Specific Heat and Finite-Size Scaling in the Three-Dimensional Ising
Model: A Numerical Extension of Landau Mean-Field Critical Behavior*.

This plan was written **after** a full read of the article (`paper_analysis.md`) and **before**
the production runs, so the choices below are stated in advance and can be checked against
what was actually executed (`git log`, `data/raw/*.csv`, `results/tables/*`). Where a
decision had to be changed during the project, the change and its reason are recorded in §9
"Deviations".

---

## 1. What is being reproduced, what is being extended

| layer | content | source of truth |
|---|---|---|
| **A. Reproduced published data** | Landau coefficients $A_2,A_4$, $T_c^L$, $a_0(L)$, $b(L)$, $b'(L)$, their finite-size scaling and the coexistence curves | Table II, Figs. 1–5, 7 of the paper; transcribed to `results/tables/paper_reference_values.csv` |
| **B. Independent Monte Carlo reproduction** | $|m|(T,L)$, $\chi(T,L)$, $U_4(T,L)$, $C_v(T,L)$ in the canonical ensemble, with Metropolis *and* Wolff | this project's own simulation |
| **C. Extension** | (i) $C_v$ from energy fluctuations, its peak scaling $C_{v,\max}=C_{\rm reg}+AL^{\alpha/\nu}$, (ii) the thermodynamic argument why the paper's construction cannot give $C_v$, (iii) comparison of the three pseudocritical temperatures and the exponent $p$ in $\Delta T(L)\propto L^{-p}$, (iv) computed data-collapse quality, (v) GPR/WHAM/spline peak estimators | this project |

The report keeps these three layers visually separate (its sections are labelled
"Reproduction", "Extension" and "Validation"); no number from layer C is presented as a
reproduction, and no number from layer A is presented as an original computation.

---

## 2. Physical model and conventions

* $L^3$ simple-cubic lattice, periodic boundaries, $J=1$, $k_B=1$, $h=0$.
* $\mathcal H=-J\sum_{\langle ij\rangle}s_is_j$, so $E\in\{-3N,-3N+2,\dots,3N\}$ with
  $N=L^3$ and $3N$ bonds (verified in the validation suite).
* $m=M/N$, $|m|\le1$; $C_v=\big(\langle E^2\rangle-\langle E\rangle^2\big)/(NT^2)$ (per spin,
  in units of $k_B$); $\chi=N(\langle m^2\rangle-\langle |m|\rangle^2)/T$;
  $U_4=1-\langle m^4\rangle/(3\langle m^2\rangle^2)$.
* $T_c=4.5115232$ (Hasenbusch 2010) is the reference value used only for *scaling*
  ($t=(T-T_c)/T_c$), never for fitting.
* Reference exponents: 3D Ising $\nu=0.629971$, $\beta=0.326419$, $\gamma=1.237075$,
  $\alpha=0.11008$ (⇒ $\alpha/\nu=0.17475$); Landau/mean-field $\nu=1/2$, $\beta=1/2$,
  $\gamma=1$, $\alpha=0$.

---

## 3. The methodological problem and how it is handled

**The obstruction.** The counting estimator returns $Z(N,M,T)$ up to an $m$-independent
factor $\zeta(\mathcal N,N,T)$. Consequently $f$ is known only up to $-TN^{-1}\ln\zeta$,
and $T$-derivatives of $f$ are meaningless. Three consequences drive the design:

1. Landau fits must use *only* $m$-dependent information; the additive constant is absorbed
   into $f_0$ and never used.
2. $C_v$ must come from the **canonical** ensemble (energy fluctuations), not from
   differentiating the reconstructed $f$. This is the extension.
3. The constrained and canonical free energies differ at finite $L$; the report states the
   Legendre relation explicitly rather than treating the two $C_v$'s as interchangeable.

**Fit-window choice (the main numerical difficulty).** The histogram of visited $M$ is
Gaussian with width $\propto\sqrt{N}$, so the well-sampled range of $u=|m|$ shrinks as $L$
grows. A fixed $|m|\le u_{\max}$ therefore cannot be used across all sizes. We adopt an
*adaptive* window: the weighted 95th percentile of the sampled $|m|$, with a floor of
$u_{\max}\ge0.02$; the resulting $u_{\max}$ is 0.25–0.49 for $L=8$ and 0.02–0.16 for $L=48$.
The paper's very long runs make larger windows usable; this is the clearest consequence of
our reduced statistics and is reported as a systematic, not hidden.

**Order of the Landau polynomial.** Order 2 ($A_2m^2+A_4m^4$) is the default; order 3/4
(including $A_6$, $A_8$) was tried and found unstable at our statistics (the paper itself
reports $A_6$ as noisy). The adequacy of order 2 is checked by the residual $\chi^2$ and by
the stability of $A_2,A_4$ when a sixth-order term is added.

---

## 4. Simulation design

### 4.1 Lattice sizes and temperatures
$L\in\{8,12,16,24,32,48\}$ (L=64 dropped: cost with ~$2$ cores, no new information for the
exponent fits because the asymptotic regime would need $L\ge96$ for the same statistics).
Temperature grid: 4.000, 4.200, 4.350, 4.420, 4.460, 4.480, 4.500, 4.5115, 4.530, 4.560,
4.620, 4.700, 4.800, 5.000, 5.200, plus small-$L$ extras (4.400, 4.650 for $L=8,12$; 4.600
for $L=16$) to resolve the specific-heat maximum. Grid spacing $\approx0.02$–$0.03$ in the
critical window, which is *finer than* the rounding width $L^{-1/\nu}$ only for $L\lesssim16$
— a known limitation for the peak-position analysis.

### 4.2 Algorithms
* **Wolff single-cluster** inside $[4.30,4.74]$, **single-spin Metropolis** (checkerboard)
  outside. Justification: at $T_c^L$ single-spin Metropolis is dynamically trapped (it
  remains in one of the two phases for thousands of sweeps; demonstrated numerically in the
  validation suite), so it cannot be the equilibrium reference in the critical window.
* Both algorithms are run at the window edges ($T=4.35$ and $4.70$) to cross-check
  ($\to$ `results/tables/algorithm_comparison.csv`).
* Measurement interval chosen from a pilot run so that the interval exceeds
  $2\tau_{\rm int}$; the realised $\tau_{\rm int}$ is stored per run.

### 4.3 Statistics
2 replicas (distinct seeds, scrambled) $\times$ 400–900 measurements per $(L,T)$, with
equilibration of 400–1200 sweeps, giving 800–1800 measurements per point. Errors: moving-block
bootstrap (primary) and Flyvbjerg–Petersen blocking (cross-check).

### 4.4 The free-energy campaign (paper's method)
Separate campaign, same lattice sizes, ~30 temperatures per size concentrated in
$[4.3,4.8]$, storing the full magnetisation and energy histograms used by the counting
estimator (`data/raw/histograms/`). Fits are redone offline by `src/recompute_landau.py`
without re-simulating, so a change in fit order or window costs seconds, not hours.

---

## 5. Analysis plan (in execution order)

1. **Thermodynamic observables** (`analyze_thermo.py`): $e,\ |m|,\ \chi,\ U_4,\ C_v$ with
   errors, autocorrelation times, $\tau_{\rm int}(L,T)$.
2. **Peak extraction** — four independent estimators, all reported:
   (a) local parabola on the three points around the maximum, (b) cubic spline, (c) Gaussian
   process regression with a squared-exponential kernel and white-noise term, (d)
   multi-histogram reweighting (WHAM) where it converges. GPR is treated as an
   *interpolator*, not as a physics model; it is never used to infer an exponent.
3. **Landau fits** (`analyze_landau.py`, `recompute_landau.py`): per-$(L,T)$ quartic fit,
   then $T_c^L$ from $A_2(T_c^L)=0$, $a_0$ from the slope, $b,b'$ from $A_4$.
4. **Finite-size scaling** (`finite_size_scaling.py`): $T_c^L=\Tc+\mathcal L_0L^{-1/\nu}$
   (free, with $L=8$ dropped, and with $\Tc$ fixed at the literature value);
   $a_0,b,b'$ versus $L$ with the exponent fixed and free.
5. **$C_v$ peak scaling**: $C_{v,\max}=C_{\rm reg}+AL^{\alpha/\nu}$, with and without a
   correction $(1+bL^{-\omega})$, $\omega=0.83$ fixed; backgrounds $C_{\rm reg}\in\{0,
   \text{free}, c_0+c_1t\}$; $L_{\min}=8,12,16$. Report the whole family of answers and the
   correlation between $C_{\rm reg}$ and $\alpha/\nu$ rather than a single number.
6. **Pseudocritical comparison**: $\Delta T_{1}(L)=|T_c^L-T_{\rm peak}^{C_v}|$ and
   $\Delta T_2(L)=|T_c^L-T_{\rm peak}^{\chi}|$, fitted to $AL^{-p}$ and to $A+BL^{-p}$;
   compare $p$ with $1/\nu=1.587$ and with $1$.
7. **Collapse**: $C_vL^{-\alpha/\nu}$ versus $tL^{1/\nu}$ for the Landau, Ising and fitted
   exponents, with the computed quality metric $S$ (within-bin vs total variance) and a
   scan of $S$ over $(\alpha/\nu,\nu)$.
8. **Validation** (`src/validation.py` + `tests/`): see §7.

---

## 6. Literature check on the extension (done before writing the report)

* **$C_v$ from energy fluctuations** — textbook statistical mechanics; not new.
* **$C_v$ finite-size scaling and the 3D Ising specific heat** — Ferrenberg & Landau, Phys.
  Rev. B **44**, 5081 (1991); Hasenbusch, Phys. Rev. B **82**, 174433 (2010) (who gives
  $\alpha/\nu$ from the scaling of the peak); Blöte *et al.*, PRL **76**, 2613 (1996). The
  *method* is therefore not new, and the report must not claim otherwise.
* **Comparison of pseudocritical temperatures from different observables** — extensively
  studied (Binder 1981; Ferrenberg–Landau 1991; Hasenbusch 2010; Sastre, Physica A **572**,
  125881 (2021)). What is specific here is the comparison of the *constrained-free-energy*
  $T_c^L$ with canonical peaks, which the original paper does not do.
* **Data-collapse quality metrics** — standard practice; our $S$ metric is a convenience, not
  a new method.
* **GPR for peak finding** — a convenience; polynomial/spline fits are the established
  practice and are reported alongside.

**Conclusion of the check:** the extension's novelty is narrow and honest: it *completes* the
paper's program by supplying the thermodynamic quantity the paper's construction cannot
give, for the same model and the same finite-size window, and it quantifies the difference
between the two definitions of $T_c$. No new exponent is claimed.

---

## 7. Validation plan (executed, not asserted)

Exact results available for $L\le3$ (full enumeration of $2^{27}$ states for $L=3$) provide
absolute benchmarks:

| check | benchmark |
|---|---|
| ground state | $E_0/N=-3$ exactly; consistency with bond counting |
| high-$T$ limit | $e\to0$, $C_v\to0$; first correction $e\simeq-3J+12J e^{-12J/T}$ |
| low-$T$ limit | activated form $e\simeq-3J-6J\,e^{-8J/T}$-type behaviour |
| exact thermodynamics (L=3) | $e$, $C_v$, $\chi$, $|m|$, $U_4$ at 5 temperatures |
| energy recomputation | incremental $\Delta E$ vs full recomputation, every step |
| detailed balance | Metropolis/Wolff acceptance ratios vs $\min(1,e^{-\beta\Delta E})$ |
| enumeration sum rules | $\sum_{E,M}\Omega=\sum_M\Omega(E,M)$ etc. |
| counting estimator | reconstructed $f(m)$ vs exact $f(m)$ at $L=3$ |
| Metropolis vs Wolff | $L=4$ and $L=8$ at three temperatures |
| equilibration | last-quarter mean vs long-run mean, in units of its standard error |
| autocorrelation | $\tau_{\rm int}$ vs binning; blocking vs bootstrap errors |
| peak estimators | spread among parabola/spline/GPR/WHAM |
| bounds | $-3N\le E\le3N$, $|m|\le1$, $E$ an integer |

The validation report (`validation_report.md`) is **generated from**
`results/tables/validation_checks.csv`, so a check that was not run cannot appear as passed.

---

## 8. Deliverables and repository layout

```
papers/            provenance + fetch script (+ transcript of the article)
src/               ising_model, metropolis, wolff, observables, landau_analysis,
                   reweighting, finite_size_scaling, gaussian_process, run_campaign,
                   run_landau_campaign, recompute_landau, analyze_thermo, analyze_landau,
                   critical_temperatures, validation, plot_style, make_figures,
                   report_builder, utils
configs/           test.yaml, pilot.yaml, research.yaml, landau.yaml
notebooks/         quickstart, reproduction walkthrough, specific-heat analysis
data/raw/          observables CSVs, histograms (.npz), time series, logs, environment
data/processed/    reweighted densities, merged summaries
results/figures/   figNN_*.pdf/.svg/.png
results/tables/    every table in the report, plus paper reference values
report/            report.tex, report.pdf
paper_analysis.md, research_plan.md, validation_report.md, README.md, requirements.txt
```

Figures are written in PDF + SVG + PNG at 300 dpi, with axis labels, units
($J/k_B$ for $T$; $k_B$ for $C_v$; $J$ for $E$) and error bars or bands wherever a Monte
Carlo estimate is plotted.

---

## 9. Deviations from this plan (recorded during execution)

| planned | actual | reason |
|---|---|---|
| $L=64$ included | dropped | cost/benefit: $L=64$ at the statistics of $L=48$ costs ~4× more per point and adds no leverage on $\alpha/\nu$ without $L\ge96$ |
| fixed $u_{\max}=0.36$ for all $L$ | adaptive $u_{\max}$ (weighted 95th percentile, floor 0.02) | the histogram support does not reach 0.36 for $L\ge24$; a fixed window silently fitted noise |
| single-histogram reweighting for $C_v$ | multi-histogram (WHAM) with a validity flag | single-histogram reweighting is unusable at $L\ge32$ (weight ratios 0.24–0.78) |
| WHAM for all $L$ | WHAM only $L\le16$ | the WHAM equations do not converge for $L\ge24$ with the available samples; flagged `wham_valid=0` instead of reporting a spurious peak |
| GPR as the only peak estimator | GPR primary + spline + parabola + WHAM | the temperature grid is coarser than the peak width for large $L$; a single interpolator would hide that |
| validation checks written as text | machine-generated CSV → report | guarantees no check is claimed unrun |
| one campaign pass | plus a **top-up pass** (`configs/research_topup.yaml`, 56 extra runs) | two upgrades arrived after the first pass finished: the block-bootstrap error bug (see below) and a temperature grid that missed the $C_v$ maximum of $L=24,32$. The top-up adds independent replicas with new seeds and a finer grid; rows for old $(L,T)$ points are averaged with the new replicas |
| bootstrap on block means | bootstrap on contiguous blocks of the raw series | the block-mean version underestimates the error of a variance-like estimator by $\sqrt{n_{\rm blocks}}$; the replica pull distribution exposed it (std 4.3 → 1.13). Recorded in `README.md` §6, `src/recalibrate_errors.py` and the report |
| Landau $T_c^L$ treated as the reference critical temperature | all four definitions compared, differences quantified | the paper's $T_c^L$ is a *constrained*-ensemble quantity; the report shows the three definitions differ at finite $L$ and converge within errors |
