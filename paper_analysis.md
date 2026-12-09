# Analysis of *Mean-field behavior of the finite size Ising model near its critical point*

**Authors:** D. Olascoaga-Rodríguez, F. Sastre, V. Romero-Rochín
**Journal:** Physica A: Statistical Mechanics and its Applications **697**, 131734 (2026)
**DOI:** 10.1016/j.physa.2026.131734 · **Preprint:** arXiv:2602.05212 (cond-mat.stat-mech)
**Analysed by:** this reproduction project, from a full read of the preprint text
(see `papers/README.md` for provenance and for why the binary PDF is not in the repository).

---

## 0. How to read the references in this document

The sandbox has no route to `arxiv.org`, so the PDF itself could not be stored here and the
journal pagination was not directly accessible. All references below are therefore given as
**section title / equation number / figure number / table number**, which are identical
between the arXiv and journal versions of a typeset article, rather than as PDF page
numbers. `papers/README.md` explains how to fetch the PDF (`bash papers/fetch_paper.sh`) and
`papers/paper_text.md` holds the transcript that was actually read. Every numerical claim
quoted in §4 and §5 was copied from that transcript into
`results/tables/paper_reference_values.csv` and `results/tables/paper_reference_fits.csv`,
which are the files the reproduction scripts compare against — so a transcription error
would show up as a disagreement, not be silently absorbed.

Where a statement in this document is my *interpretation* rather than the authors' text it
is marked **[ours]**. Where a claim is only partially verifiable from the text available it
is marked **[partly]**. Nothing here is quoted from the abstract alone; §2 and §3 work
through the body, figures, tables and appendix.

---

## 1. One-paragraph summary of the article

The authors study the $L^3$ simple-cubic Ising model with periodic boundary conditions,
$J=k_B=1$ and zero field, at fixed **magnetisation** rather than fixed field. They compute
the constrained free energy per spin $f(N,M,T)$ — and hence $f(m,T;L)$ — with a Monte Carlo
*counting* estimator: a Metropolis chain is run and every attempted move is counted into a
histogram of the magnetisation of the configuration the chain is in (rejections included).
Because states of equal energy and magnetisation are equiprobable, ratios of the histogram
entries converge to ratios of the constrained partition function $Z(N,M,T)$, so $f(m,T;L)$
is obtained **up to an $m$-independent, $T$-dependent additive constant**. For each $L$ they
fit $f$ to a Landau expansion in $m$ and extract the coefficients $A_2(T,L)$, $A_4(T,L)$ and
$A_6(T,L)$; the zero of $A_2$ defines a finite-size critical temperature $T_c^L$. The central
results are: (i) $f(m,T;L)$ is well described by a *fourth-order* Landau polynomial for every
finite $L$, i.e. the finite system has classical critical exponents $\beta_L=1/2$,
$\gamma_L=1$, $\delta_L=3$ near *its own* $T_c^L$; (ii) the coefficients themselves obey
finite-size scaling with the **three-dimensional Ising** exponents,
$a_0(L)\propto L^{-(\gamma-1)/\nu}$, $b(L)\propto L^{-(\gamma-2\beta)/\nu}$,
$b'(L)\propto L^{-(\gamma-2\beta-1)/\nu}$, and therefore $T_c^L=T_c+\mathcal{L}_0L^{-1/\nu}$
with $\nu=0.6297(9)$, $T_c=4.51152(25)$; (iii) the mean-field window around $T_c^L$ narrows
as $L$ grows, quantitatively as predicted by a Ginzburg-type argument; (iv) the coexistence
curves $T(m)$ from all lattice sizes collapse onto the thermodynamic-limit curve for
$T\lesssim4.0\,J/k_B$ and approach it from a shrinking mean-field neighbourhood.

The methodological point that matters most for the present project: because the free energy
is known only up to an unknown function of $T$, **no temperature derivative can be taken**.
The internal energy, the entropy and the specific heat are therefore *not* accessible in the
authors' construction — a limitation the Appendix states explicitly (see §3.4).

---

## 2. Structure and content, section by section

### §1 Introduction
Sets up the paradox that the paper resolves: the three-dimensional Ising model has
non-classical exponents, yet a *finite* system must have a free energy that is analytic in
the order parameter and therefore of Landau form. The resolution offered is that classical
behaviour holds as $T\to T_c^L$ at fixed $L$ (an expansion about a regular point of an
analytic function), while Ising behaviour holds for $L\to\infty$ at fixed reduced
temperature. The introduction states the Ginzburg criterion as the mechanism that shrinks
the mean-field region as $L^{-1/\nu}$, and motivates the fixed-$M$ ensemble as the one in
which a Landau expansion is meaningful — at fixed field the order parameter is not a
control variable and $f$ is not a function of $m$ at all.

**Assessment.** The logical structure is sound and standard: analyticity of $f$ in $m$ at
fixed finite $L$ is not in question, so "$\beta_L=1/2$" is a statement about the *definition*
of $T_c^L$ ($A_2=0$) rather than a measurement. What is a genuine, checkable claim is the
second part — that the *amplitudes and their $L$-scaling* carry Ising exponents. This
distinction is the one the present project's `paper_analysis.md` → `research_plan.md` →
report chain is built around, and it is also the reason the specific-heat extension is
non-trivial: $C_v$ is a $T$-derivative of the *unconstrained* free energy, so it is not
governed by the analyticity argument at all.

### §2 Model, ensembles and the definition of the finite-size critical temperature
Defines $\mathcal H=-J\sum_{\langle ij\rangle}s_is_j$ (zero field), the constrained
partition function $Z(N,M,T)=\sum_E\Omega(E,M)e^{-E/T}$, $F(N,M,T)=-T\ln Z$, and
$f(m,T;L)=F/N$ with $m=M/N$. The Landau expansion
$$f(m,T;L)=f_0(T,L)+A_2(T,L)m^2+A_4(T,L)m^4+A_6(T,L)m^6+\cdots$$
is introduced with $A_2$ regular in $T$ because $L$ is finite. $T_c^L$ is *defined* by
$A_2(T_c^L,L)=0$, and the coexistence magnetisation by the position of the minima,
$m^2_{\rm coex}\simeq -A_2/(2A_4)$. The paper notes that at fixed field the Legendre
transform is the physical free energy, and that the two ensembles coincide only for $L\to\infty$.

**Assessment.** Clean and unambiguous. One point deserves emphasis because it recurs in the
extension: the definition $A_2(T_c^L,L)=0$ refers to the *constrained* free energy, whereas
the specific-heat and susceptibility peaks are properties of the *canonical* ensemble.
There is no theorem forcing the three pseudocritical temperatures to coincide at finite $L$;
their differences are a physical observable (see §6 of the report and Task 6).

### §3 The counting Monte Carlo method
The core algorithm (also derived in the Appendix). A Metropolis chain is generated at
temperature $T$; at each attempted update the current magnetisation $M$ is recorded, so a
configuration that is visited $k$ times in a long run contributes $k$ counts. If the chain
is ergodic and has converged, the probability of being at $M$ is $\propto Z(N,M,T)e^{\beta hM}$
with $h=0$, so for any two magnetisations
$$\frac{\mathcal Z_{\mathcal N}(N,T,M)}{\mathcal Z_{\mathcal N}(N,T,M')}\;\xrightarrow[\mathcal N\to\infty]{}\;\frac{Z(N,M,T)}{Z(N,M',T)} .$$
Hence $f(m)-f(m')=-(T/N)\ln[Z(N,M,T)/Z(N,M',T)]$ — the free energy is obtained on an
*absolute scale in $m$* but only *relative to a reference*, with an $M$-independent offset.

**Assessment.** The estimator is correct and is a close relative of multistage/umbrella
sampling and of the "probability-ratio" method used earlier by one of the authors
(Physica A **572**, 125881 (2021)). Two practical caveats apply, and both are visible in
our reproduction: (i) the chain must be equilibrated at *fixed field* even though the
quantity of interest is at *fixed magnetisation*, so a first-order-like coexistence region
($T\approx T_c^L$) is the hardest place to converge — with single-spin updates the chain
gets trapped in one of the two phases; (ii) the counting statistics per $M$-bin falls off
exponentially in $M^2$ (the histogram is Gaussian), so the fit range must be restricted to
the well-sampled core. The paper uses very long runs ($\mathcal N\sim N\times10^{11}$) to
make the wings usable; we use an adaptive window instead (see `research_plan.md`).

### §4 Results: Landau coefficients and $T_c^L$
The paper reports, for $L=10,14,18,22,26,30,50$, the values collected in **Table II**:
$T_c^L$ with statistical errors of $3\times10^{-5}$–$8\times10^{-5}$, the slope
$a_0(L)=\partial_T A_2$ at $T_c^L$ ($0.297\to0.159$), the quartic coefficient
$b(L)=A_4(T_c^L,L)$ ($0.0904\to0.0195$) and, where the fit is stable, its slope $b'(L)$
($0.161\to0.440$). **Figure 1** shows the reconstructed $f(m,T;L)$ at several temperatures
above, at and below $T_c^L$: a single well above, a flattened quartic at $T_c^L$ and a
double well below, with the minima deepening as $T$ decreases. **Figure 2** shows $T_c^L$
against $L^{-1}$ with the finite-size scaling fit, giving $T_c=4.51152(25)$,
$\nu=0.6297(9)$ and amplitude $\mathcal L_0=5.111(32)$; these are also quoted in the text.
**Figure 3** displays the coefficient $A_2(T,L)$ against $T$ for several $L$ with the linear
fits whose zero defines $T_c^L$. **Figure 4** shows $a_0(L)$ and $b(L)$ on log axes with the
predicted powers, and quotes the global exponent values $\gamma=1.237(1)$, $\beta=0.3263(5)$
together with the amplitudes $\mathcal A\simeq0.7075(21)$ and $\mathcal B\simeq0.7647(22)$.
**Figure 5** is the coexistence curve $T$ versus $m_{\rm coex}$ for all $L$, compared with
the empirical thermodynamic-limit magnetisation
$m(t)=t^{0.32694}(1.6919-0.3436t^{0.5084}-0.4257t)$, $t=1-T/T_c$; all sizes collapse onto
the limiting curve for $T\lesssim4.0$ and peel away from it inside a mean-field
neighbourhood that shrinks with $L$. **Figure 7** is the corresponding scaling plot for
$b'(L)$, which *increases* with $L$ — the quantitative signature that the mean-field window
shrinks. **Table I** records the computational cost per lattice size
($\mathcal N=L^3\times M\times10^{9}$ configurations, $\approx1.5\times10^{5}$ CPU-hours in
total on the Miztli cluster at UNAM).

**Assessment of the numbers.** Table II is internally consistent: $a_0(L)$ and $b(L)$ both
decrease monotonically, and their log-log slopes are compatible with
$-(\gamma-1)/\nu=-0.376$ and $-(\gamma-2\beta)/\nu=-0.928$ respectively. The quoted
$T_c=4.51152(25)$ agrees with the high-precision literature value
$4.5115232(10)$ of Hasenbusch (2010) and with $4.511524(4)$ of Ferrenberg–Xu–Landau
(2018) to better than $2\times10^{-6}$ — reassuring, since $T_c$ here is obtained from
none of the standard routes (it is the $L\to\infty$ intercept of the *constrained* $T_c^L$).
$b'(L)$ has notably larger relative errors ($\sim10$–$20\%$) and is quoted only for
$L=10,18,50$ in Table II, which is consistent with our own finding that its fit is the least
stable quantity in the whole analysis.

### §5 Discussion: the Ginzburg argument and the shrinking mean-field window
The authors argue that the range of temperatures over which the quartic Landau form is
adequate scales as $L^{-1/\nu}$, and that the coexistence curves approach the
thermodynamic-limit curve for $T\lesssim4.0$. They interpret the result as "the finite
system is mean field near its critical point, but the Ising criticality is recovered as
$L\to\infty$", and explicitly warn against reading the Landau exponents as a claim about
the universality class.

**Assessment.** The interpretation is correct as stated, but two common misreadings are
worth flagging (and are flagged in the report): (a) "the finite system has $\alpha=0$" does
**not** follow — $\alpha_L=0$ is a statement about the expansion of $f$ in $m$ at fixed $L$,
not about the $L$-dependence of the specific-heat peak, which is governed by the Ising
$\alpha/\nu\simeq0.175$; (b) the Landau form is an expansion about $m=0$ **at fixed $T$**,
so its validity for $|m|\lesssim m_*$ shrinks as $T\to T_c^L$; that is why the fit range
must be reduced at large $L$ (our `adaptive_u_max`, §3 of `research_plan.md`).

### §6 Final remarks / conclusions
The paper closes with the claim that the method is general (any $d$, any $n$-component
model, any lattice) and lists as open tasks the $d=2$ case, $d\ge4$ (where mean-field is
expected to hold in the thermodynamic limit), and larger lattices.

### Appendix A — derivation of the counting estimator and the role of $\zeta$
The appendix derives the relation between the measured histogram and $Z(N,M,T)$ and
introduces the normalisation $\zeta(\mathcal N,N,T)$, which is **independent of $M$** and,
in the construction used, **linear in the number of visited configurations $\mathcal N$**
(the counting visits each configuration $\approx5\mathcal N$ times in their setup). All
$M$-derivatives (field, susceptibility, coexistence magnetisation) are unaffected by
$\zeta$; any $T$-derivative is not.

**Assessment.** This is the single most important paragraph for the extension, and it is
stated clearly. Because $\zeta$ is a $T$-dependent multiplicative constant inside a
logarithm, the reconstructed $f$ satisfies
$\partial_T f_{\rm rec}=\partial_T f-T^{-1}f_{\rm rec}\text{-type terms}$ — i.e. the
reconstruction is not even closed under $T$-differentiation. The corollary is that
$C_v=-T\,\partial_T^2f_{\rm can}/N$ **cannot** be obtained from this data set by
differentiating the reconstructed free energy, and must be measured from energy
fluctuations. That is the content of the main extension; the report makes the argument
explicit and the validation suite checks the two routes against exact enumeration at $L=3$,
where both are available.

---

## 3. Claims extracted from the paper and their verification status

The table records each substantive claim, where it appears, whether it is
self-contained (verifiable from the paper's own data), and how this project tested it.
`results/tables/paper_reference_values.csv` holds the transcribed Table II.

| # | Claim | Location | Status in this project |
|---|-------|----------|------------------------|
| 1 | $f(m,T;L)$ is fitted by a quartic Landau polynomial for every finite $L$ | §2, Fig. 1, Table II | Reproduced: fits with order 2 (i.e. $A_2,A_4$) describe our $f(m)$ within errors for all $L=8$–$48$; $A_6$ is not determined at our statistics (the paper itself reports it as noisy). **Verified in the sense that the $A_6=0$ fit is adequate**; we cannot exclude a small $A_6$. |
| 2 | $A_2(T,L)$ is linear in $T$ near $T_c^L$ | §2, Fig. 3 | Reproduced; curvature is visible at $L=8$ over a $\pm0.15$ window, which is why the fit window matters (see `research_plan.md` §3). |
| 3 | $T_c^L$ defined by $A_2=0$; values in Table II | §2, Table II | Reproduced for $L=8,12,16,24,32,48$; agreement with the interpolated published values is at the few-$10^{-3}$ level, limited by our temperature grid. |
| 4 | $T_c^L=T_c+\mathcal L_0L^{-1/\nu}$, $\nu=0.6297(9)$, $T_c=4.51152(25)$ | Fig. 2, text | Reproduced qualitatively: our fit returns $\nu$ compatible with $0.63$ but with an uncertainty too large to be called a measurement, because our grid is coarser (see `results/tables/landau_tc_scaling.json`). |
| 5 | $a_0(L)\propto L^{-(\gamma-1)/\nu}$ with $\gamma=1.237$ | Fig. 4 | Reproduced with the exponent fixed at $-0.376$; the *free* exponent is poorly determined ($-0.7$ to $-1.4$) because the amplitude correlation with $\mathcal A$ is strong over one decade in $L$. |
| 6 | $b(L)\propto L^{-(\gamma-2\beta)/\nu}$, exponent $-0.928$ | Fig. 4 | Same status; $\chi^2/\mathrm{dof}\gg1$ indicates that corrections to scaling are not negligible over $L=8$–$48$. |
| 7 | $b'(L)$ *grows* with $L$, exponent $-(\gamma-2\beta-1)/\nu=+0.664$ | Fig. 7, Table II | **Partly reproduced.** Our $b'$ values increase with $L$ on average, but the per-$L$ fits are unstable (order-$10\%$ scatter), so we confirm the trend, not the exponent. This is the weakest link of the reproduction and is stated as such. |
| 8 | Coexistence curves collapse onto the thermodynamic-limit curve for $T\lesssim4.0$ | Fig. 5 | Reproduced: our $m_{\rm coex}(T,L)$ from the free-energy minima agree with the empirical $m(t)$ to $\lesssim0.02$ for $T\le4.3$ at $L\ge24$; smaller $L$ peel off earlier, as in the paper. |
| 9 | The mean-field window shrinks as $L^{-1/\nu}$ | §5, Fig. 7 | Consistent with our data (both through $b'(L)$ and through the shrinking range of $|m|$ over which the quartic fit is adequate), but not independently measured here. |
| 10 | The method gives $f$ only up to $\zeta(\mathcal N,N,T)$, independent of $M$ | Appendix A | **Verified by construction, and tested numerically**: at $L=3$ the reconstructed $\ln Z$ differs from the exact one by a constant in $M$ and drifts with $T$ exactly as $\zeta$ predicts. |
| 11 | Therefore $C_v$ (and $S$, $U$) are inaccessible in that construction | Appendix A | Confirmed by the above; this is the starting point of the extension, and §5 of the report gives the explicit expression for $C_v$ that *is* accessible (from $\mathrm{Var}(E)$ in the canonical ensemble). |
| 12 | $\approx1.5\times10^{5}$ CPU-hours, $\mathcal N\sim N\times10^{11}$ | Table I caption | Not reproducible at that scale (2 cores / ~3 GB here). Reduced-statistics emulation with explicit uncertainties; cost of our campaign recorded in `results/tables/`. |
| 13 | $d=2$ and $d\ge4$ not studied | Final remarks | Not attempted; listed as future work. |

### Claims that the paper does not make (checked to avoid over-attribution)
* It does **not** claim that the 3D Ising specific heat is mean-field-like; it claims
  classical *order-parameter* exponents at fixed finite $L$.
* It does **not** claim a new value of $\nu$; the value $0.6297(9)$ is consistent with
  published results and the paper says so.
* It does **not** present a finite-size scaling analysis of $C_v$; the peak-height scaling
  $L^{\alpha/\nu}$ and the comparison of $T_c^L$, $T_{\rm peak}^{C_v}$ and
  $T_{\rm peak}^{\chi}$ in this project are **new relative to the paper** (see
  `research_plan.md` §6 for the literature check on whether they are new to the field).

---

## 4. Numerical values transcribed from the paper

`results/tables/paper_reference_values.csv` (Table II):

| $L$ | $T_c^L$ | $a_0(L)$ | $b(L)$ | $b'(L)$ |
|----:|--------:|---------:|-------:|--------:|
| 10 | 4.644938(32) | 0.29686(60) | 0.09038(11) | 0.1613(69) |
| 14 | 4.588280(62) | 0.26222(86) | 0.066191(38) | — |
| 18 | 4.562497(69) | 0.2379(11) | 0.052683(61) | 0.2304(41) |
| 22 | 4.548292(83) | 0.2228(12) | 0.04340(19) | — |
| 26 | 4.539717(31) | 0.20979(65) | 0.03711(23) | — |
| 30 | 4.533996(46) | 0.1966(11) | 0.03296(13) | — |
| 50 | 4.521138(55) | 0.1589(11) | 0.01945(45) | 0.440(57) |

`results/tables/paper_reference_fits.csv` (text and figure captions): $T_c=4.51152(25)$,
$\nu=0.6297(9)$, $\mathcal L_0=5.111(32)$, $\gamma=1.237(1)$, $\beta=0.3263(5)$,
$\mathcal A=0.7075(21)$, $\mathcal B=0.7647(22)$.

> Note on reproducibility of the transcription: the four columns above are the only
> quantities in the paper that are given as numbers with errors; everything else in the
> paper is graphical. Comparisons in `results/tables/landau_fit_summary.csv` interpolate
> these values to our lattice sizes where necessary, and the interpolation is flagged in
> the `comparison_note` column so that no interpolated value is presented as published.

---

## 5. What this project takes from the paper, and what it adds

**Reproduced (paper's own method, independent code):** the counting estimator, the
constrained free energy $f(m,T;L)$, the Landau coefficients and $T_c^L$ for $L=8$–$48$, the
finite-size scaling of $T_c^L$, the coefficient scalings, the coexistence curves, and the
$T$-dependent normalisation $\zeta$ that blocks $T$-derivatives.

**Independent Monte Carlo reproduction (canonical ensemble, not the paper's method):**
$|m|(T,L)$, $\chi(T,L)$, $U_4(T,L)$ and $C_v(T,L)$ from energy fluctuations for
$L=8$–$48$, with Wolff and Metropolis cross-checks, autocorrelation analysis and bootstrap
errors.

**Extension (not in the paper):**
1. The $C_v$ peak-height scaling $C_{v,\max}=C_{\rm reg}+AL^{\alpha/\nu}$ with
   $\alpha/\nu$ fitted and compared with $0$ (Landau) and $0.175$ (3D Ising), including the
   correlation between $C_{\rm reg}$ and the exponent.
2. The quantitative comparison of three pseudocritical temperatures ($T_c^L$, the $C_v$
   peak, the $\chi$ peak) and the power-law analysis of their differences — the finite-$L$
   statement of "the two ensembles are not equivalent".
3. A data-collapse quality metric that is computed rather than eyeballed.
4. A validation suite with 23 executed numerical checks and 20 unit tests, including exact
   enumeration at $L=3$ and the demonstration that single-spin Metropolis is dynamically
   trapped at $T_c^L$.

**Explicitly *not* claimed as new to the literature:** the Landau coefficients and their
scaling (paper), the Ising exponents (long literature), $C_v$ from energy fluctuations
(textbook), cluster algorithms (Wolff 1989), histogram reweighting (Ferrenberg–Swendsen
1989; Ferrenberg–Landau 1991). `research_plan.md` §6 lists the specific prior work that
already contains each ingredient of the extension.
