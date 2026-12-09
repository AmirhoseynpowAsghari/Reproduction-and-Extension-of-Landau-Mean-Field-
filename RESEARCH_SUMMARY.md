# Research summary

**Project:** reproduction and extension of *Mean-field behavior of the finite size Ising
model near its critical point* (Olascoaga-Rodríguez, Sastre & Romero-Rochín, Physica A
**697**, 131734 (2026); arXiv:2602.05212).

**Extension:** *Specific Heat and Finite-Size Scaling in the Three-Dimensional Ising Model:
A Numerical Extension of Landau Mean-Field Critical Behavior.*

Full write-up: `report/report.pdf` (11 pages of text + 19 figure pages).
Data: `data/raw/`, tables: `results/tables/`, figures: `results/figures/`.

---

## 1. What was reproduced

The paper's central result is that the **constrained** free energy $f(m,T;L)$ of a finite
3D Ising model is analytic in $m$ and therefore of Landau form, with $\beta_L=1/2$,
$\gamma_L=1$, **while the Landau coefficients carry the 3D Ising finite-size scaling**.
Reproduced here with independent code and independent Monte Carlo:

| quantity | paper | this work |
|---|---|---|
| method | counting estimator for $Z(N,M,T)$ | same estimator, re-implemented (`src/landau_analysis.py`), validated against exact enumeration at $L=3$ (agreement $3.5\times10^{-3}\,J$/spin) |
| lattice sizes | 10,14,18,22,26,30,50 | 8,12,16,24,32,48 |
| $T_c^L$ from $A_2(T_c^L,L)=0$ | Table II, errors $\sim3\times10^{-5}$ | reproduced, errors $\sim0.1$--$0.8$ (temperature-grid limited) |
| $a_0(L)$ | $0.297\to0.159$ | $0.43\to0.20$ (same trend, different window) |
| $b(L)$ | $0.0904\to0.0195$ | $0.14\to0.04$ (L=48 fit unstable) |
| $b'(L)$ *growing* with $L$ | $0.16\to0.44$ | trend confirmed, per-$L$ fits too noisy to quote an exponent (**weakest link**) |
| $T_c^L=T_c+\mathcal L_0L^{-1/\nu}$ | $T_c=4.51152(25)$, $\nu=0.6297(9)$ | $T_c=4.498(76)$, $\nu=0.75(7.9)$ free; with $T_c$ fixed: **$\nu=0.624(1.8)$** — consistent, not competitive |
| coexistence curve $T(m)$ | Fig. 5 | reproduced (`fig05`, `fig05b`); collapse onto the limiting curve for $T\lesssim4.0$ |
| $\zeta(\mathcal N,N,T)$ blocks $T$-derivatives | Appendix | verified: the reconstructed $\ln Z$ is offset from the exact one by a constant in $M$ |

**Scale.** The paper used $\mathcal N\sim N\times10^{11}$ configurations and
$\approx1.5\times10^{5}$ CPU-hours. This campaign uses $10^{4}$–$10^{6}$ configurations
per point, 246 runs, **$\approx53$ CPU-hours** on 2 cores. Consequences are stated, not
hidden: $A_6$ undetermined, $T_c^L$ limited by the temperature grid, WHAM converging only
for $L\le16$.

## 2. What is new

1. **The specific heat from energy fluctuations**, $C_v=(\langle E^2\rangle-\langle
   E\rangle^2)/(NT^2)$, for all six lattice sizes — the quantity the paper's construction
   provably cannot produce. The report gives the thermodynamic argument (constrained vs
   canonical free energy, Legendre transform, the unknown $T$-dependent normalisation) and
   then measures $C_v$ in the canonical ensemble.
2. **Peak-height scaling with an independently measured background.** Instead of fitting
   $C_{v,\max}=C_{\rm reg}+AL^{n}$ with everything free (degenerate), $C_{\rm reg}(L)$ is
   read off at $T=4.9\,J/k_B$, outside the rounding region, and four nested hypotheses are
   compared by Akaike weights. **Result: a constant maximum (Landau jump) is rejected**
   ($\Delta\chi^2\sim10^{3}$, weight $\approx0$), while the fitted growth exponent is
   $n=0.25$–$0.55$ depending on the lattice range and background — **it brackets the Ising
   $\alpha/\nu=0.175$ but does not pin it down**. A background-free pair bound
   $C(L_2)/C(L_1)\le(L_2/L_1)^{\alpha/\nu}$ is also reported.
3. **Common critical temperature from all methods.** $T_c$ from the $C_v$ peak
   ($4.4995\pm0.0128$), from the $\chi$ peak ($4.525\pm0.019$), from the Landau
   $T_c^L$ ($4.498\pm0.76$) and the literature value agree within errors in the
   thermodynamic limit; the *finite-$L$* differences $\Delta T$ fall from $0.34$ to
   $0.021\,J/k_B$ between $L=8$ and $48$ — a factor 16, close to $L^{-1/\nu}$, but the fit
   cannot distinguish $L^{-1/\nu}$ from $1/L$.
4. **A validation suite of 23 executed numerical checks + 22 unit tests**, including exact
   enumeration ($2^{27}$ states), detailed balance, Wolff $\Delta E$, counting-estimator
   accuracy, Metropolis–Wolff agreement, equilibration, autocorrelation and
   **uncertainty calibration**.
5. **A bug in our own analysis, found and fixed** (documented in `README.md` §6 and in the
   report): the moving-block bootstrap applied to block means underestimated $C_v$ errors by
   3.9×. Caught by the replica pull distribution (std 4.3 → 1.13), fixed, all runs
   re-analysed, the check is now permanent.

## 3. Conclusions that the data support

* **The finite system is mean-field at fixed $L$ and Ising at fixed $t$ — both statements
  are true and the data show both.** The Landau expansion fits $f(m)$ at every $L$; the
  coefficients scale with Ising exponents (fixed-exponent fits are consistent, though the
  free-exponent fits are unstable over one decade in $L$).
* **The specific-heat maximum grows with $L$** — from $1.80$ at $L=8$ to $3.13\,k_B$/spin at
  $L=48$ — which is *not* what a naive "finite system is Landau, so $C_v$ has a
  size-independent jump" reading would predict. The two statements are compatible because
  $\alpha_L=0$ concerns analyticity in $m$ at fixed $L$, not the $L$-dependence of the peak.
* **The three pseudocritical temperatures differ at finite $L$** and converge to a common
  $T_c$ within errors: the Landau $T_c^L$ (constrained ensemble) is systematically *below*
  the $C_v$ peak for small $L$, and the $\chi$ peak lies between.
* **Single-spin Metropolis is dynamically trapped at $T_c^L$** (energy biased by ~1 % after
  thousands of sweeps); Wolff is the equilibrium reference inside the critical window. This
  is a methodological result that matters for anyone repeating the paper's runs.

## 4. What remains uncertain (and what would settle it)

| open question | why | what is needed |
|---|---|---|
| Is $\alpha/\nu=0.175$ or $0$? | background–amplitude degeneracy; $L\le48$ too small for the asymptotic law | $L=64,96,128$ with $10$–$100\times$ more samples, and $C_{\rm reg}$ from the data |
| The exponent $p$ in $\Delta T(L)$ | $\Delta T$ is 1–20 grid spacings; $T_c^L$ errors are grid-limited | a dedicated $\Delta T=0.002$ scan around each peak, plus a finer Landau temperature grid |
| $b'(L)$ and its predicted growth $L^{0.664}$ | per-$L$ quartic-slope fits are unstable at our statistics | the paper's $\mathcal N\sim10^{11}$ per point |
| WHAM for $L\ge24$ | the equations do not converge with $\sim10^{3}$ samples per $T$ | a factor 10–100 more samples, or a different estimator (e.g. expanded ensemble) |

## 5. Honest novelty statement

The *methods* (fluctuation specific heat, Wolff, histogram reweighting, finite-size
scaling, GPR interpolation) are all standard and are cited as such in the report. What is
new here relative to the paper is (i) the canonical $C_v$ for the same model and lattice
window, (ii) the quantitative statement that the Landau and canonical definitions of the
critical temperature are not interchangeable at finite $L$, with the size of the effect, and
(iii) a fully archived, self-validating pipeline in which every quoted number is traceable
to a file. No new exponent, universality class or method is claimed.
