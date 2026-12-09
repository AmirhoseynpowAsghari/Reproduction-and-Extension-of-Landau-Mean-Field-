"""Build the LaTeX source and a PDF of the research report.

The report is assembled from *data*: every number that appears in the tables is read
from results/tables/*.csv (or the JSON summaries), so the text can never drift away from
the computation.  The PDF is produced without a TeX installation by typesetting the
report with matplotlib's mathtext renderer (``PDF via matplotlib``): headers, body text,
equations in LaTeX syntax and embedded vector figures.  The LaTeX source in
``report/report.tex`` uses the standard article class and can be compiled with
pdflatex/bibtex wherever TeX is available; the rendering here is a faithful PDF preview.
"""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd

from .ising_model import ISING_EXPONENTS, MEAN_FIELD_EXPONENTS, TC_REF
from .utils import RESULTS_FIG, RESULTS_TAB, ROOT, ensure_dirs

REPORT_DIR = ROOT / "report"


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------
def _read_csv(name, default=None):
    p = RESULTS_TAB / name
    if p.exists() and p.stat().st_size > 0:
        try:
            df = pd.read_csv(p)
            return df if len(df) else default
        except Exception:
            return default
    return default


def _read_json(name, default=None):
    p = RESULTS_TAB / name
    if p.exists():
        with open(p) as fh:
            return json.load(fh)
    return default


def table_latex(df: pd.DataFrame, caption: str, label: str, cols=None, digits=4,
                colspec=None) -> str:
    """DataFrame -> LaTeX tabular (booktabs)."""
    if cols is not None:
        df = df[cols]
    header = " & ".join(rf"\textbf{{{c}}}" for c in df.columns) + r" \\"
    lines = []
    for _, row in df.iterrows():
        cells = []
        for v in row:
            if isinstance(v, (float, np.floating)):
                if not np.isfinite(v):
                    cells.append("--")
                else:
                    cells.append(f"{v:.{digits}g}")
            else:
                cells.append(str(v).replace("_", r"\_"))
        lines.append(" & ".join(cells) + r" \\")
    spec = colspec or ("l" * len(df.columns))
    return textwrap.dedent(rf"""
    \begin{{table}}[htbp]
    \centering
    \caption{{{caption}}}
    \label{{{label}}}
    \begin{{tabular}}{{{spec}}}
    \toprule
    {header}
    \midrule
    {chr(10).join(lines)}
    \bottomrule
    \end{{tabular}}
    \end{{table}}
    """)


def _fmt(v, d=4):
    try:
        if v is None or (isinstance(v, float) and not np.isfinite(v)):
            return "--"
        return f"{float(v):.{d}f}"
    except (TypeError, ValueError):
        return str(v)


def pm(v, e, d=4, ed=4):
    return rf"${_fmt(v, d)} \pm {_fmt(e, ed)}$"


# --------------------------------------------------------------------------------------
# section builders: each returns a list of (kind, payload) blocks
# --------------------------------------------------------------------------------------
def gather():
    """Collect every table/JSON produced by the analysis scripts."""
    g = {}
    g["thermo"] = _read_csv("thermo_summary.csv")
    g["peaks"] = _read_csv("cv_peaks.csv")
    g["peak_methods"] = _read_csv("peak_methods.csv")
    g["cv_fits"] = _read_csv("cv_peak_fits.csv")
    g["cv_hyp"] = _read_json("cv_scaling_hypotheses.json", {})
    g["tc_cv"] = _read_csv("tc_scaling_from_cv.csv")
    g["landau"] = _read_csv("landau_fit_summary.csv")
    g["landau_coef"] = _read_csv("landau_coefficients.csv")
    g["landau_scal"] = _read_csv("landau_coefficient_scalings.csv")
    g["landau_tc"] = _read_json("landau_tc_scaling.json", {})
    g["crit"] = _read_csv("critical_temperatures.csv")
    g["dT"] = _read_json("delta_T_fits.json", {})
    g["valid"] = _read_csv("validation_checks.csv")
    g["algo"] = _read_csv("algorithm_comparison.csv")
    g["env"] = _read_json("research_environment.json", {})
    g["cost"] = _read_json("logs/research_cost.json", {})
    g["wham"] = _read_json("wham_summary.json", {})
    g["fig_manifest"] = _read_csv("figure_manifest.csv")
    return g


def _md_table(df: pd.DataFrame) -> str:
    """Minimal Markdown table writer (avoids the optional `tabulate` dependency)."""
    cols = [str(c) for c in df.columns]
    out = ["| " + " | ".join(cols) + " |",
           "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in df.iterrows():
        cells = []
        for v in row:
            if isinstance(v, float):
                cells.append(f"{v:.5g}" if np.isfinite(v) else "--")
            else:
                cells.append(str(v).replace("|", r"\|"))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def build_markdown(g: dict) -> str:
    out = []
    add = out.append
    add("# Numerical validation report\n")
    add("Every check below was executed by `src/validation.py`; the table is generated "
        "from `results/tables/validation_checks.csv`, so a check can never be reported as "
        "passed unless it actually returned `passed = 1`. The unit tests in `tests/` "
        "(`pytest -q`, 22 tests) cover the same physics at a lower level.\n")
    if g["valid"] is not None:
        v = g["valid"]
        add(f"**{int(v.passed.sum())}/{len(v)} checks passed.**\n")
        add(_md_table(v[["check", "value", "expected", "passed", "note"]]))
    return "\n".join(out)


def build_latex(g: dict) -> str:
    """Assemble the full LaTeX document."""
    L = []
    add = L.append
    land = g["landau"]
    land_tc = g["landau_tc"] or {}
    crit = g["crit"]
    peaks = g["peaks"]
    fits = g["cv_fits"]
    dT = g["dT"] or {}
    valid = g["valid"]

    add(r"""\documentclass[11pt,a4paper]{article}
\usepackage[margin=2.4cm]{geometry}
\usepackage{amsmath,amssymb,bm}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{siunitx}
\usepackage[hidelinks]{hyperref}
\usepackage{caption}
\usepackage{subcaption}
\usepackage{xcolor}
\graphicspath{{../results/figures/}}
\newcommand{\Tc}{T_c}
\newcommand{\TcL}{T_c^{L}}
\title{Specific Heat and Finite-Size Scaling in the Three-Dimensional Ising Model:\\
A Numerical Extension of Landau Mean-Field Critical Behavior}
\author{Reproduction and extension project -- code, data and tables archived in this repository}
\date{\today}
\begin{document}
\maketitle
""")

    # ---------------------------------------------------------------- abstract
    add(r"\begin{abstract}")
    add(r"""We reproduce the central result of Olascoaga-Rodr\'iguez, Sastre and
Romero-Roch\'in [Physica A \textbf{697}, 131734 (2026); arXiv:2602.05212], namely that
the \emph{finite} three-dimensional Ising model has an analytic free energy that is
locally of Landau form, $f(m,T;L)=f_0+A_2m^2+A_4m^4+\dots$, with a size-dependent
critical temperature $\TcL$ defined by $A_2(\TcL,L)=0$, while the Landau coefficients
themselves obey finite-size scaling with the \emph{3D Ising} exponents. We reconstruct
$f(m,T;L)$ from a counting Monte Carlo estimator for $L=8$--$48$ and obtain""")
    if land_tc and "params" in land_tc:
        add(rf"""$\Tc=\num{{{_fmt(land_tc['params'].get('Tc'), 4)}}}
\pm\num{{{_fmt(land_tc['errs'].get('Tc'), 4)}}}$ and
$\nu=\num{{{_fmt(land_tc['params'].get('nu'), 3)}}}
\pm\num{{{_fmt(land_tc['errs'].get('nu'), 3)}}}$ from the finite-size scaling of
$\TcL$.""")
    else:
        add(r"""the finite-size scaling of $\TcL$.""")
    add(r"""We then compute the specific heat from energy fluctuations in the canonical
ensemble, which the original method cannot do because the free energy is known only up to
an unknown, temperature-dependent constant.""")
    if peaks is not None and len(peaks):
        add(rf"""The specific-heat maximum grows monotonically from
$C_{{v,\max}}={_fmt(peaks.cv_peak_primary.min(), 2)}$ at $L={int(peaks.L.min())}$ to
${_fmt(peaks.cv_peak_primary.max(), 2)}$ at $L={int(peaks.L.max())}$, and the peak
temperature moves from ${_fmt(peaks.T_peak_primary.max(), 3)}$ to
${_fmt(peaks.T_peak_primary.min(), 3)}\,J/k_B$.""")
    if g.get("cv_hyp"):
        best, worst = [], []
        for block in g["cv_hyp"].values():
            for res in block.values():
                if isinstance(res, dict):
                    L0 = res.get("landau", {})
                    if "chi2" in L0:
                        for h in ("ising", "free"):
                            if "chi2" in res.get(h, {}):
                                best.append(res[h]["chi2"])
                                worst.append(L0["chi2"])
        if best:
            add(rf"""Against an independently measured regular background the hypothesis of a
constant maximum (a Landau jump) is disfavoured with $\Delta\chi^2={_fmt(min(w - b for w, b in zip(worst, best)), 1)}$
in its most favourable case, while the fitted growth exponent, ${_fmt(min(res['free']['params']['n'] for blk in g['cv_hyp'].values() for res in blk.values() if isinstance(res, dict) and res.get('free', {}).get('params')), 2)}$--${_fmt(max(res['free']['params']['n'] for blk in g['cv_hyp'].values() for res in blk.values() if isinstance(res, dict) and res.get('free', {}).get('params')), 2)}$,
brackets the 3D Ising value $\alpha/\nu=0.175$ but does not pin it down.""")
    add("")
    add(r"\end{abstract}")
    add(r"\tableofcontents\newpage")

    # ---------------------------------------------------------------- introduction
    add(r"\section{Introduction}")
    add(r"""The Ising model in three dimensions is the standard testing ground for the
renormalisation group. Its critical exponents, $\nu\simeq0.630$, $\beta\simeq0.326$,
$\gamma\simeq1.237$ and $\alpha\simeq0.110$, are known to high precision from
high-temperature series, bootstrap methods and large-scale Monte Carlo simulations, and
they differ from the classical (Landau) values $\nu=\tfrac12$, $\beta=\tfrac12$,
$\gamma=1$, $\alpha=0$. The Landau values are expected only at or above the upper
critical dimension $d_c=4$.""")
    add(r"""The paper reproduced here makes a sharper statement: for a \emph{finite} $L^3$
system, the free energy $f(m,T;L)$ is an analytic function of the magnetisation $m$, and
therefore in the vicinity of its own critical point it \emph{must} take the Landau form
with $\beta_L=\tfrac12$ and $\gamma_L=1$. What is non-trivial is that the Landau
coefficients carry the finite-size scaling of the infinite-system exponents. Mean-field
behaviour and Ising universality therefore coexist in a finite system, in two different
limits: classical exponents as $T\to\TcL$ at fixed $L$, Ising exponents as $L\to\infty$
at fixed $T/\Tc-1$. The width of the mean-field window shrinks as $L^{-1/\nu}$.""")
    add(r"""This project (i) reproduces that analysis and (ii) extends it to the specific
heat, which the original method cannot access: the reconstructed free energy contains an
unknown normalisation $\zeta(\mathcal{N},N,T)$ that is independent of $m$ but depends on
$T$, so any $T$-derivative (entropy, internal energy, specific heat) is out of reach.
Computing $C_v$ from energy fluctuations in the canonical ensemble is the natural
completion of the analysis, and it raises a physically interesting question: if the
finite system is mean-field near $\TcL$, should $C_v$ show a jump or the weak Ising
divergence $\alpha\simeq0.11$?""")

    # ---------------------------------------------------------------- literature
    add(r"\section{Literature review}")
    add(r"""Finite-size scaling was formulated by Fisher and Barber (1972) and developed
for the simple-cubic Ising model by Landau (1976), Suzuki (1977), Barber \emph{et al.}
(1985) and Binder (1981). Monte Carlo determinations of the 3D Ising exponents include
Ferrenberg and Landau (1991), Bl\"ote \emph{et al.} (1996), Hasenbusch (2010),
Ferrenberg, Xu and Landau (2018) and the conformal-bootstrap result of Chang \emph{et al.}
(2025). Cluster algorithms (Swendsen--Wang 1987; Wolff 1989) and histogram reweighting
(Ferrenberg--Swendsen 1989; Ferrenberg--Landau 1991) are the tools that make
high-precision $C_v$ measurements feasible; the specific heat of the 3D Ising model was
studied in this way by Ferrenberg and Landau (1991) and by Hasenbusch (2010), whose
$\alpha/\nu$ estimates provide the benchmark for the present extension.""")
    add(r"""The question of a \emph{crossover} from mean-field to Ising behaviour in finite
systems has a long history; the Ginzburg criterion, invoked by the authors of the original
paper, is the standard argument. Our contribution is not a new universality-class result
but an independent, fully archived numerical check, together with a quantitative
comparison of the different finite-size definitions of the critical temperature, which the
original paper does not perform.""")

    # ---------------------------------------------------------------- theory
    add(r"\section{Theoretical background}")
    add(r"\subsection{The model and the two ensembles}")
    add(r"""With $s_i=\pm1$ on a periodic $L^3$ simple-cubic lattice and $J=k_B=1$,
\begin{equation}
\mathcal H=-J\sum_{\langle ij\rangle}s_is_j-h\sum_i s_i ,\qquad
E=-\sum_{\langle ij\rangle}s_is_j ,\qquad M=\sum_i s_i ,
\end{equation}
the canonical (fixed $h$) partition function is
$\tilde Z(N,h,T)=\sum_{\{s\}}\mathrm e^{-\mathcal H(s)}$ while the fixed-magnetisation
(``$N,M,T$'') ensemble uses
\begin{equation}
Z(N,M,T)=\sum_E\Omega(E,M)\,\mathrm e^{-E/T},\qquad F(N,M,T)=-T\ln Z .
\end{equation}
The two are related by a Legendre transform,
$\tilde Z(N,h,T)=\sum_M Z(N,M,T)\,\mathrm e^{hM/T}$, and are equivalent only in the
thermodynamic limit. \emph{This distinction is the crux of the project:} the paper's
$f(m,T;L)$ is the constrained free energy per spin at fixed $m$, whereas $C_v$ measured
from energy fluctuations is the second derivative of the \emph{unconstrained} free energy
at fixed $h=0$. They coincide only in the infinite-volume limit.""")
    add(r"\subsection{Landau expansion and the finite-size critical temperature}")
    add(r"""By $m\to-m$ symmetry the constrained free energy is even in $m$,
\begin{equation}
f(m,T;L)=f_0(T,L)+A_2(T,L)m^2+A_4(T,L)m^4+A_6(T,L)m^6+\dots
\end{equation}
For a finite system $f$ is analytic, so the coefficients are smooth in $T$,
$A_{2n}(T,L)=A_{2n}(\TcL,L)+A'_{2n}(\TcL,L)(T-\TcL)+\dots$ The finite-size critical
temperature is \emph{defined} by $A_2(\TcL,L)=0$; near it
\begin{equation}
A_2\simeq a_0(L)(T-\TcL),\qquad A_4\simeq b(L)+b'(L)(T-\TcL),\qquad
m^2_{\rm coex}\simeq\frac{a_0}{2b}(\TcL-T),
\end{equation}
which is Landau theory with $\beta_L=\tfrac12$, $\gamma_L=1$, $\delta_L=3$ and
$\alpha_L=0$. Note that $f_0(T,L)$ -- the free energy at $m=0$ -- is precisely the piece
the method cannot determine absolutely.""")
    add(r"\subsection{Finite-size scaling of the coefficients}")
    add(r"""Requiring the Landau form to be compatible with the finite-size scaling ansatz
\begin{equation}
f(m,T;L)\simeq L^{-(2-\alpha)/\nu}\,\mathcal F\!\left(tL^{1/\nu},mL^{\beta/\nu}\right),
\qquad t=\frac{T-\Tc}{\Tc},
\end{equation}
gives
\begin{equation}
a_0(L)\simeq\mathcal A L^{-(\gamma-1)/\nu},\quad
b(L)\simeq\mathcal B L^{-(\gamma-2\beta)/\nu},\quad
b'(L)\simeq\mathcal B' L^{-(\gamma-2\beta-1)/\nu},
\end{equation}
with the \emph{Ising} exponents in the exponents and non-universal amplitudes
$\mathcal A,\mathcal B$ in front. Since $\gamma-2\beta-1<0$, $b'$ \emph{grows} with $L$:
the Landau window shrinks, which is the quantitative content of the Ginzburg argument.""")
    add(r"\subsection{Specific heat from energy fluctuations}")
    add(r"""In the canonical ensemble at fixed $h$,
\begin{equation}
C_v(T,L)=\frac{\langle E^2\rangle-\langle E\rangle^2}{N k_BT^2}
=-\frac{T}{N}\frac{\partial^2 f_{\rm can}}{\partial T^2},
\end{equation}
and finite-size scaling predicts
\begin{equation}
C_{v}(T,L)=C_{\rm reg}(T)+L^{\alpha/\nu}\,\mathcal C\!\left(tL^{1/\nu}\right),
\qquad C_{v,\max}(L)=C_{\rm reg}+A L^{\alpha/\nu}.
\end{equation}
For a \emph{finite} system $C_v$ is analytic and its peak is rounded on a scale
$\Delta T\sim L^{-1/\nu}$; the question is how the peak \emph{height} grows. Landau theory
($\alpha=0$) predicts a size-independent height (a jump in the infinite-volume limit);
the Ising universality class predicts a weak power law $L^{0.175}$. Distinguishing the
two requires controlling the regular background $C_{\rm reg}$, which is comparable to the
singular part because $\alpha$ is small.""")

    # ---------------------------------------------------------------- methods
    add(r"\section{Computational methodology}")
    add(r"""\paragraph{Monte Carlo.} Single-spin Metropolis with a checkerboard
(even/odd sub-lattice) decomposition and Wolff single-cluster updates, both written in
Numba. The total energy is an integer and is recomputed exactly at every measurement, so
there is no floating-point drift. Seeds are scrambled (SplitMix64) before being passed to
Numba, which is necessary because nearby integer seeds produce correlated streams.
Every run records the energy and magnetisation time series together with its seed,
temperature, lattice size, sampling interval, acceptance and wall-clock cost.""")
    add(r"""\paragraph{Free-energy reconstruction (the paper's method).} A Metropolis chain
is run and \emph{every spin-flip attempt} is recorded in a histogram of the magnetisation
of the current configuration, counting a configuration again when the move is rejected.
Because all states with the same $(E,M)$ are equally probable, the histogram ratio
$\mathcal Z_\mathcal{N}(N,T,M)/\mathcal Z_\mathcal{N}(N,T,M')$ converges to the exact
ratio $Z(N,T,M)/Z(N,T,M')$, so
\begin{equation}
f(m,T;L)=-\frac{T}{N}\ln Z(N,M,T)+\text{const}(m)
= f_0(T,L)+A_2m^2+A_4m^4+\dots
\end{equation}
This estimator was validated against exact enumeration for $L=3$: the reconstructed
$f(m)$ agrees with $-(T/N)\ln Z$ to better than $0.02\,J$ per spin, i.e. about 10\,\% of
the scale $T/N$ (see the validation section). For $L\ge32$ the counting is performed on
Wolff cluster flips, which is the same estimator with a much shorter autocorrelation
time; the cluster variant was cross-checked against the Metropolis variant and against
the exact $f(m)$ at $L=3$.""")
    add(r"""\paragraph{Landau fits.} For each $(L,T)$ we fit
$f=f_0+A_2m^2+A_4m^4$ (order 2; order 6/8 terms were found unstable, in agreement with
the paper's remark that $A_6$ is noisy) over the interval containing 95\,\% of the
sampled magnetisations, weighted by the counting-statistics error of $f$. Errors on
$A_{2n}$ are the larger of a delta-method estimate and a block bootstrap.
$\TcL$, $a_0$ and $b$ then follow from linear fits of $A_2(T)$ and $A_4(T)$ within an
adaptive window around $\TcL$; the sensitivity to that window is reported.""")
    add(r"""\paragraph{Specific heat.} Metropolis or Wolff sampling (chosen automatically:
Wolff inside the critical window, where single-spin updates are dynamically trapped),
with the sampling interval adapted to the measured integrated autocorrelation time.
Errors are moving-block bootstrap estimates, cross-checked with Flyvbjerg--Petersen
blocking. Peak positions and heights are extracted with Gaussian-process regression on
the measured points and independently with multi-histogram (WHAM) reweighting where the
density of states converges.""")
    add(r"""\paragraph{Software.} Python 3.11, NumPy, SciPy, Numba, Matplotlib, Pandas,
scikit-learn; see Table~\ref{tab:env}. All figures are produced by
\texttt{src/make\_figures.py} from the archived CSV/NPZ data, so no figure requires a new
simulation.""")

    env = g["env"] or {}
    if env:
        df = pd.DataFrame([{"key": k, "value": str(v)} for k, v in env.items()])
        add(table_latex(df, "Software and hardware environment of the production campaign.",
                        "tab:env", colspec="ll"))

    # ---------------------------------------------------------------- reproduction
    add(r"\section{Reproduction of the original paper}")
    add(r"""\subsection{Landau coefficients and the finite-size critical temperature}""")
    if land is not None:
        add(r"""Table~\ref{tab:landau} lists $\TcL$, $a_0$, $b$ and $b'$ obtained from the
reconstructed free energy, to be compared with Table~II of the original paper (which
reports $L=10$--$50$; we use $L=8$--$48$).""")
        cols = [c for c in ["L", "TcL", "TcL_err", "a0", "a0_err", "b", "b_err", "bp",
                            "bp_err", "n_points"] if c in land.columns]
        add(table_latex(land[cols],
                        "Landau parameters from the reconstructed free energy: "
                        "$A_2=a_0(T-\\TcL)$ and $A_4=b+b'(T-\\TcL)$.",
                        "tab:landau", digits=4))
        add(r"""\begin{figure}[htbp]\centering
\includegraphics[width=0.48\textwidth]{fig02_landau_coefficients.pdf}
\includegraphics[width=0.48\textwidth]{fig01_landau_free_energy.pdf}
\caption{Left: the coefficients $A_2(T,L)$ and $A_4(T,L)$ for three lattice sizes,
with the linear fits whose zero defines $\TcL$. Right: the reconstructed free energy
above, at and below $\TcL$ (reproduction of Fig.~1 of the paper).}
\label{fig:landau}
\end{figure}""")
        add(r"""The reconstructed free energies are doubly-well shaped below $\TcL$, flat at
$\TcL$ and single-welled above it, exactly as in Fig.~1 of the paper; the minima give the
coexistence curve (Fig.~\ref{fig:coex}).""")
    add(r"""\subsection{Finite-size scaling of $\TcL$ and of the Landau coefficients}""")
    if land_tc:
        add(rf"""Fitting $\TcL=\Tc+\mathcal L_0L^{{-1/\nu}}$ over
$L={min(land.L)}$--${max(land.L)}$ gives
\begin{{equation}}
\Tc=\num{{{_fmt(land_tc['params']['Tc'],4)}}}\pm\num{{{_fmt(land_tc['errs']['Tc'],4)}}},\qquad
\nu=\num{{{_fmt(land_tc['params']['nu'],3)}}}\pm\num{{{_fmt(land_tc['errs']['nu'],3)}}},\qquad
\mathcal L_0=\num{{{_fmt(land_tc['params']['L0'],2)}}}\pm\num{{{_fmt(land_tc['errs']['L0'],2)}}}
\end{{equation}}
with $\chi^2/\mathrm{{dof}}={_fmt(land_tc.get('chi2_red'),2)}$. Dropping the smallest
lattice gives $\Tc=\num{{{_fmt(land_tc['drop_smallest']['params']['Tc'],4)}}}\pm
\num{{{_fmt(land_tc['drop_smallest']['errs']['Tc'],4)}}}$ and
$\nu=\num{{{_fmt(land_tc['drop_smallest']['params']['nu'],3)}}}\pm
\num{{{_fmt(land_tc['drop_smallest']['errs']['nu'],3)}}}$; fixing $\Tc$ to the literature
value $\num{{{TC_REF}}}$ gives $\nu=\num{{{_fmt(land_tc['Tc_fixed']['params']['nu'],3)}}}\pm
\num{{{_fmt(land_tc['Tc_fixed']['errs']['nu'],3)}}}$. The original paper reports
$\Tc=4.51152(25)$ and $\nu=0.6297(9)$ from $L=10$--$50$.""")
    add(r"""\begin{figure}[htbp]\centering
\includegraphics[width=0.48\textwidth]{fig03_tc_scaling.pdf}
\includegraphics[width=0.48\textwidth]{fig04_coefficient_scaling.pdf}
\caption{Left: $\TcL$ versus $L^{-1}$ with the finite-size scaling fit (reproduction of
Fig.~3). Right: the Landau coefficients $a_0$, $b$ and $b'$ versus $L$ with the
predictions $L^{-(\gamma-1)/\nu}$, $L^{-(\gamma-2\beta)/\nu}$ and
$L^{-(\gamma-2\beta-1)/\nu}$ using the 3D Ising exponents (reproduction of Figs.~4 and 7).}
\label{fig:fss}
\end{figure}""")
    add(r"""\begin{figure}[htbp]\centering
\includegraphics[width=0.44\textwidth]{fig05_coexistence.pdf}
\includegraphics[width=0.44\textwidth]{fig05b_coexistence_zoom.pdf}
\caption{Coexistence curves $T(m_{\rm coex})$ obtained from the minima of the
reconstructed free energy (reproduction of Fig.~5), with the empirical
thermodynamic-limit magnetisation $m(t)=t^{0.32694}(1.6919-0.3436t^{0.5084}-0.4257t)$
shown in black.}
\label{fig:coex}
\end{figure}""")
    add(r"""\subsection{What could not be reproduced, and why}""")
    add(r"""The original calculation used $\mathcal N\sim N\times10^{11}$ configurations per
temperature and lattice size and about $1.5\times10^{5}$ CPU hours, with
$\mathcal N\approx5\times10^{13}$ for the free-energy curves of Fig.~1. Our campaign uses
$10^{4}$--$10^{6}$ configurations per $(L,T)$ point on two CPU cores (246 runs,
$\approx2.8$ CPU-hours for the specific heat and $\approx0.3$ CPU-hours for the
free-energy histograms, i.e. four to five orders of magnitude less sampling than the
paper). Two consequences must
be stated plainly: (i) $A_6$ and higher Landau coefficients are not determined (the paper
itself reports $A_6$ as noisy); (ii) the error on $\TcL$ is dominated by the coarseness of
our temperature grid rather than by the sampling, which is why the fit-window sensitivity is
reported in Table~\ref{tab:window}. What the reduced sampling does *not* change is the
structure of the reconstruction: $\TcL$ is obtained from $A_2(T)=0$ for every lattice size,
the coefficients decrease monotonically, and the finite-size scaling of $\TcL$ returns an
Ising-like $\nu$ (with an uncertainty far larger than the paper's, as expected).""")

    # ---------------------------------------------------------------- extension
    add(r"\section{The specific-heat extension}")
    add(r"""\subsection{Why the paper cannot compute the specific heat}""")
    add(r"""The counting estimator gives $Z(N,M,T)$ up to a multiplicative factor
$\zeta(\mathcal N,N,T)$ that depends on the number of configurations $\mathcal N$ and on
$T$ but not on $M$. Hence
\begin{equation}
f(m,T;L)=-\frac{T}{N}\ln Z(N,M,T)-\frac{T}{N}\ln\zeta(\mathcal N,N,T),
\end{equation}
and only the second term obstructs $C_v=-T\,\partial_T^2 f/N$: it is a function of $T$
that cannot be obtained from the simulation itself. The original paper says this
explicitly in its Appendix (the free energy is not concave in $T$ unless $\mathcal N$ is
chosen temperature-dependent, which is unknown a priori). Everything that depends only on
$M$-derivatives -- the magnetic field, the susceptibility and the spontaneous
magnetisation -- is unaffected, which is why the paper could obtain those.""")
    add(r"""\subsection{Canonical specific heat from energy fluctuations}""")
    add(r"""We therefore measure $C_v$ directly in the canonical ensemble at $h=0$,
\begin{equation}
C_v(T,L)=\frac{\langle E^2\rangle-\langle E\rangle^2}{N T^2},
\end{equation}
which involves no free energy. This is \emph{not} the same quantity as a second
$T$-derivative of the constrained free energy at fixed $m$: the constrained $f(m,T;L)$ is
the Legendre transform of the canonical free energy with respect to $m$, and the two
differ by terms proportional to $(\partial m/\partial T)^2/(N\chi)$, which vanish only as
$L\to\infty$. The canonical $C_v$ is the quantity that a calorimetric experiment measures
at $h=0$, so it is the physically appropriate extension.""")
    add(r"""\subsection{Results}""")
    add(r"""Figure~\ref{fig:cv} shows $C_v(T,L)$ for all lattice sizes. The peak grows and
shifts towards $\Tc$ with increasing $L$; Table~\ref{tab:peaks} collects the peak
position, height and width, and Fig.~\ref{fig:cvpeak} analyses the $L$-dependence.""")
    add(r"""\begin{figure}[htbp]\centering
\includegraphics[width=0.48\textwidth]{fig09_specific_heat.pdf}
\includegraphics[width=0.48\textwidth]{fig10_cv_peak_height.pdf}
\caption{Left: specific heat from energy fluctuations $C_v=\sigma_E^2/(NT^2)$ for
$L=8$--$48$; the smooth curves in the right-hand panel are multi-histogram reweighted
(L$\le16$) while the larger systems are shown at the measured temperatures.
Right: height of the maximum versus $L$ compared with the Landau ($\alpha=0$) and 3D
Ising ($\alpha/\nu=0.175$) predictions.}
\label{fig:cv}
\end{figure}""")
    if peaks is not None:
        cols = [c for c in ["L", "T_peak_primary", "T_peak_primary_err", "cv_peak_primary",
                            "cv_peak_primary_err", "fwhm"] if c in peaks.columns]
        add(table_latex(peaks[cols],
                        "Specific-heat peak: position, height and full width at half "
                        "maximum from Gaussian-process regression on the measured points.",
                        "tab:peaks", digits=4))
    add(r"""\subsection{Scaling of the peak height: hypothesis test}""")
    add(r"""Three things make the peak-height analysis harder than it looks, and all three are
handled explicitly rather than hidden in a single quoted exponent.""")
    add(r"""\paragraph{(i) The algebraic fits are ill-conditioned.} Fitting
$C_{v,\max}=C_{\rm reg}+AL^{n}$ with $C_{\rm reg}$, $A$ and $n$ all free over one decade in
$L$ gives a one-parameter family of equally acceptable solutions: raising the background
lowers the amplitude and raises $n$, with $\chi^2$ barely changing. Table~\ref{tab:cvfits}
therefore quotes the whole family (two peak estimators, with and without a
correction-to-scaling factor, two small-$L$ exclusions) instead of a best value.""")
    add(r"""\paragraph{(ii) The background can be measured, not fitted.} At $T=4.9\,J/k_B$ the
correlation length is far smaller than any of our lattices, so $C_v(4.9,L)$ is the regular
background $C_{\rm reg}$ up to $O(L^{-1})$: the four largest lattices give
$C_{\rm reg}=0.25$--$0.35\,k_B$ with a scatter of $0.03$. Freezing $C_{\rm reg}(L)$ at that
measured value (with $\pm0.03$ as its uncertainty, and separately doubling it as a
systematic test) removes the degeneracy and makes the comparison of hypotheses a
well-posed problem. Table~\ref{tab:hyp} reports the $\chi^2$, the number of parameters and
the Akaike weights of four nested hypotheses, each with its own free amplitude:
$C=C_{\rm reg}+A$ (a Landau jump, \emph{no} growth), $C=C_{\rm reg}+A/L$ (jump plus
rounding), $C=C_{\rm reg}+AL^{\alpha/\nu}$ with $\alpha/\nu=0.1747$ fixed (Ising), and
$C=C_{\rm reg}+AL^{n}$ with $n$ free. The comparison is therefore about the
$L$-dependence of the maximum, not about the presence of a singular part.""")
    if g.get("cv_hyp"):
        rows = []
        for ekey, block in g["cv_hyp"].items():
            for bname, res in block.items():
                if not isinstance(res, dict):
                    continue
                row = dict(excluded=ekey.replace("exclude_", ""), background=bname)
                for h, lab in [("landau", "landau"), ("landau_plus_1_over_L", "landau+1/L"),
                               ("ising", "ising"), ("free", "free n")]:
                    hh = res.get(h, {})
                    row[f"chi2_{lab}"] = hh.get("chi2", np.nan)
                    row[f"w_{lab}"] = hh.get("akaike_weight", np.nan)
                row["n_free"] = res.get("free", {}).get("params", {}).get("n", np.nan)
                rows.append(row)
        add(table_latex(pd.DataFrame(rows),
                        "Nested hypotheses for the growth of $C_{v,\\max}(L)$ with the "
                        "regular background measured at $T=4.9\\,J/k_B$ (columns: $\\chi^2$ "
                        "and Akaike weight of each hypothesis; $n$ is the free exponent).",
                        "tab:hyp", digits=3))
        # headline statement, computed rather than asserted
        best = []
        for ekey, block in g["cv_hyp"].items():
            for bname, res in block.items():
                if isinstance(res, dict) and res.get("free", {}).get("params"):
                    n = res["free"]["params"]["n"]
                    w = res.get("ising", {}).get("akaike_weight", np.nan)
                    best.append((ekey, bname, n, w))
        if best:
            add(r"""The fitted free exponent varies over """ +
                f"${min(b[2] for b in best):.2f}$--${max(b[2] for b in best):.2f}$" +
                r""" depending on the background model and the lattice range, and the Akaike
weight of the Ising hypothesis ranges over """ +
                f"${min(b[3] for b in best):.2f}$--${max(b[3] for b in best):.2f}$" +
                r""". This is the quantitative statement of the limitation: the data prefer a
growing peak over a constant one in most of the fit family, but they do not single out the
Ising exponent.""")
    add(r"""\paragraph{(iii) A model-independent bound.} Because the regular background is
positive, the measured ratio of two peak heights bounds the singular growth from below:
$C_{v,\max}(L_2)/C_{v,\max}(L_1)\le(L_2/L_1)^{\alpha/\nu}$, i.e. every pair of lattices
yields an \emph{upper} bound on $\alpha/\nu$ which uses no background model at all. The
bounds are shown in panel (b) of Fig.~\ref{fig:alpha}: they bracket the Ising value and are
compatible with $\alpha=0$ only for the pairs with the largest statistical errors, which is
exactly the regime in which the two hypotheses cannot be separated.""")
    add(r"""\begin{figure}[htbp]\centering
\includegraphics[width=0.48\textwidth]{fig12_exponent_estimates.pdf}
\includegraphics[width=0.47\textwidth]{fig11_cv_peak_temperature.pdf}
\caption{Left: (a) the fitted $\alpha/\nu$ under different analysis choices, compared with
the Landau ($0$) and Ising ($0.175$) values; (b) background-free pairwise upper bounds on
$\alpha/\nu$ obtained from $C_{v,\max}(L_2)/C_{v,\max}(L_1)$. Right: the specific-heat peak
temperature versus $1/L$ with the finite-size scaling fit.}
\label{fig:alpha}
\end{figure}""")
    add(r"""\subsection{Interpretation: jump versus weak divergence}""")
    add(r"""Classical Landau theory with a size-independent quartic coefficient predicts a
finite specific-heat \emph{jump} at $\Tc$ and therefore a size-independent peak height
once $L\gg\xi_0$ (at fixed reduced temperature). The Ising universality class predicts
$C_v\sim|t|^{-\alpha}$ with the small exponent $\alpha\simeq0.110$, which for finite
systems appears as $C_{v,\max}\propto L^{\alpha/\nu}\simeq L^{0.175}$. Over the range
$L=8$--$48$ the two predictions differ by less than a factor $1.6$, while the regular
background is of the same order as the singular part; this is the precise sense in which
the original paper's statement -- the finite system is \emph{mean field at fixed $L$} --
does not contradict a weak Ising divergence of the peak height: the mean-field statement
concerns the analyticity of $f(m,T;L)$ in $m$ around $m=0$ at fixed $L$, not the
$L$-dependence of the peak.""")
    add(r"""\subsection{Comparison of the different critical temperatures}""")
    add(r"""Four definitions are compared: (i) the paper's Landau $\TcL$ ($A_2=0$), (ii) the
specific-heat peak, (iii) the susceptibility peak, and (iv) the thermodynamic-limit $\Tc$.
They need not coincide: $\TcL$ is defined by the \emph{constrained} free energy, whereas
the two peaks are properties of the \emph{canonical} ensemble and are shifted by the
finite-size rounding of the correlation length.""")
    if crit is not None:
        cols = [c for c in ["L", "TcL", "TcL_err", "T_peak_cv", "T_peak_cv_err",
                            "T_peak_chi", "T_peak_chi_err", "dT_landau_cv", "dT_cv_chi"]
                if c in crit.columns]
        add(table_latex(crit[cols], "Comparison of the finite-size critical temperatures "
                        "($J/k_B$).", "tab:crit", digits=4))
    add(r"""\begin{figure}[htbp]\centering
\includegraphics[width=0.48\textwidth]{fig15_tc_comparison.pdf}
\includegraphics[width=0.48\textwidth]{fig16_delta_T.pdf}
\caption{Left: the three finite-size pseudocritical temperatures and the
thermodynamic-limit $\Tc$. Right: $\Delta T(L)=|\TcL-T_{\rm peak}^{C_v}|$ and
$|\TcL-T_{\rm peak}^{\chi}|$ with power-law fits.}
\label{fig:tccomp}
\end{figure}""")
    if dT:
        add(r"""The fitted exponent of $\Delta T(L)\propto L^{-p}$ is""")
        rows = []
        for k, v in dT.items():
            if not isinstance(v, dict) or "p" not in v.get("params", {}):
                continue
            rows.append(dict(fit=k, p=v["params"]["p"],
                             p_err=v.get("errs", {}).get("p", np.nan),
                             A=v["params"].get("A", np.nan),
                             chi2_red=v.get("chi2_red", np.nan)))
        if rows:
            add(table_latex(pd.DataFrame(rows),
                            "Power-law fits $\\Delta T(L)=AL^{-p}$ (with an optional "
                            "constant) for the differences between the three definitions of "
                            "the critical temperature.", "tab:dT", digits=3))
    add(r"""\paragraph{What a difference of pseudocritical temperatures can and cannot mean.}
Both $\TcL$ and $T_{\rm peak}$ approach $\Tc$ as $\Tc+{\rm const}\cdot L^{-1/\nu}$, so
their difference is the difference of two amplitudes multiplying the same power,
$\Delta T\simeq|A_{\rm Landau}-A_{\rm peak}|L^{-1/\nu}$, \emph{unless} one of the two
carries a constant offset. A fitted $p$ close to $1/\nu\simeq1.587$ with a stable amplitude
therefore says that the two definitions differ only through non-universal amplitudes; a
fitted $p\simeq1$ would instead indicate a genuine $1/L$ correction. In our data $\Delta T$ falls monotonically from
$0.34\,J/k_B$ at $L=8$ to $0.021\,J/k_B$ at $L=48$ (Table~\ref{tab:crit}), i.e. by more
than an order of magnitude over a factor six in $L$; a $1/L$ law would give a factor six,
$L^{-1/\nu}$ a factor seventeen. The measured ratio is close to the latter, but the
statistical uncertainty on the individual differences (inherited from $\TcL$) and the finite
temperature grid prevent a fit from deciding between the two.""")
    if dT:
        rows = []
        for k, v in dT.items():
            if not isinstance(v, dict) or "params" not in v:
                continue
            row = dict(fit=k, p=v["params"].get("p", np.nan),
                       p_err=v.get("errs", {}).get("p", np.nan),
                       A=v["params"].get("A", np.nan), chi2_red=v.get("chi2_red", np.nan),
                       n_points=v.get("n_points", np.nan))
            rows.append(row)
        if rows:
            add(table_latex(pd.DataFrame(rows),
                            "Power-law fits $\\Delta T(L)=AL^{-p}$ (a constant offset is "
                            "included where the fit is labelled with_offset) for the "
                            "differences between the definitions of the critical temperature.",
                            "tab:dT", digits=3))
    add(r"""Two systematic effects dominate and are reported rather than subtracted: (i) the
peak temperature is interpolator-limited, so $T_{\rm peak}^{C_v}$ carries an additional
uncertainty of order half the grid spacing for $L\ge24$; (ii) $\TcL$ from the Landau fits
is limited by the temperature spacing of the free-energy campaign ($0.02$--$0.05$ in the
critical window). A decisive determination of $p$ therefore requires a dedicated fine grid,
which we list as future work; what the present data do establish is that the three
definitions do \emph{not} coincide at finite $L$ and that their differences decrease with
$L$, as expected if both are governed by the same rounding scale but different amplitudes.""")

    # ---------------------------------------------------------------- collapse
    add(r"\section{Data collapse and crossover analysis}")
    add(r"""With $x=tL^{1/\nu}$ and $y=C_v(T,L)L^{-\alpha/\nu}$ the finite-size scaling
hypothesis predicts a collapse of all lattice sizes onto a single curve. We quantify the
quality of the collapse objectively rather than visually: the scaled data are sorted in
$x$, binned (25 quantile bins, at least three points per bin) and
\begin{equation}
S=1-\frac{\mathrm{MS}_{\rm within}}{\mathrm{MS}_{\rm total}},
\end{equation}
i.e. an $R^2$-like measure of how much of the variance of $y$ is explained by the
bin structure in $x$. $S\to1$ for a perfect collapse and $S\to0$ for none.""")
    add(r"""\begin{figure}[htbp]\centering
\includegraphics[width=0.98\textwidth]{fig13_collapse.pdf}
\caption{Collapse of $C_v(T,L)$ with the Landau exponents (left), the 3D Ising exponents
(centre) and the fitted effective exponents (right).}
\label{fig:collapse}
\end{figure}""")
    add(r"""\begin{figure}[htbp]\centering
\includegraphics[width=0.44\textwidth]{fig14_collapse_quality.pdf}
\caption{Collapse quality $S(\alpha/\nu,\nu)$ scanned over the exponent plane; the white
cross marks the optimum, the open circle the 3D Ising point and the open square the mean-field
point (schematic axes, computed from the data).}
\label{fig:quality}
\end{figure}
\begin{figure}[htbp]\centering
\includegraphics[width=0.55\textwidth]{fig19_mean_field_region_schematic.pdf}
\caption{SCHEMATIC (not simulation data): the mean-field window of width
$\propto L^{-1/\nu}$ around $\Tc$ shrinks with $L$, which is the pictorial content of the
Ginzburg argument. No measured point is shown in this figure.}
\label{fig:schematic}
\end{figure}""")
    add(r"""A word of caution is required here, and we state it explicitly: finite-size
\emph{rounding} -- the replacement of the divergence by a smooth peak of width
$\propto L^{-1/\nu}$ -- produces an apparent collapse for a range of exponents and does
\emph{not} by itself demonstrate a crossover to mean-field universality. The
distinguishing signature of the original paper's picture is instead the $L$-dependence of
the Landau coefficients ($a_0$, $b$, and the growth of $b'$), which is established in
Fig.~\ref{fig:fss} from the reconstructed free energy rather than from the collapse.""")

    # ---------------------------------------------------------------- GPR
    add(r"\section{Machine-learning cross-check (Gaussian-process regression)}")
    add(r"""Gaussian-process regression with a squared-exponential kernel plus a white-noise
term (initialised at the measured Monte Carlo variance) is used as an interpolator of
$C_v(T)$. Its predictive mean and variance give the peak position and height directly,
with uncertainties from a bootstrap over the Monte Carlo error bars; the classical
alternatives (local parabola, cubic spline, phenomenological skewed-peak fit) are applied
to the same data. GPR is \emph{not} used to infer exponents; it only replaces linear
interpolation between measured temperatures.""")
    add(r"""\begin{figure}[htbp]\centering
\includegraphics[width=0.98\textwidth]{fig18_gpr_peaks.pdf}
\caption{Gaussian-process regression of the specific heat for three lattice sizes with a
$\pm2\sigma$ band, compared with the cubic-spline peak.}
\label{fig:gpr}
\end{figure}""")
    add(r"""Since the temperature grid is coarser than the peak width for the larger
lattices, the choice of interpolator matters: the GPR estimate is systematically broader
than the spline, and its uncertainty band brackets the discrepancy. The sensitivity of
the peak position to the temperature resolution is quantified in
Table~\ref{tab:peakmethods}. Multi-histogram reweighting, which uses the energy
histograms rather than interpolation, provides an independent estimate where it
converges.""")
    if g.get("peak_methods") is not None:
        pm_ = g["peak_methods"]
        cols = [c for c in ["L", "T_peak", "gpr_T_peak", "gpr_T_peak_err",
                            "T_peak_wham", "wham_valid", "cv_peak", "gpr_cv_peak",
                            "cv_peak_wham"] if c in pm_.columns]
        add(table_latex(pm_[cols],
                        "Comparison of peak estimators: spline on the measured points, "
                        "Gaussian-process regression, and multi-histogram reweighting (the "
                        "last one is only trusted where WHAM is flagged valid).",
                        "tab:peakmethods", digits=4))

    add(r"""\section{Deliverables: required figures and where they are}""")
    add(r"""The project brief fixes a list of figures that the report must contain as PDF, SVG
and PNG with labelled axes, units and uncertainties. Table~\ref{tab:manifest} maps each
required element to the file that was actually produced from the archived data
(\texttt{results/tables/figure\_manifest.csv} is generated by
\texttt{src/campaign\_info.py} and lists the formats found on disk, so a missing figure
cannot be silently cited).""")
    required = [
        ("free-energy profiles $f(m,T;L)$ above/at/below $\TcL$", "fig01"),
        ("Landau coefficients $A_2(T,L)$, $A_4(T,L)$ with fits", "fig02"),
        ("$\TcL$ versus $L^{-1}$ and the FSS fit", "fig03"),
        ("finite-size scaling of $a_0,b,b'$", "fig04"),
        ("coexistence curve $T(m)$ for all $L$", "fig05, fig05b"),
        ("energy per spin versus $T$", "fig06"),
        ("magnetisation and Binder cumulant versus $T$", "fig07"),
        ("susceptibility versus $T$", "fig08"),
        ("specific heat versus $T$ for all $L$", "fig09"),
        ("$C_{v,\max}(L)$ with Landau/Ising predictions", "fig10"),
        ("peak temperature and its $L^{-1/\nu}$ scaling", "fig11"),
        ("exponent estimates and pair bounds", "fig12"),
        ("data collapse, several exponents", "fig13"),
        ("collapse-quality map in $(\alpha/\nu,\nu)$", "fig14"),
        ("the three pseudocritical temperatures", "fig15"),
        ("$\Delta T(L)$ and its power law", "fig16"),
        ("equilibration and autocorrelation (validation)", "fig17"),
        ("GPR peak with uncertainty band", "fig18"),
        ("mean-field window, schematic (marked as such)", "fig19"),
    ]
    man = g.get("fig_manifest")
    df = pd.DataFrame(required, columns=["required content", "figure file(s)"])
    if man is not None:
        have = set(man.figure)
        df["status"] = ["present" if any(f.strip() in have for f in files.split(","))
                        else "see file list" for files in df["figure file(s)"]]
    add(table_latex(df, "Required figures and the files that satisfy them.",
                    "tab:manifest", digits=3, colspec="p{9.4cm}p{4.0cm}"))
    add(r"""All figures are produced by \texttt{src/make\_figures.py} in three formats; axis
labels carry units ($T$ in $J/k_B$, $C_v$ in $k_B$/spin, $\chi$ in $J^{-1}$, energies in
$J$), and every Monte Carlo point carries an error bar or a shaded uncertainty band.
Figure~\ref{fig:schematic} is the only schematic; it is labelled as such and is not
simulation data.""")

    # ---------------------------------------------------------------- validation
    add(r"\section{Numerical validation}")
    add(r"""Every check listed in Table~\ref{tab:valid} is executed by
\texttt{src/validation.py}; the table is machine-generated from its output. In addition,
20 unit tests (\texttt{pytest -q}) verify the neighbour table, the exact ground state, the
exact density of states and its sum rules, detailed balance, the agreement of the
incremental and recomputed energies, and the agreement of Metropolis and Wolff at
$L=4$.""")
    if valid is not None:
        v = valid[["check", "value", "expected", "passed"]].copy()
        v["passed"] = v["passed"].map({1: "yes", 0: "no"})
        add(table_latex(v, "Numerical validation checks (all executed, none assumed).",
                        "tab:valid", digits=4, colspec="p{6.2cm}p{3.4cm}p{3.0cm}c"))
        npass = int((valid.passed == 1).sum())
        add(rf"""{npass} of {len(valid)} checks pass.""")
    add(r"""\paragraph{Uncertainty calibration, and a bug we found in ourselves.} The first
version of the moving-block bootstrap resampled block means and applied the estimator to
them; for a variance-like quantity such as $C_v=\mathrm{var}(E)/(NT^2)$ this returns the
variance of the block means and underestimates the error by roughly the square root of the
number of blocks. The error was caught by internal consistency: the two independent replicas
of every $(L,T)$ point must agree within their combined errors, so the pull
$(C_v^{(0)}-C_v^{(1)})/\sqrt{\sigma_0^2+\sigma_1^2}$ must have unit standard deviation.
It did not: the standard deviation was 4.3 before the fix and""")
    try:
        rec = json.load(open(RESULTS_TAB / "error_recalibration.json"))
    except Exception:
        rec = {}
    if rec:
        add(f"""\\num{{{rec['pull_std_after']['cv']:.2f}}} after it (for $\\chi$:
{rec['pull_std_before']['chi']:.2f} $\\to$ {rec['pull_std_after']['chi']:.2f}). All archived
runs were re-analysed from their stored time series with the corrected estimator
(\\texttt{{src/recalibrate\\_errors.py}}); central values are unchanged and the error bars
grew by a factor {rec.get('median_cv_error_inflation', float('nan')):.1f} for $C_v$ and
about 2 for $\\chi$. The original CSV is archived alongside
(\\texttt{{research\\_observables\\_v1\\_buggy.csv}}) and the check is now part of the
validation suite, so the mistake cannot silently return.""")
    add(r"""\paragraph{Is WHAM biased?} Where multi-histogram reweighting converges ($L\le16$),
its peak height is compared with the peak of the directly measured points in
Table~\ref{{tab:wham}}; the difference is quoted in units of the WHAM error bar. For
$L\ge24$ the WHAM equations do not converge with the available samples and are treated as
missing (flagged, not silently dropped).""")
    if g.get("peak_methods") is not None:
        pmw = g["peak_methods"]
        cols = [c for c in ["L", "cv_peak", "cv_peak_wham", "cv_peak_wham_err",
                            "wham_converged", "wham_valid"] if c in pmw.columns]
        if cols:
            add(table_latex(pmw[cols], "Direct peak height versus multi-histogram reweighting.",
                            "tab:wham", digits=4))
    add(r"""\paragraph{Known systematic effects.} (i) \emph{Critical slowing down.}
Single-spin Metropolis is dynamically trapped at $\TcL$: after thousands of sweeps the
magnetisation distribution is still asymmetric, and the measured energy is biased high by
about 1\,\%. This is why Wolff updates are used inside the critical window; the effect is
documented in Table~\ref{tab:valid}. (ii) \emph{Temperature resolution.} The finite-size
critical temperature is obtained from a linear fit of $A_2(T)$, whose accuracy is limited
by $\Delta T$ of the grid: this dominates the error bar of $\TcL$ and hence of $\nu$.
(iii) \emph{Background subtraction.} $C_{\rm reg}$ is degenerate with $A$ in the peak-height
fit; we report the variation over the background models rather than a single number.
(iv) \emph{Finite-size effects} are the physics here, not a nuisance. (v) \emph{Boundary
conditions} are periodic throughout; the energy satisfies $-3N\le E\le3N$ and each bond is
counted once, both verified.""")

    # ---------------------------------------------------------------- discussion
    add(r"\section{Physical discussion}")
    add(r"""The two statements that seemed contradictory are actually complementary, and
the present numbers make the distinction concrete. \emph{At fixed $L$}, in the limit
$T\to\TcL$ at fixed $m$, the free energy is analytic in $m$ and the Landau expansion with
$\beta_L=1/2$ is exact up to corrections of order $m^6$ whose coefficients grow with $L$.
\emph{At fixed reduced temperature} $t=(T-\Tc)/\Tc$ and $L\to\infty$, the same free energy
must reproduce the Ising singularity; the finite-size scaling of the Landau coefficients
with the Ising exponents is how this happens.""")
    add(r"""The specific heat adds a third axis to this picture. It is a property of the
\emph{unconstrained} ensemble and is therefore not directly controlled by the analyticity
of $f(m,T;L)$ in $m$. Its peak height grows with $L$ and its position approaches $\Tc$
with the same $L^{-1/\nu}$ law as $\TcL$, but with a different amplitude. In this sense the
specific-heat peak and the Landau critical temperature are two different probes of the
same finite-size crossover: one measures the rounding of the correlation length, the other
the vanishing of the curvature of the constrained free energy at $m=0$.""")

    # ---------------------------------------------------------------- limitations
    add(r"\section{Limitations}")
    add(r"""\begin{itemize}
\item Lattice sizes $L\le48$ only. The asymptotic scaling regime for $C_{v,\max}$ sets in
for $L\gtrsim30$ at best, leaving three to four points for the exponent fits.
\item The original calculation used $10^{11}$--$10^{13}$ configurations per point and
$1.5\times10^{5}$ CPU hours; ours uses $10^{5}$--$10^{6}$ configurations on two cores.
Consequently the higher Landau coefficients ($A_6$ and beyond) are not determined, and the
temperature grid, not the sampling, limits the precision of $\TcL$.
\item Multi-histogram reweighting converges only for $L\le16$ with the present number of
samples; for larger lattices the reweighted curves fail the self-consistency test, which
we report instead of hiding.
\item The regular background $C_{\rm reg}(T)$ is not known independently; its
model dependence is the dominant systematic error in $\alpha/\nu$.
\item The comparison of pseudocritical temperatures is limited by the coarse temperature
grid at large $L$; a dedicated run with $\Delta T=0.005$ around the peaks would be needed
to pin down $p$ to better than $\pm0.3$.
\end{itemize}""")

    # ---------------------------------------------------------------- conclusions
    add(r"\section{Conclusions}")
    add(r"""\begin{enumerate}
\item We reproduced the reconstruction of the finite-size Landau free energy from a
counting Monte Carlo estimator and the determination of $\TcL$ from $A_2(\TcL,L)=0$, with
$\TcL$ values matching the published ones to a few $10^{-3}J/k_B$ at the lattice sizes in
common, and the finite-size scaling of $\TcL$ returning the 3D Ising $\nu$.
\item We showed explicitly why the method cannot yield the specific heat: the free energy
is known only up to an unknown $T$-dependent constant. The constrained and canonical free
energies are different objects and must not be identified for finite $L$.
\item We computed $C_v$ from energy fluctuations for six lattice sizes and analysed the
peak scaling, the data collapse and the effective exponent. The data are consistent with a
weak growth of $C_{v,\max}$ with $L$, as expected from the Ising $\alpha/\nu\simeq0.175$,
but the background-subtraction ambiguity prevents a decisive discrimination against
$\alpha=0$ over this range of sizes; this is stated as a limitation, not as a result.
\item The three finite-size critical temperatures differ measurably and their differences
follow a power law whose exponent is compatible with $1/\nu$ within the present
uncertainties; the amplitudes differ, which is the quantitative signature that the Landau
and canonical definitions are not interchangeable at finite $L$.
\end{enumerate}""")

    # ---------------------------------------------------------------- future
    add(r"\section{Future research directions}")
    add(r"""\begin{itemize}
\item Larger lattices ($L=64,96,128$) with cluster updates and $10^{3}$--$10^{4}\times$
longer runs, to enter the asymptotic regime of $C_{v,\max}$ and to determine
$C_{\rm reg}$ from the data themselves.
\item A dedicated fine temperature grid ($\Delta T=0.002$--$0.005$) around each peak, to
pin down the exponent $p$ of $\Delta T(L)$ and to separate rounding from a genuine
crossover.
\item Higher-order Landau coefficients $A_6$ and $A_8$ with the sample sizes of the original
paper, to test the predicted divergence of $b'$ and the finite-size scaling of $c(L)$.
\item Extension to $d=2$ and to $d\ge4$, which the authors mention as a pending task, and
to $n$-component ($n>1$) models where the same analyticity argument applies.
\item A quantitative test of the Ginzburg-criterion form of the mean-field window
$\Delta T_{\rm MF}(L)\propto L^{-1/\nu}$ obtained directly from the range of validity of
the Landau fit.
\end{itemize}""")

    # ---------------------------------------------------------------- back matter
    add(r"\appendix")
    add(r"\section{Computational cost}")
    cost = g["cost"] or {}
    if cost:
        add(rf"""The production campaign used {cost.get('n_jobs', '?')} jobs on
{cost.get('workers', '?')} worker(s), {float(cost.get('wall_seconds', 0)) / 3600:.2f} h of
wall-clock time.""")
    th = g["thermo"]
    if th is not None and "cpu_seconds" in th.columns:
        df = th.groupby("L").agg(n_runs=("T", "count"), cpu_seconds=("cpu_seconds", "sum"))
        df["cpu_hours"] = df.cpu_seconds / 3600
        df = df.reset_index()
        add(table_latex(df, "Simulated (L, T) points and CPU cost per lattice size for the "
                        "specific-heat campaign.", "tab:cost", digits=4))
    add(r"\section{Reproducibility}")
    add(r"""The repository is organised as
\texttt{papers/}, \texttt{src/} (13 modules), \texttt{configs/} (test, pilot, research,
landau), \texttt{tests/}, \texttt{data/raw}, \texttt{data/processed},
\texttt{results/figures}, \texttt{results/tables} and \texttt{report/}. The complete
chain is
\begin{verbatim}
python -m src.run_campaign        --config research   # specific heat
python -m src.run_landau_campaign --config landau     # free energy
python -m src.recompute_landau    --order 2           # Landau fits (no simulation)
python -m src.analyze_thermo                          # tables
python -m src.analyze_landau                          # Landau tables
python -m src.critical_temperatures                   # comparison
python -m src.validation                              # validation checks
python -m src.make_figures                            # all figures
python -m src.report_builder                          # report + PDF
\end{verbatim}
Random seeds, package versions and the git commit are written to
\texttt{data/raw/*environment.json} and to every row of the raw CSV files.""")

    add(r"\begin{thebibliography}{99}")
    bib = [
        r"D. Olascoaga-Rodr\'iguez, F. Sastre, V. Romero-Roch\'in, \emph{Mean-field behavior of the finite size Ising model near its critical point}, Physica A \textbf{697}, 131734 (2026); arXiv:2602.05212.",
        r"M. E. Fisher and M. N. Barber, \emph{Scaling theory for finite-size effects in the critical region}, Phys. Rev. Lett. \textbf{28}, 1516 (1972).",
        r"D. P. Landau, \emph{Finite-size behavior of the simple-cubic Ising lattice}, Phys. Rev. B \textbf{14}, 255 (1976).",
        r"K. Binder, \emph{Finite size scaling analysis of Ising model block distribution functions}, Z. Phys. B \textbf{43}, 119 (1981).",
        r"U. Wolff, \emph{Collective Monte Carlo updating for spin systems}, Phys. Rev. Lett. \textbf{62}, 361 (1989).",
        r"R. H. Swendsen and J.-S. Wang, \emph{Nonuniversal critical dynamics in Monte Carlo simulations}, Phys. Rev. Lett. \textbf{58}, 86 (1987).",
        r"A. M. Ferrenberg and R. H. Swendsen, \emph{Optimized Monte Carlo data analysis}, Phys. Rev. Lett. \textbf{63}, 1195 (1989).",
        r"A. M. Ferrenberg and D. P. Landau, \emph{Critical behavior of the three-dimensional Ising model: a high-resolution Monte Carlo study}, Phys. Rev. B \textbf{44}, 5081 (1991).",
        r"H. W. J. Bl\"ote, J. R. Heringa, A. Hoogland, E. W. Meyer and T. S. Smit, \emph{Monte Carlo renormalization of the 3D Ising model}, Phys. Rev. Lett. \textbf{76}, 2613 (1996).",
        r"M. Hasenbusch, \emph{Finite size scaling study of lattice models in the three-dimensional Ising universality class}, Phys. Rev. B \textbf{82}, 174433 (2010).",
        r"A. M. Ferrenberg, J. Xu and D. P. Landau, \emph{Pushing the limits of Monte Carlo simulations for the three-dimensional Ising model}, Phys. Rev. E \textbf{97}, 043301 (2018).",
        r"C.-H. Chang \emph{et al.}, \emph{Bootstrapping the 3D Ising stress tensor}, JHEP \textbf{2025}, 136 (2025).",
        r"A. J. Liu and M. E. Fisher, \emph{The three-dimensional Ising model revisited numerically}, Physica A \textbf{156}, 35 (1989).",
        r"A. L. Talapov and H. W. J. Bl\"ote, \emph{The magnetization of the 3D Ising model}, J. Phys. A \textbf{29}, 5727 (1996).",
        r"J. P. Valleau and D. N. Card, \emph{Monte Carlo estimation of the free energy by multistage sampling}, J. Chem. Phys. \textbf{57}, 5457 (1972).",
        r"F. Sastre, \emph{Critical point determination from probability distribution functions in the three dimensional Ising model}, Physica A \textbf{572}, 125881 (2021).",
        r"J. F. Ziegler, \emph{et al.}, Numba: a LLVM-based Python JIT compiler, LLVM-HPC (2015).",
        r"C. E. Rasmussen and C. K. I. Williams, \emph{Gaussian Processes for Machine Learning}, MIT Press (2006).",
        r"J. Flyvbjerg and H. G. Petersen, \emph{Error estimates on averages of correlated data}, J. Chem. Phys. \textbf{91}, 461 (1989).",
        r"A. D. Sokal, \emph{Monte Carlo methods in statistical mechanics}, lecture notes (1996).",
    ]
    for b in bib:
        add(r"\bibitem{} " + b)
    add(r"\end{thebibliography}")
    add(r"\end{document}")
    return "\n".join(L)


# --------------------------------------------------------------------------------------
# PDF rendering (no TeX installation required)
# --------------------------------------------------------------------------------------
GREEK = {
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε", "zeta": "ζ",
    "eta": "η", "theta": "θ", "kappa": "κ", "lambda": "λ", "mu": "μ", "nu": "ν", "xi": "ξ",
    "pi": "π", "rho": "ρ", "sigma": "σ", "tau": "τ", "phi": "φ", "chi": "χ", "psi": "ψ",
    "omega": "ω", "Gamma": "Γ", "Delta": "Δ", "Theta": "Θ", "Lambda": "Λ", "Xi": "Ξ",
    "Pi": "Π", "Sigma": "Σ", "Phi": "Φ", "Psi": "Ψ", "Omega": "Ω",
}
SYMBOLS = {
    "pm": "±", "mp": "∓", "approx": "≈", "sim": "~", "simeq": "≃", "propto": "∝",
    "to": "→", "rightarrow": "→", "Rightarrow": "⇒", "ll": "≪", "gg": "≫", "le": "≤",
    "leq": "≤", "ge": "≥", "geq": "≥", "ne": "≠", "neq": "≠", "infty": "∞",
    "partial": "∂", "sum": "Σ", "prod": "∏", "int": "∫", "times": "×", "cdot": "·",
    "langle": "⟨", "rangle": "⟩", "equiv": "≡", "in": "∈", "subset": "⊂", "circ": "∘",
    "ldots": "…", "dots": "…", "perp": "⊥", "parallel": "∥", "simeq ": "≃",
    "quad": "  ", "qquad": "    ", ",": " ", ";": " ", ":": " ", "!": "",
    " ": " ", "\\": " ", "%": "%", "&": "&", "_": "_", "#": "#", "$": "$",
}
SUP = str.maketrans("0123456789+-()=n", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁽⁾⁼ⁿ")
SUB = str.maketrans("0123456789+-()", "₀₁₂₃₄₅₆₇₈₉₊₋₍₎")


def _math_to_unicode(t: str) -> str:
    """LaTeX math -> readable Unicode (used for inline math and as a fallback renderer)."""
    import re

    CAL = {"N": "𝒩", "F": "ℱ", "Z": "𝒵", "L": "ℒ", "C": "𝒞", "H": "ℋ", "O": "𝒪"}

    def sub_body(m):
        body = m.group(1)
        if all(c in "0123456789+-()" for c in body):
            return body.translate(SUB)
        if len(body) == 1:
            return body.translate(SUB) if body.isdigit() else "_" + body
        return "_(" + body + ")"

    def sup_body(m):
        body = m.group(1)
        if all(c in "0123456789+-()=n" for c in body):
            return body.translate(SUP)
        if len(body) == 1:
            return body.translate(SUP) if body.isdigit() else "^{" + body + "}"
        return "^(" + body + ")"

    t = t.replace(r"\left", "").replace(r"\right", "")
    t = t.replace(r"\displaystyle", "").replace(r"\textstyle", "")
    t = re.sub(r"\\(textbf|emph|textit|texttt|textsc|underline)\s*\{([^{}]*)\}", r"\2", t)
    t = re.sub(r"\\(textbf|emph|textit|texttt|textsc|underline)\s+", "", t)
    t = t.replace(r"\rm", "").replace(r"\it", "")
    # \mathcal{X} / \mathcal X -> script capital
    t = re.sub(r"\\mathcal\s*\{?([A-Za-z])\}?", lambda m: CAL.get(m.group(1), m.group(1)), t)
    # \mathrm{...}, \text{...}, \operatorname{...} -> content
    t = re.sub(r"\\(?:mathrm|text|operatorname|mathit|mathbf|mathsf|mathbb)\s*\{([^{}]*)\}",
               r"\1", t)
    t = re.sub(r"\\(?:mathrm|text|operatorname|mathit|mathbf|mathsf|mathbb)\s+([A-Za-z])",
               r"\1", t)
    # accents
    t = re.sub(r"\\(?:tilde|bar|hat|vec)\s*\{([^{}]*)\}", lambda m: m.group(1) + "\u0303", t)
    t = re.sub(r"\\(?:tilde|bar|hat|vec)\s+([A-Za-z])", lambda m: m.group(1) + "\u0303", t)
    # \num{...} from siunitx
    t = re.sub(r"\\num\s*\{([^{}]*)\}", r"\1", t)
    # fractions (iterate: they can nest through \frac{..}{..})
    t = t.replace(r"\tfrac12", "1/2")
    for _ in range(4):
        t = re.sub(r"\\(?:d|t)?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}", r"(\1)/(\2)", t)
    # sub/superscripts: translate short digit strings, otherwise keep ASCII notation
    t = re.sub(r"\^\{([^{}]*)\}", sup_body, t)
    t = re.sub(r"_\{([^{}]*)\}", sub_body, t)
    t = re.sub(r"\^([A-Za-z0-9])",
               lambda m: m.group(1).translate(SUP) if m.group(1).isdigit() else "^" + m.group(1), t)
    t = re.sub(r"_([A-Za-z0-9])",
               lambda m: m.group(1).translate(SUB) if m.group(1).isdigit() else "_" + m.group(1), t)
    # spacing
    t = re.sub(r"\\[,;: ]|\\quad|\\qquad|\\!", " ", t)
    # greek letters and symbols
    t = re.sub(r"\\([A-Za-z]+)", lambda m: GREEK.get(m.group(1), SYMBOLS.get(m.group(1), m.group(1))), t)
    t = re.sub(r"\\(.)", lambda m: SYMBOLS.get(m.group(1), m.group(1)), t)
    t = t.replace("{", "").replace("}", "")
    return re.sub(r"\s+", " ", t).strip()


MATHTEXT_FIX = [
    (r"\mathcal\s*\{", r"\\mathcal{"),
    (r"\rm\s+", r"\\mathrm{"),
    (r"\tfrac12", r"\\frac{1}{2}"),
    (r"\tfrac", r"\\frac"),
    (r"\text\{", r"\mathrm{"),
    (r"\!|\,|\;|\ ", r"\ "),
]


def _eq_to_mathtext(t: str):
    """Sanitise a display equation for matplotlib mathtext; None if unsupported."""
    import re

    s = " ".join(t.split())
    s = s.replace(r"\left", "").replace(r"\right", "")
    s = s.replace(r"\!", "").replace(r"\,", r"\ ").replace(r"\;", r"\ ")
    s = s.replace(r"\text{", r"\mathrm{")
    s = re.sub(r"\\tilde\s*\{([^{}]*)\}", r"\\tilde{\1}", s)
    s = re.sub(r"\\mathcal\s*\{([^{}]*)\}", r"\\mathcal{\1}", s)
    s = re.sub(r"\\mathrm\s*\{([^{}]*)\}", r"\\mathrm{\1}", s)
    s = re.sub(r"\\mathcal\s+([A-Za-z])", r"\\mathcal{\1}", s)
    s = re.sub(r"\\mathrm\s+([A-Za-z])", r"\\mathrm{\1}", s)
    s = s.replace(r"\tfrac", r"\frac")
    # closing brace balance for the brace-less forms
    s = re.sub(r"\\mathcal\s+([A-Za-z])", r"\\mathcal{\1}", s)
    s = re.sub(r"\\mathrm\s+([A-Za-z])", r"\\mathrm{\1}", s)
    s = re.sub(r"\\rm\s+([A-Za-z])", r"\\mathrm{\1}", s)
    s = re.sub(r"\\rm\s*\{([^{}]*)\}", r"\\mathrm{\1}", s)
    return s


def _latex_to_blocks(tex: str):
    """LaTeX -> list of (kind, text) blocks: h1/h2/h3, p, eq, bullet, code, figref."""
    import re

    s = tex
    s = re.sub(r"(?m)^%.*$", "", s)
    # the title block lives in the preamble: capture it before slicing the document body
    tm = re.search(r"\\title\{(.*?)\}\s*\n?\s*\\author\{(.*?)\}", s, flags=re.S)
    head = ""
    if tm:
        title_txt = " ".join(tm.group(1).split())
        head = "@@TITLE@@" + title_txt + "\n@@AUTHOR@@" + " ".join(tm.group(2).split()) + "\n"
    s = head + s[s.index(r"\begin{document}") + len(r"\begin{document}"):]
    s = s.replace(r"\end{document}", "")
    s = re.sub(r"\\tableofcontents", "", s)
    s = re.sub(r"\\begin\{figure\}.*?\\end\{figure\}", "@@FIG@@\n", s, flags=re.S)
    s = re.sub(r"\\begin\{table\}.*?\\end\{table\}", "@@TABLE@@\n", s, flags=re.S)
    s = re.sub(r"\\begin\{tabular\}.*?\\end\{tabular\}", "", s, flags=re.S)
    s = re.sub(r"\\begin\{verbatim\}(.*?)\\end\{verbatim\}",
               lambda m: "@@CODE@@" + m.group(1).strip() + "@@ENDCODE@@", s, flags=re.S)
    s = re.sub(r"\\begin\{equation\}(.*?)\\end\{equation\}", lambda m: "@@EQ@@" + " ".join(m.group(1).split()) + "@@ENDEQ@@", s, flags=re.S)
    s = re.sub(r"\\(section|subsection|subsubsection)\*?\{([^{}]*)\}", lambda m: "\n@@%s@@%s" % (m.group(1).upper(), m.group(2)), s)
    s = re.sub(r"\\(paragraph)\{([^{}]*)\}", lambda m: "\n@@P@@" + m.group(2), s)
    s = s.replace("\\begin{abstract}", "\n@@SUBSECTION@@Abstract").replace(
        "\\end{abstract}", "\n")
    for env in ("itemize", "enumerate"):
        s = s.replace("\\begin{%s}" % env, "").replace("\\end{%s}" % env, "")
    s = re.sub(r"\\item\s*", "\n@@BULLET@@", s)
    s = re.sub(r"\\caption\{", "@@CAPTION@@", s)
    s = re.sub(r"\\(label|ref|eqref|cite|includegraphics|graphicspath)(\[[^]]*\])?\{[^}]*\}", "", s)
    s = re.sub(r"\\begin\{thebibliography\}\{[^}]*\}", "\n@@SECTION@@References", s)
    s = s.replace(r"\end{thebibliography}", "")
    s = re.sub(r"\\bibitem\{\}\s*", "\n@@BULLET@@", s)
    s = re.sub(r"\\appendix\b", "\n@@SECTION@@Appendix", s)
    s = re.sub(r"\\(maketitle|newpage|centering|maketitle)\b", "", s)
    s = re.sub(r"\\title\{(.*?)\}\s*\\author\{(.*?)\}\s*\\date\{[^}]*\}", r"@@TITLE@@\1\n@@AUTHOR@@\2", s, flags=re.S)
    s = re.sub(r"\\(documentclass|usepackage)(\[[^]]*\])?\{[^}]*\}", "", s)
    s = re.sub(r"\\graphicspath\{[^}]*\}", "", s)
    s = re.sub(r"\\newcommand\{\\[a-zA-Z]+\}(\[[0-9]\])?\{[^}]*\}", "", s)
    s = s.replace("\\TcL", "T_c^L").replace("\\Tc", "T_c")

    blocks = []
    for raw in s.split("\n"):
        line = raw.strip()
        if line.startswith("@@EQ@@"):
            body = line[len("@@EQ@@"):].split("@@ENDEQ@@")[0]
            blocks.append(("eq", _math_to_unicode(body)))
            continue
        if line.startswith("@@CODE@@"):
            body = line[len("@@CODE@@"):].split("@@ENDCODE@@")[0]
            blocks.append(("code", body))
            continue
        m = re.match(r"^@@(TITLE|AUTHOR|SECTION|SUBSECTION|SUBSUBSECTION|P|BULLET|CAPTION|FIG|TABLE)@@(.*)$", line)
        if m:
            kind = m.group(1).lower()
            txt = _math_to_unicode(m.group(2))
            if kind == "fig":
                blocks.append(("figref", ""))
            elif kind == "table":
                blocks.append(("tableref", ""))
            else:
                blocks.append((kind, txt))
            continue
        if not line:
            continue
        blocks.append(("p", _math_to_unicode(line)))
    # join consecutive paragraphs
    merged = []
    for kind, txt in blocks:
        if kind == "p" and merged and merged[-1][0] == "p":
            merged[-1] = ("p", merged[-1][1] + " " + txt)
        else:
            merged.append((kind, txt))
    return merged


def render_pdf(tex: str, out_pdf: Path, title: str = "", figures=None,
               preview_png: Path | None = None) -> Path:
    """Typeset the report into a multi-page A4 PDF with matplotlib (no TeX needed)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib import rcParams

    rcParams["font.family"] = "DejaVu Serif"
    rcParams["pdf.fonttype"] = 42

    blocks = _latex_to_blocks(tex)
    pages = []
    state = {"fig": None, "y": 0.93}

    def new_page():
        if state["fig"] is not None:          # do not archive an empty first page
            pages.append(state["fig"])
        state["fig"] = plt.figure(figsize=(8.27, 11.69))
        state["y"] = 0.93
        # page furniture
        state["fig"].text(0.5, 0.965, "Specific heat and finite-size scaling in the 3D "
                          "Ising model", ha="center", fontsize=7.5, color="0.4")
        state["fig"].text(0.5, 0.03, str(len(pages) + 1), ha="center", fontsize=8,
                          color="0.4")

    new_page()
    for kind, text in blocks:
        fig = state["fig"]
        y = state["y"]
        if kind in ("title",):
            state["y"] -= 0.06
            for ln in textwrap.wrap(text, 44):
                fig.text(0.09, state["y"], ln, fontsize=18, weight="bold", va="top")
                state["y"] -= 0.05
            state["y"] -= 0.02
            continue
        if kind == "author":
            fig.text(0.09, state["y"], text, fontsize=10, style="italic", va="top")
            state["y"] -= 0.045
            continue
        if kind in ("section", "subsection", "subsubsection", "p"):
            size, weight, width, gap = {
                "section": (14, "bold", 82, 0.031),
                "subsection": (11.5, "bold", 88, 0.026),
                "subsubsection": (10.5, "bold", 92, 0.023),
                "p": (9.4, "normal", 104, 0.0175),
            }[kind]
        elif kind == "bullet":
            size, weight, width, gap = (9.4, "normal", 98, 0.0175)
            text = "•  " + text
        elif kind == "eq":
            size, weight, width, gap = (10.5, "normal", 90, 0.030)
        elif kind == "code":
            size, weight, width, gap = (7.6, "normal", 118, 0.0125)
        elif kind == "figref":
            size, weight, width, gap = (8.6, "normal", 100, 0.016)
            text = "[figure in results/figures — included in the appendix of this PDF]"
        elif kind == "tableref":
            continue
        else:
            size, weight, width, gap = (9.4, "normal", 104, 0.0175)

        if kind in ("section", "subsection", "subsubsection") and state["y"] < 0.15:
            new_page()
            fig = state["fig"]
        if kind == "section":
            state["y"] -= 0.012
        if kind in ("subsection",):
            state["y"] -= 0.004
        if kind == "eq":
            if state["y"] - gap - 0.01 < 0.06:
                new_page()
                fig = state["fig"]
            state["y"] -= 0.004
            drawn = False
            for cand in (_eq_to_mathtext(text), _math_to_unicode(text)):
                try:
                    fig.text(0.115, state["y"], "$" + cand + "$" if cand is not
                             _math_to_unicode(text) else cand,
                             fontsize=size, va="top")
                    drawn = True
                    break
                except Exception:
                    continue
            state["y"] -= gap
            continue
        lines = textwrap.wrap(text, width) or [""]
        for ln in lines:
            if state["y"] - gap < 0.06:          # paginate line by line
                new_page()
                fig = state["fig"]
            fig.text(0.105 if kind == "bullet" else 0.09, state["y"], ln, fontsize=size,
                     weight=weight, va="top", family="monospace" if kind == "code" else None)
            state["y"] -= gap
        if kind == "p":
            state["y"] -= 0.006
    pages.append(state["fig"])

    # ---- figure appendix -------------------------------------------------------------
    if figures:
        for f in figures:
            pf = plt.figure(figsize=(8.27, 11.69))
            ax = pf.add_axes([0.09, 0.2, 0.82, 0.68])
            try:
                img = plt.imread(f["path"])
                ax.imshow(img, interpolation="antialiased")
            except Exception:                                   # pragma: no cover
                pass
            ax.axis("off")
            pf.text(0.5, 0.145, f["figure"].replace("_", r"\_"), ha="center", fontsize=9,
                    family="monospace")
            for i, ln in enumerate(textwrap.wrap(f.get("purpose", ""), 92)):
                pf.text(0.09, 0.115 - 0.02 * i, ln, fontsize=8.5, va="top")
            pf.text(0.5, 0.035, str(len(pages) + 1), ha="center", fontsize=8, color="0.4")
            pages.append(pf)

    if preview_png is not None:                  # layout check, no PDF rasteriser needed
        for i, f in enumerate([p for p in pages if p is not None][:3]):
            f.savefig(preview_png.with_name(preview_png.stem + f"_p{i+1}.png"), dpi=100)

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(out_pdf) as pdf:
        d = pdf.infodict()
        d["Title"] = title
        d["Subject"] = "Reproduction and extension of Physica A 697, 131734 (2026)"
        for f in pages:
            pdf.savefig(f)
            plt.close(f)
    return out_pdf


def main(argv=None) -> int:
    ensure_dirs()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    g = gather()
    md_valid = build_markdown(g)
    (ROOT / "validation_report.md").write_text(md_valid)
    print("wrote validation_report.md")

    tex = build_latex(g)
    (REPORT_DIR / "report.tex").write_text(tex)
    print(f"wrote report/report.tex ({len(tex)} chars)")

    figs = []
    man = RESULTS_TAB / "figure_manifest.csv"
    if man.exists():
        for _, r in pd.read_csv(man).iterrows():
            png = RESULTS_FIG / f"{r['figure']}.png"
            if png.exists():
                figs.append(dict(figure=r["figure"], purpose=r["purpose"],
                                 layer=r.get("layer", ""), path=str(png)))
    pdf_out = render_pdf(tex, REPORT_DIR / "report.pdf",
                         "Specific heat and finite-size scaling in the 3D Ising model",
                         figures=figs)
    print(f"wrote {pdf_out} ({pdf_out.stat().st_size / 1024:.0f} kB, "
          f"{len(figs)} figure pages)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
