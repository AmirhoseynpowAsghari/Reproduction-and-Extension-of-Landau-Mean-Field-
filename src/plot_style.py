"""Publication-quality matplotlib style shared by all figure scripts."""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "font.family": "serif",
    "font.serif": ["DejaVu Serif"],
    "mathtext.fontset": "dejavuserif",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.linewidth": 0.7,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.major.size": 3.5,
    "ytick.major.size": 3.5,
    "xtick.minor.size": 2.0,
    "ytick.minor.size": 2.0,
    "lines.linewidth": 1.0,
    "lines.markersize": 3.2,
    "legend.frameon": False,
    "figure.autolayout": False,
    "errorbar.capsize": 1.8,
})

# colour-blind safe palette (Okabe-Ito)
PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#F0E442",
           "#56B4E9", "#E69F00", "#000000"]


def colour(i: int) -> str:
    return PALETTE[i % len(PALETTE)]


def save(fig, name: str, figdir, formats=("pdf", "svg", "png")):
    """Save a figure in all requested formats and return the list of paths."""
    out = []
    figdir.mkdir(parents=True, exist_ok=True)
    for ext in formats:
        p = figdir / f"{name}.{ext}"
        fig.savefig(p)
        out.append(p)
    return out


def label_size(L: int) -> str:
    return rf"$L={L}$"
