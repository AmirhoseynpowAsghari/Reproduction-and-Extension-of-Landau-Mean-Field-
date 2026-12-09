"""Recompute the Landau coefficients from stored histograms (no re-simulation).

The fit window in u = m^2 is chosen from the data (``adaptive_u_max``) and the order of
the polynomial is selectable.  This lets the analysis be repeated -- e.g. to check the
order dependence or to test a fixed window -- at zero simulation cost, which is exactly
what the reproducibility requirement calls for.
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd

from .landau_analysis import analyze_temperature
from .utils import DATA_RAW, ensure_dirs

HIST = DATA_RAW / "histograms"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--campaign", default="landau")
    ap.add_argument("--order", type=int, default=2)
    ap.add_argument("--u-max", default="auto", help="'auto' or a number")
    ap.add_argument("--n-boot", type=int, default=120)
    ap.add_argument("--out-suffix", default="")
    args = ap.parse_args(argv)
    ensure_dirs()
    rows = []
    files = sorted(glob.glob(str(HIST / f"{args.campaign}_L*_T*_s*.npz")))
    print(f"{len(files)} histogram files")
    for f in files:
        d = np.load(f)
        L, T, seed = int(d["L"]), float(d["T"]), int(d["seed"])
        umax = None if args.u_max == "auto" else float(args.u_max)
        r = analyze_temperature(T, L, d["mhists"], order=args.order, u_max=umax,
                               n_boot=args.n_boot, seed=seed)
        r.update(seed=seed, algorithm=str(d["algorithm"]),
                 counts=int(d["mhists"].sum() + d["ehists"].sum() * 0),
                 n_blocks=int(d["mhists"].shape[0]), cpu_seconds=0.0,
                 campaign=args.campaign + args.out_suffix)
        rows.append(r)
        print(f"  L={L:3d} T={T:.4f} u_max={r['u_max']:.3f} A2={r['A2']:+.5f}"
              f"+-{r['A2_err']:.5f} A4={r['A4']:+.4f} m_coex={r['m_coex']:.3f}")
    df = pd.DataFrame(rows).sort_values(["L", "T"])
    out = DATA_RAW / f"landau{args.out_suffix}_landau.csv"
    df.to_csv(out, index=False)
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
