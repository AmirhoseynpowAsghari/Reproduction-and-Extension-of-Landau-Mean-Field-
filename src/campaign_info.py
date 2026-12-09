"""Aggregate the campaign bookkeeping: cost, environment, and the figure manifest.

Writes
------
results/tables/campaign_cost.csv      per (L, T): runs, samples, CPU seconds, algorithm
results/tables/figure_manifest.csv    every figure actually produced, with its purpose and
                                      the layer (reproduction / extension / validation) it
                                      belongs to, so the report cannot cite a missing file
results/tables/research_environment.json  merged environment info (software, host, git)
results/tables/research_cost.json     totals
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .utils import (DATA_RAW, RESULTS_FIG, RESULTS_TAB, ROOT, ensure_dirs, environment_info,
                    save_json)


def campaign_cost(campaign: str = "research") -> tuple[pd.DataFrame, dict]:
    df = pd.read_csv(DATA_RAW / f"{campaign}_observables.csv")
    g = df.groupby(["L", "T"], as_index=False).agg(
        n_runs=("seed", "count"),
        algorithm=("algorithm", "first"),
        n_meas=("n_meas", "sum"),
        cpu_seconds=("cpu_seconds", "sum"),
        tau_E=("tau_E", "mean"),
        acceptance=("acceptance", "mean"),
    )
    g["cpu_minutes"] = g.cpu_seconds / 60.0
    g["samples_per_spin_per_T"] = g.n_meas / g.L ** 3
    g.to_csv(RESULTS_TAB / "campaign_cost.csv", index=False)

    total = dict(
        campaign=campaign,
        n_jobs=int(len(df)),
        n_L=int(df.L.nunique()),
        n_temperatures=int(df["T"].nunique()),
        lattices=sorted(int(x) for x in df.L.unique()),
        total_measurements=int(df.n_meas.sum()),
        total_spins_sampled=int((df.n_meas * df.L ** 3).sum()),
        cpu_hours=float(df.cpu_seconds.sum() / 3600.0),
        cpu_hours_per_lattice={int(L): float(v) for L, v in
                               df.groupby("L").cpu_seconds.sum().div(3600).items()},
        wall_clock_note="see data/raw/logs/*.log; the campaign ran on 1-2 workers",
    )
    return g, total


def cost_json() -> dict:
    """Merge the cost records written by the individual campaign drivers."""
    out = {}
    for name in ("research", "landau", "pilot", "test"):
        p = DATA_RAW / "logs" / f"{name}_cost.json"
        if p.exists():
            out[name] = json.load(open(p))
    return out


def figure_manifest() -> pd.DataFrame:
    """Table of the figures that exist on disk, parsed from the header of make_figures.py."""
    src = (ROOT / "src" / "make_figures.py").read_text().splitlines()[:40]
    described = {}
    for line in src:
        if line.startswith("fig") and ".pdf" in line:
            stem = line.split()[0].replace(".pdf", "")
            rest = line.split(".pdf", 1)[1]
            layer = "extension"
            if "[reproduction]" in rest:
                layer = "reproduction"
            elif "[validation]" in rest:
                layer = "validation"
            elif "[theory]" in rest:
                layer = "theory"
            described[stem] = dict(purpose=rest.replace("[reproduction]", "")
                                   .replace("[extension]", "").replace("[validation]", "")
                                   .replace("[theory]", "").strip(), layer=layer)
    rows = []
    for stem, meta in described.items():
        have = [ext for ext in ("pdf", "svg", "png")
                if (RESULTS_FIG / f"{stem}.{ext}").exists()]
        rows.append(dict(figure=stem, layer=meta["layer"], purpose=meta["purpose"],
                         formats=";".join(have) or "MISSING"))
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--campaign", default="research")
    args = ap.parse_args(argv)
    ensure_dirs()

    cost, total = campaign_cost(args.campaign)
    save_json(RESULTS_TAB / "research_cost.json", total)
    save_json(RESULTS_TAB / "research_environment.json", environment_info())
    save_json(RESULTS_TAB / "campaign_cost_records.json", cost_json())

    man = figure_manifest()
    man.to_csv(RESULTS_TAB / "figure_manifest.csv", index=False)
    print(f"--- {args.campaign}: {total['n_jobs']} jobs, "
          f"{total['total_measurements']} measurements, {total['cpu_hours']:.2f} CPU h ---")
    print(cost.groupby("L").agg(cpu_minutes=("cpu_minutes", "sum"),
                                n_points=("T", "count")).to_string())
    print("\n--- figures ---")
    print(man.to_string(index=False))
    missing = man[man.formats == "MISSING"]
    if len(missing):
        print(f"\nWARNING: {len(missing)} figure(s) not yet produced: "
              f"{', '.join(missing.figure)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
