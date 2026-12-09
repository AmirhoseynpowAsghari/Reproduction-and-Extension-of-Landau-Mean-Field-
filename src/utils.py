"""Small utilities: configuration loading, logging, environment capture, CSV I/O."""

from __future__ import annotations

import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs"
DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"
RESULTS_FIG = ROOT / "results" / "figures"
RESULTS_TAB = ROOT / "results" / "tables"

# allow redirecting every output for smoke tests (python -m src.analyze_thermo --scratch)
_scratch = os.environ.get("ISING_SCRATCH")
if _scratch:
    DATA_PROC = Path(_scratch) / "data" / "processed"
    DATA_RAW = Path(_scratch) / "data" / "raw"
    RESULTS_FIG = Path(_scratch) / "results" / "figures"
    RESULTS_TAB = Path(_scratch) / "results" / "tables"


def ensure_dirs() -> None:
    for d in (DATA_RAW, DATA_PROC, RESULTS_FIG, RESULTS_TAB,
              DATA_RAW / "timeseries", DATA_RAW / "histograms", DATA_RAW / "logs"):
        d.mkdir(parents=True, exist_ok=True)


def load_config(name: str) -> dict:
    """Load configs/<name>.yaml (name may include the .yaml suffix)."""
    if not name.endswith((".yaml", ".yml")):
        name += ".yaml"
    path = CONFIG_DIR / name
    with open(path, "r") as fh:
        return yaml.safe_load(fh)


def environment_info() -> dict:
    """Package versions, CPU and git revision -- recorded with every campaign."""
    import matplotlib
    import numba
    import pandas
    import scipy
    import sklearn

    info = dict(
        python=sys.version.split()[0],
        platform=platform.platform(),
        machine=platform.machine(),
        processor=platform.processor(),
        n_cpu=os.cpu_count(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        pandas=pandas.__version__,
        numba=numba.__version__,
        sklearn=sklearn.__version__,
        matplotlib=matplotlib.__version__,
        timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    try:
        import subprocess

        info["git_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:  # pragma: no cover
        info["git_commit"] = "unknown"
    return info


class Logger:
    """Minimal tee logger."""

    def __init__(self, path: Path | None = None):
        self.path = path
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            self.fh = open(path, "a", buffering=1)
        else:
            self.fh = None

    def __call__(self, *args):
        msg = " ".join(str(a) for a in args)
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        if self.fh:
            self.fh.write(line + "\n")

    def close(self):
        if self.fh:
            self.fh.close()


def append_csv(path: Path, row: dict) -> None:
    """Append one dict as a CSV row, creating the file (with header) if needed."""
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row.keys()))
        if new:
            w.writeheader()
        w.writerow(row)


def read_csv(path: Path):
    import pandas as pd

    return pd.read_csv(path)


def already_done(path: Path, key_fields: dict) -> bool:
    """Check whether a row with the given key fields already exists (resume support)."""
    if not path.exists():
        return False
    df = read_csv(path)
    if df.empty:
        return False
    mask = np.ones(len(df), dtype=bool)
    for k, v in key_fields.items():
        if k not in df.columns:
            return False
        col = df[k]
        if isinstance(v, float):
            mask &= np.isclose(col.astype(float), v, atol=1e-9)
        else:
            mask &= col.astype(str) == str(v)
    return bool(mask.any())


def save_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=2, default=float)


def load_json(path: Path):
    with open(path) as fh:
        return json.load(fh)
