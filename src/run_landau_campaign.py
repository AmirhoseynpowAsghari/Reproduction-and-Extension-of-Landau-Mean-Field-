"""Reproduction campaign for the paper's finite-size Landau free energy.

For every (L, T, seed) this driver

1. runs the paper's *counting* Monte Carlo (``run_counting``: Metropolis, one count per
   spin-flip attempt of the current configuration) and, at the critical window where
   critical slowing down is severe, the cluster-update variant
   (``run_counting_wolff``: one count per Wolff cluster flip);
2. builds f(m, T; L) = -(T/N) ln Z_N(M)  (paper Eq. 5);
3. fits f = f0 + A2 m^2 + A4 m^4 (+ A6 m^6) and stores A2, A4, A6, m_coex and chi^2;
4. stores the histograms so that every figure can be rebuilt without re-simulating.

The Landau critical temperature T_c^L is obtained afterwards by fitting
A2(T, L) = a0(L) (T - T_c^L)  (``src/analyze_landau.py``).
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from .landau_analysis import (analyze_temperature, free_energy_from_hist,
                              run_counting, run_counting_wolff)
from .utils import (DATA_RAW, Logger, append_csv, already_done, ensure_dirs,
                    environment_info, load_config, save_json)

HIST_DIR = DATA_RAW / "histograms"


def run_job(job: dict) -> dict:
    cfg = job["cfg"]
    L, T, seed = job["L"], job["T"], job["seed"]
    over = cfg.get("per_lattice", {}).get(L, {})
    algo = over.get("algorithm", cfg["sampling"]["algorithm"])
    t0 = time.time()

    if algo == "wolff":
        n_configs = int(over.get("n_configs", cfg["sampling"]["n_configs"]))
        run = run_counting_wolff(T, L, n_configs=n_configs, n_blocks=cfg["sampling"]["n_blocks"],
                                 seed=seed, n_equil=int(over.get("n_equil", 300)))
        counts = run["n_configs"]
        sweeps_equiv = counts / max(1e-9, 1.0) * 0.0
    else:
        n_sweeps = int(over.get("n_sweeps", cfg["sampling"]["n_sweeps"]))
        n_blocks = int(cfg["sampling"]["n_blocks"])
        run = run_counting(T, L, n_equil=int(over.get("n_equil", 400)), n_blocks=n_blocks,
                           sweeps_per_block=max(1, n_sweeps // n_blocks), seed=seed)
        counts = run["n_configs"]
    dt = time.time() - t0

    order = int(over.get("order", cfg["sampling"]["fit_order"]))
    _umax = over.get("u_max", cfg["sampling"].get("u_max", None))
    umax = None if _umax in (None, "auto") else float(_umax)
    res = analyze_temperature(T, L, run["mhists"], order=order, u_max=umax,
                             n_boot=int(cfg["sampling"].get("n_boot", 80)), seed=seed)
    m, f = free_energy_from_hist(run["mhists"].sum(axis=0), L, T)
    res.update(campaign=cfg["campaign"], seed=seed, algorithm=algo, counts=int(counts),
               n_blocks=int(run["n_blocks"]), cpu_seconds=dt,
               m_visited_max=float(np.max(np.abs(m))), f_range=float(f.max() - f.min()))
    np.savez_compressed(HIST_DIR / f"{cfg['campaign']}_L{L}_T{T:.4f}_s{seed}.npz",
                        mhists=run["mhists"], ehists=run["ehists"], L=L, T=T, seed=seed,
                        algorithm=algo)
    return res


def build_jobs(cfg: dict) -> list[dict]:
    jobs = []
    for L in cfg["lattices"]:
        over = cfg.get("per_lattice", {}).get(L, {})
        if "temperatures" in over:
            temps = list(over["temperatures"])
        else:
            temps = list(cfg["temperatures"]) + list(cfg.get("extra_temperatures", {}).get(L, []))
        for T in sorted(set(float(t) for t in temps)):
            for r in range(cfg.get("replicas", 1)):
                seed = int(cfg["seeds"][r % len(cfg["seeds"])]) + 7 * L + int(round(1000 * T))
                jobs.append(dict(L=int(L), T=float(T), seed=seed, replica=r, cfg=cfg))
    return jobs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="landau")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max-jobs", type=int, default=None)
    args = ap.parse_args(argv)

    ensure_dirs()
    HIST_DIR.mkdir(parents=True, exist_ok=True)
    cfg = load_config(args.config)
    log = Logger(DATA_RAW / "logs" / f"{cfg['campaign']}.log")
    out_csv = DATA_RAW / f"{cfg['campaign']}_landau.csv"
    save_json(DATA_RAW / f"{cfg['campaign']}_landau_environment.json", environment_info())
    jobs = build_jobs(cfg)
    if args.max_jobs:
        jobs = jobs[: args.max_jobs]
    todo = [j for j in jobs if not already_done(out_csv, dict(L=j["L"], T=j["T"], seed=j["seed"]))]
    log(f"campaign={cfg['campaign']} jobs={len(jobs)} todo={len(todo)} workers={args.workers}")

    t0 = time.time()
    done = 0
    if args.workers <= 1:
        results = (run_job(j) for j in todo)
        for row in results:
            append_csv(out_csv, row)
            done += 1
            log(f"[{done}/{len(todo)}] L={row['L']:3d} T={row['T']:.4f} {row['algorithm']:10s} "
                f"A2={row['A2']:+.5f}±{row['A2_err']:.5f} A4={row['A4']:+.4f} "
                f"m_coex={row['m_coex']:.3f} {row['cpu_seconds']:.1f}s")
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(_child, j): j for j in todo}
            for fut in as_completed(futs):
                try:
                    row = fut.result()
                except Exception as exc:  # pragma: no cover
                    log("FAILED", futs[fut]["L"], futs[fut]["T"], repr(exc))
                    continue
                append_csv(out_csv, row)
                done += 1
                log(f"[{done}/{len(todo)}] L={row['L']:3d} T={row['T']:.4f} {row['algorithm']:10s} "
                    f"A2={row['A2']:+.5f}±{row['A2_err']:.5f} A4={row['A4']:+.4f} "
                    f"m_coex={row['m_coex']:.3f} {row['cpu_seconds']:.1f}s")
    wall = time.time() - t0
    log(f"finished {done} jobs in {wall:.1f}s")
    save_json(DATA_RAW / "logs" / f"{cfg['campaign']}_cost.json",
              dict(n_jobs=done, wall_seconds=wall, workers=args.workers))
    if out_csv.exists():
        df = pd.read_csv(out_csv)
        merged = df.groupby(["L", "T"], as_index=False).agg(
            A2=("A2", "mean"), A4=("A4", "mean"), A6=("A6", "mean"),
            A2_err=("A2_err", lambda s: float(np.sqrt(np.sum(np.asarray(s) ** 2)) / len(s))),
            A4_err=("A4_err", lambda s: float(np.sqrt(np.sum(np.asarray(s) ** 2)) / len(s))),
            A6_err=("A6_err", lambda s: float(np.sqrt(np.sum(np.asarray(s) ** 2)) / len(s))),
            m_coex=("m_coex", "mean"), m_coex_err=("m_coex_err", "mean"),
            chi2=("chi2", "mean"), counts=("counts", "sum"),
            cpu_seconds=("cpu_seconds", "sum"), n_runs=("seed", "count"))
        merged["A2_err_spread"] = df.groupby(["L", "T"])["A2"].std().values
        merged.to_csv(out_csv.parent / f"{cfg['campaign']}_landau_merged.csv", index=False)
        log(f"merged {len(merged)} (L,T) points")
    log.close()
    return 0


def _child(job: dict) -> dict:
    return run_job(job)


if __name__ == "__main__":
    raise SystemExit(main())
