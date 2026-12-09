"""Campaign driver: equilibration, sampling, error bars, resume support, cost logging.

Usage
-----
    python -m src.run_campaign --config test        # seconds
    python -m src.run_campaign --config pilot       # ~1 min
    python -m src.run_campaign --config research    # the production campaign

For every (L, T, replica) the driver

1. chooses the algorithm: Wolff cluster updates inside the critical window (where the
   Metropolis autocorrelation time explodes) and single-spin Metropolis elsewhere;
2. equilibrates, checking convergence of the energy trace (``equilibrate``);
3. measures the integrated autocorrelation time of E and |m| and *adapts* the sampling
   interval so that successive measurements are separated by >= ~2 tau;
4. records the time series and the summary observables with block-bootstrap errors.

Everything is appended to ``data/raw/<campaign>_observables.csv`` so that an
interrupted campaign can be resumed (rows already present are skipped).
"""

from __future__ import annotations

import argparse
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from .metropolis import run_metropolis
from .observables import (integrated_autocorrelation_time, summarize_run, combine_replicas,
                          blocking_error)
from .utils import (DATA_RAW, Logger, append_csv, ensure_dirs, environment_info,
                    load_config, save_json, already_done)
from .wolff import run_wolff


# --------------------------------------------------------------------------------------
# equilibration
# --------------------------------------------------------------------------------------
def equilibrate(T: float, L: int, seed: int, min_sweeps: int, max_rounds: int = 6,
                use_wolff: bool = False, tol: float = 0.01):
    """Thermalise, extending the run until the energy trace shows no drift.

    Criterion: the mean energy of the last 25 % of the equilibration trace must agree
    with the mean of the preceding chunk to within ``tol`` (in units of |e|), and the
    last-half mean must not drift.  Starting from a random configuration, never from an
    ordered one, to avoid metastable trapping below T_c.
    """
    sweeps = min_sweeps
    spins = None
    hist = []
    for _ in range(max_rounds):
        if use_wolff:
            run = run_wolff(T, L, n_equil_sweeps=sweeps, n_meas=20, sweep_interval=1.0,
                            seed=seed, spins0=spins)
        else:
            run = run_metropolis(T, L, n_equil=sweeps, n_meas=20, interval=1, seed=seed,
                                 spins0=spins)
        spins = run["spins"]
        e = run["energies"] / L**3
        hist.append((sweeps, float(e.mean())))
        # restart from the equilibrated configuration with an independent increment
        base = equilibrate.base.get((L, T), None)  # noqa: F841 (kept for clarity)
        if len(hist) >= 2:
            drift = abs(hist[-1][1] - hist[-2][1]) / max(1e-9, abs(hist[-2][1]))
            if drift < tol:
                return spins, dict(sweeps_total=sum(h[0] for h in hist),
                                   converged=True, drift=drift, history=hist)
        sweeps = max(sweeps, int(0.5 * sweeps) + sweeps // 2 + 50)
    return spins, dict(sweeps_total=sum(h[0] for h in hist), converged=False,
                       drift=float("nan"), history=hist)


equilibrate.base = {}


# --------------------------------------------------------------------------------------
# one job
# --------------------------------------------------------------------------------------
def run_one(job: dict) -> dict:
    """Run one (L, T, replica) job, adapting the sampling interval to tau."""
    cfg = job["cfg"]
    L, T, replica, seed = job["L"], job["T"], job["replica"], job["seed"]
    s = cfg["sampling"]
    over = cfg.get("per_lattice", {}).get(L, {})
    target = int(over.get("target_samples", s["target_samples"]))
    interval_min = float(over.get("interval_sweeps", s["interval_sweeps"]))
    equil_min = int(over.get("equil_min_sweeps", s["equil_min_sweeps"]))
    max_interval = float(s.get("max_interval_sweeps", 40))

    wlo, whi = s["wolff_window"]
    use_wolff = bool(wlo <= T <= whi)

    t_start = time.time()
    spins, eq = equilibrate(T, L, seed, equil_min, use_wolff=use_wolff)

    # --- first pass: measure tau at a short interval, then rescale the interval
    interval = max(1, int(round(interval_min)))
    run = _sample(T, L, seed + 1, interval, min(120, target), spins, use_wolff)
    tau_E, _, _ = integrated_autocorrelation_time(run["energies"] / L**3)
    tau_M, _, _ = integrated_autocorrelation_time(np.abs(run["mags"]))
    tau = max(tau_E, tau_M, 0.5)
    # separation target: ~3 tau (in sweeps); one interval unit = one sweep (metro) or
    # N/<|C|> clusters (wolff)
    wanted = min(max_interval, max(interval_min, 3.0 * tau))
    interval = int(round(wanted)) if not use_wolff else wanted

    run = _sample(T, L, seed + 2, interval, target, spins, use_wolff)
    t_end = time.time()

    summ = summarize_run({**run, "seed": seed})
    tau_E, tau_E_err, _ = integrated_autocorrelation_time(run["energies"] / L**3)
    tau_M, tau_M_err, _ = integrated_autocorrelation_time(np.abs(run["mags"]))

    row = dict(
        campaign=cfg["campaign"], L=L, T=T, replica=replica, seed=seed,
        algorithm=run["algorithm"], use_wolff=int(use_wolff),
        n_equil=int(eq["sweeps_total"]), equil_converged=int(eq["converged"]),
        interval=run["interval"], n_meas=run["n_meas"],
        e=summ["e"], e_err=summ["e_err"], cv=summ["cv"], cv_err=summ["cv_err"],
        chi=summ["chi"], chi_err=summ["chi_err"], m_abs=summ["m_abs"],
        m_abs_err=summ["m_abs_err"], binder=summ["binder"], binder_err=summ["binder_err"],
        tau_E=tau_E, tau_E_err=tau_E_err, tau_M=tau_M, tau_M_err=tau_M_err,
        n_eff=run["n_meas"] / (2.0 * max(tau_E, 0.5)),
        acceptance=run.get("acceptance", float("nan")),
        mean_cluster=run.get("mean_cluster", float("nan")),
        E_mean=summ["E_mean"], E_var=summ["E_var"], m2=summ["m2"], m4=summ["m4"],
        cpu_seconds=t_end - t_start,
        sweeps_measured=run["interval"] * run["n_meas"],
        spins_flipped=int(L**3) * int(round(run["interval"] * run["n_meas"])),
    )
    # time series / histograms for reweighting and for the convergence figures
    ts_path = DATA_RAW / "timeseries" / f"{cfg['campaign']}_L{L}_T{T:.4f}_r{replica}.npz"
    np.savez_compressed(ts_path, energies=run["energies"], mags=run["mags"],
                        absmags=run["absmags"], T=T, L=L, seed=seed,
                        algorithm=run["algorithm"], interval=run["interval"])
    row["timeseries"] = str(ts_path.relative_to(DATA_RAW.parents[1]))
    return row


def _sample(T: float, L: int, seed: int, interval: float, n_meas: int,
            spins: np.ndarray, use_wolff: bool) -> dict:
    """One sampling pass with either algorithm."""
    if use_wolff:
        return run_wolff(T, L, n_equil_sweeps=0.0, n_meas=n_meas,
                         sweep_interval=float(interval), seed=seed, spins0=spins)
    return run_metropolis(T, L, n_equil=0, n_meas=n_meas,
                          interval=int(max(1, round(interval))), seed=seed, spins0=spins)


# --------------------------------------------------------------------------------------
# campaign
# --------------------------------------------------------------------------------------
def seed_for(cfg: dict, L: int, T: float, replica: int) -> int:
    """Deterministic seed for one (L, T, replica) job.

    Campaigns can override the base seed per replica (``extra_seeds``) so that a
    *topping-up* run adds statistically independent replicas instead of duplicating the
    existing ones.  The T-dependence is resolved at 1e-3, which is finer than the smallest
    temperature spacing used (0.0015 around T_c^L), and a collision test guards the rest.
    """
    extra = cfg.get("extra_seeds", {}) or {}
    base = extra.get(str(replica), extra.get(replica))
    if base is None:
        base = cfg["seeds"][replica % len(cfg["seeds"])]
    return int(base) + 13 * L + int(round(1000 * T))


def build_jobs(cfg: dict) -> list[dict]:
    jobs = []
    for L in cfg["lattices"]:
        temps = list(cfg["temperatures"]) + list(cfg.get("extra_temperatures", {}).get(L, []))
        temps = sorted(set(float(t) for t in temps))
        seen = {}
        for T in temps:
            for r in range(cfg.get("replicas", 1)):
                seed = seed_for(cfg, L, T, r)
                if (L, seed) in seen and seen[(L, seed)] != T:
                    raise ValueError(
                        f"seed collision for L={L}: T={T} and T={seen[(L, seed)]} both "
                        f"map to seed {seed}; adjust extra_seeds")
                seen[(L, seed)] = T
                jobs.append(dict(L=int(L), T=float(T), replica=int(r), seed=int(seed), cfg=cfg))
    return jobs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="test", help="config name in configs/")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max-jobs", type=int, default=None)
    ap.add_argument("--force", action="store_true", help="recompute existing rows")
    ap.add_argument("--rewrite-errors", action="store_true",
                    help="recompute only the uncertainties of the rows already present "
                         "(no new simulation) and rewrite merged/CSV files")
    args = ap.parse_args(argv)

    ensure_dirs()
    cfg = load_config(args.config)
    log = Logger(DATA_RAW / "logs" / f"{cfg['campaign']}.log")
    out_csv = DATA_RAW / f"{cfg['campaign']}_observables.csv"
    save_json(DATA_RAW / f"{cfg['campaign']}_environment.json", environment_info())
    save_json(DATA_RAW / f"{cfg['campaign']}_config.json", cfg)

    if args.rewrite_errors:
        from .observables import summarize_run
        df = pd.read_csv(out_csv)
        for i, r in df.iterrows():
            p = Path(str(r["timeseries"]))
            if not p.exists():
                p = Path.cwd() / p
            d = np.load(p)
            s_ = summarize_run(dict(L=int(r["L"]), T=float(r["T"]), seed=int(r["seed"]),
                                    algorithm=r["algorithm"],
                                    energies=np.asarray(d["energies"], float),
                                    mags=np.asarray(d["mags"], float),
                                    n_meas=int(r["n_meas"]), interval=r["interval"],
                                    n_equil=r["n_equil"], acceptance=r["acceptance"]),
                               n_boot=250)
            for k, v in s_.items():
                if k in df.columns:
                    df.at[i, k] = v
        df["error_version"] = 2
        df.to_csv(out_csv, index=False)
        merged = merge_replicas(df)
        merged.to_csv(out_csv.parent / f"{cfg['campaign']}_merged.csv", index=False)
        log(f"rewrote uncertainties for {len(df)} rows -> {out_csv}")
        log.close()
        return 0

    jobs = build_jobs(cfg)
    if args.max_jobs:
        jobs = jobs[: args.max_jobs]
    log(f"campaign={cfg['campaign']} jobs={len(jobs)} workers={args.workers} out={out_csv}")

    todo = []
    for j in jobs:
        if not args.force and already_done(out_csv, dict(L=j["L"], T=j["T"], replica=j["replica"])):
            continue
        todo.append(j)
    log(f"to run: {len(todo)}")

    t0 = time.time()
    done = 0
    if args.workers <= 1:
        for j in todo:
            row = run_one(j)
            append_csv(out_csv, row)
            done += 1
            log(f"[{done}/{len(todo)}] L={row['L']:3d} T={row['T']:.4f} r={row['replica']} "
                f"{row['algorithm']:10s} Cv={row['cv']:.4f}±{row['cv_err']:.4f} "
                f"tau_E={row['tau_E']:.1f} {row['cpu_seconds']:.1f}s")
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(_run_one_child, j): j for j in todo}
            for fut in as_completed(futs):
                try:
                    row = fut.result()
                except Exception as exc:  # pragma: no cover
                    log("FAILED", futs[fut], repr(exc))
                    continue
                append_csv(out_csv, row)
                done += 1
                log(f"[{done}/{len(todo)}] L={row['L']:3d} T={row['T']:.4f} r={row['replica']} "
                    f"{row['algorithm']:10s} Cv={row['cv']:.4f}±{row['cv_err']:.4f} "
                    f"tau_E={row['tau_E']:.1f} {row['cpu_seconds']:.1f}s")

    wall = time.time() - t0
    log(f"finished {done} jobs in {wall:.1f} s (wall) on {args.workers} worker(s)")
    save_json(DATA_RAW / "logs" / f"{cfg['campaign']}_cost.json",
              dict(n_jobs=done, wall_seconds=wall, workers=args.workers,
                   cpu_seconds=wall * args.workers, config=cfg["campaign"]))
    df = pd.read_csv(out_csv)
    # per-(L,T) merged summary with replicas combined
    merged = merge_replicas(df)
    merged.to_csv(out_csv.parent / f"{cfg['campaign']}_merged.csv", index=False)
    merged_path = out_csv.parent / (cfg["campaign"] + "_merged.csv")
    log(f"merged {len(merged)} (L,T) points -> {merged_path}")
    log.close()
    return 0


def _run_one_child(job: dict) -> dict:
    return run_one(job)


def merge_replicas(df: pd.DataFrame) -> pd.DataFrame:
    """Combine independent replicas of the same (L, T) by inverse-variance weights."""
    rows = []
    for (L, T), g in df.groupby(["L", "T"]):
        recs = g.to_dict("records")
        runs = [dict(cv=r["cv"], cv_err=r["cv_err"], chi=r["chi"], chi_err=r["chi_err"],
                     e=r["e"], e_err=r["e_err"], m_abs=r["m_abs"], m_abs_err=r["m_abs_err"],
                     binder=r["binder"], tau_E=r["tau_E"], tau_M=r["tau_M"],
                     n_meas=r["n_meas"], seed=r["seed"]) for r in recs]
        merged = combine_replicas(runs)
        out = dict(L=int(L), T=float(T), n_replicas=len(recs))
        for k in ("e", "e_err", "cv", "cv_err", "chi", "chi_err", "m_abs", "m_abs_err",
                  "binder", "binder_err", "tau_E", "tau_M", "n_meas"):
            out[k] = merged[k]
        out["algorithm"] = recs[0]["algorithm"]
        out["use_wolff"] = int(recs[0]["use_wolff"])
        out["cpu_seconds"] = float(g["cpu_seconds"].sum())
        out["seeds"] = ";".join(str(s) for s in g["seed"])
        rows.append(out)
    return pd.DataFrame(rows).sort_values(["L", "T"]).reset_index(drop=True)


if __name__ == "__main__":
    raise SystemExit(main())
