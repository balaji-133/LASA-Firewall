"""Stage 4 - benchmark: real-time workload replay (Tables 5, 7, 8, 9, S2, S5, S10).

Each measurement is executed in its own Python subprocess that loads only the
models the configuration needs, so CPU utilisation and peak memory are
attributable to that configuration alone.
"""
from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pandas as pd

from ..config import PROJECT_ROOT, run_dir, save_snapshot
from ..pipeline.cascade import ABLATIONS, CONFIGS, PRINCIPAL
from ..utils import load_json, save_json


def _sched(cfg, names, seg_s=None):
    w = cfg["workload"]
    sc = float(w["duration_scale"])
    out = []
    for n in names:
        c = w["conditions"][n]
        out.append([n, float(c["rate"]), max(1.0, (seg_s if seg_s else float(c["duration"])) * sc)])
    return out


def _run_job(cfg, logger, job: dict) -> dict:
    bdir = run_dir(cfg, "benchmark")
    summ = bdir / f"{job['name']}_summary.json"
    if summ.exists():
        logger.info(f"[benchmark] {job['name']}: cached")
        return load_json(summ)
    jf = bdir / f"{job['name']}_job.json"
    job["run_dir"] = cfg["paths"]["run_dir"]
    job["snapshot"] = str(run_dir(cfg) / "config_snapshot.yaml")
    with open(jf, "w") as f:
        json.dump(job, f)
    desc = " + ".join(f"{s[0]}@{s[1]:g}/s x{s[2]:g}s" for s in job["schedule"]) if job["schedule"] else \
        f"closed-loop {job['closed_loop_units']} units"
    logger.info(f"[benchmark] {job['name']}: {job['config']} | {desc}")
    r = subprocess.run([sys.executable, "-m", "lasa.stages.bench_job", str(jf)], cwd=PROJECT_ROOT)
    if r.returncode != 0:
        raise RuntimeError(f"benchmark job {job['name']} failed (exit {r.returncode})")
    return load_json(summ)


def run(cfg, logger):
    save_snapshot(cfg, run_dir(cfg) / "config_snapshot.yaml")
    w, cc = cfg["workload"], cfg["controller"]
    reps = int(w["repetitions"])
    ref = w["reference_condition"]
    out = {"settings": {
        "batch_size": w["batch_size"], "workers": w["workers"], "warmup_units": w["warmup_units"],
        "repetitions": reps, "replay_datasets": w["replay_datasets"], "replay_partition": w["replay_partition"],
        "arrival_process": w["arrival_process"], "duration_scale": w["duration_scale"],
        "resource_sampling": f"psutil process CPU% (normalised to all logical cores) and RSS every "
                             f"{w['resource_sample_s']} s; GPU via NVML when a CUDA GPU is present",
        "latency_signal": cc["latency_signal"], "control_interval_s": cc["interval_s"]}}

    # ---- latency budget: paper value, or 'auto' = factor x static-transformer P95 at low load
    budget = cc["latency_budget_ms"]
    if str(budget).lower() == "auto":
        cal = _run_job(cfg, logger, {"name": "calibration_static", "config": "static",
                                     "schedule": _sched(cfg, ["low"]), "ctrl": False, "seed": 999})
        p95 = cal["segments"][0]["e2e_p95"]
        budget = round(float(cc["auto_budget_factor"]) * p95, 2)
        logger.info(f"[benchmark] auto latency budget = {cc['auto_budget_factor']} x {p95:.2f} ms = {budget} ms")
        out["settings"]["latency_budget_auto"] = {"static_low_load_p95_ms": p95,
                                                  "factor": cc["auto_budget_factor"]}
    budget = float(budget)
    out["settings"]["latency_budget_ms"] = budget

    def job(name, config, schedule, seed, ctrl=None, lam=None, closed=None):
        return _run_job(cfg, logger, {"name": name, "config": config, "schedule": schedule,
                                      "ctrl": CONFIGS[config]["ctrl"] if ctrl is None else ctrl,
                                      "lam": lam, "budget_ms": budget, "seed": seed,
                                      "closed_loop_units": closed})

    # ---- Table 5 / 9 / S10: every configuration under the reference workload
    out["reference"] = {}
    for name in dict.fromkeys(PRINCIPAL + ABLATIONS):
        out["reference"][name] = [job(f"ref_{name}_r{r}", name, _sched(cfg, [ref]), seed=r)
                                  for r in range(reps)]
    # ---- Table 7: LASA under each workload condition
    out["workloads"] = {c: [job(f"wl_{c}_r{r}", "lasa", _sched(cfg, [c]), seed=100 + r) for r in range(reps)]
                        for c in w["conditions"]}
    # ---- Table 8: saturation (closed loop) for static / BERT-base / LASA
    out["saturation"] = {n: [job(f"sat_{n}_r{r}", n, [], seed=200 + r, closed=int(w["saturation_units"]))
                             for r in range(reps)] for n in ("static", "bert_base", "lasa")}
    # ---- Table S5 / Fig. 12: workload transitions
    tsched = _sched(cfg, w["transition_schedule"], seg_s=float(w["transition_segment_s"]))
    out["transitions"] = [job(f"trans_r{r}", "lasa", tsched, seed=300 + r) for r in range(reps)]
    # ---- Table S2 / Fig. 8: EWMA smoothing-factor sensitivity
    ssched = _sched(cfg, w["sensitivity_schedule"], seg_s=float(w["sensitivity_segment_s"]))
    out["lambda_sweep"] = {str(l): [job(f"lam_{l}_r{r}", "lasa", ssched, seed=400 + r, lam=float(l))
                                    for r in range(int(w["sensitivity_repetitions"]))]
                           for l in cfg["experiments"]["lambda_sweep"]}
    save_json(out, run_dir(cfg, "results") / "benchmark.json")
    return out
