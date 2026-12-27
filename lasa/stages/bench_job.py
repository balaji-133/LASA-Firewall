"""One benchmark measurement, run as `python -m lasa.stages.bench_job <job.json>`."""
from __future__ import annotations

import json
import sys
import warnings

import numpy as np
import psutil

warnings.filterwarnings("ignore")


def main(job_file):
    with open(job_file) as f:
        job = json.load(f)
    from ..config import load_snapshot, run_dir
    from ..evaluation.workload import build_pool, run_replay, summarize_segments, transition_metrics
    from ..pipeline.online import OnlineInspector
    from ..utils import get_logger, save_json, setup_torch
    from .prepare import load_processed

    cfg = load_snapshot(job["snapshot"], job["run_dir"])
    logger = get_logger("lasa.bench", cfg["runtime"]["log_level"])
    device = setup_torch(cfg)
    w = cfg["workload"]
    dss = [d for d in w["replay_datasets"] if d in cfg["datasets"]["enabled"]]
    rss0 = psutil.Process().memory_info().rss
    data = {d: load_processed(cfg, d) for d in dss}
    rss_data = psutil.Process().memory_info().rss
    insp = {d: OnlineInspector(cfg, d, job["config"], device) for d in dss}
    rss_models = psutil.Process().memory_info().rss
    pool = build_pool(data, dss, w["replay_partition"])
    sched = [tuple(s) for s in job["schedule"]]
    out = run_replay(insp, data, pool, sched, cfg["controller"], w, job["ctrl"], job["seed"], device,
                     lam=job.get("lam"), budget_ms=job.get("budget_ms"),
                     closed_loop_units=job.get("closed_loop_units"))
    bdir = run_dir(cfg, "benchmark")
    name = job["name"]
    out["results"].to_csv(bdir / f"{name}_units.csv.gz", index=False, float_format="%.4f")
    out["controller"].to_csv(bdir / f"{name}_controller_log.csv", index=False)
    out["resources"].to_csv(bdir / f"{name}_resources.csv", index=False)
    res = out["resources"]
    summary = {
        "name": name, "config": job["config"], "seed": job["seed"], "controller_enabled": job["ctrl"],
        "lambda": out["lambda"], "budget_ms": out["budget_ms"], "schedule": job["schedule"],
        "elapsed_s": out["elapsed_s"], "queue_left": out["queue_left"],
        "controller_changes": out["controller_changes"], "controller_intervals": out["controller_intervals"],
        "changes_per_1000_intervals": 1000 * out["controller_changes"] / max(out["controller_intervals"], 1),
        "segments": summarize_segments(out),
        "transitions": transition_metrics(out, int(cfg["controller"]["settle_intervals"]), out["budget_ms"])
        if len(sched) > 1 else [],
        "overall": summarize_segments({**out, "segments": [("all", 0.0, out["generator_s"])],
                                       "results": out["results"].assign(seg_index=0),
                                       "offered": {0: sum(out["offered"].values())}})[0]
        if sched else None,
        "resources": {
            "cpu_pct_mean": float(res.cpu_pct.mean()) if len(res) else None,
            "cpu_pct_p95": float(np.percentile(res.cpu_pct, 95)) if len(res) else None,
            "peak_rss_gb": float(res.rss_gb.max()) if len(res) else None,
            "gpu_pct_mean": float(res.gpu_pct.mean()) if "gpu_pct" in res else None,
            "peak_gpu_mem_gb": float(res.gpu_mem_gb.max()) if "gpu_mem_gb" in res else None,
            "baseline_rss_gb": rss0 / 1e9, "rss_after_data_gb": rss_data / 1e9,
            "rss_after_models_gb": rss_models / 1e9,
            "model_parameter_memory_gb": sum(i.memory_bytes() for i in insp.values()) / 1e9,
            "device": str(device)},
    }
    save_json(summary, bdir / f"{name}_summary.json")


if __name__ == "__main__":
    main(sys.argv[1])
