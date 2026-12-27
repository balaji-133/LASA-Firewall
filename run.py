"""LASA-Firewall - command-line entry point.

Examples
  python run.py --profile smoke                 # whole pipeline, tiny data (code check)
  python run.py --profile laptop                # whole pipeline, CPU-sized data
  python run.py --profile paper --stage train   # one stage only
  python run.py --profile laptop --set workload.workers=4 --set experiments.seeds=[0,1,2]

Stages (run in this order by --stage all):
  prepare   -> load datasets, hold out unseen families, split 70:15:15, preprocess
  train     -> Tier 0, BERT-base teacher, KD student, no-KD student, for each seed
  evaluate  -> offline detection metrics, threshold sweep, predictions, confusion matrices
  benchmark -> real-time workload replay: latency, throughput, resources, controller logs
  report    -> tables (Excel/CSV), figures (PNG), reviewer report (HTML), release bundle
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

STAGES = ["prepare", "train", "evaluate", "benchmark", "report"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", default="laptop", help="configs/profiles/<name>.yaml or a path")
    ap.add_argument("--stage", default="all", choices=STAGES + ["all"])
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override any config value, e.g. --set teacher.epochs=3")
    ap.add_argument("--force", action="store_true", help="re-run prepare even if outputs exist")
    args = ap.parse_args()

    from lasa.config import load_config, run_dir, save_snapshot
    from lasa.utils import environment_info, get_logger, save_json, setup_torch

    cfg = load_config(args.profile, args.set)
    rd = run_dir(cfg)
    # Re-running only the hardware-independent stages (evaluate: metrics from saved outputs;
    # report: tables/figures) on an existing run, e.g. on a laptop from a run made on a GPU
    # server, must keep the settings, machine description and log of the original run.
    keep = args.stage in ("evaluate", "report") and (rd / "environment.json").exists()
    logfile = run_dir(cfg, "results") / f"{args.stage}_rebuild.log" if keep else rd / "run.log"
    logger = get_logger("lasa", cfg["runtime"]["log_level"], logfile)
    if not keep:
        save_snapshot(cfg, rd / "config_snapshot.yaml")
    device = setup_torch(cfg)
    env = environment_info()
    if not keep:
        save_json(env, rd / "environment.json")
    logger.info(f"profile={cfg['profile']} run_dir={rd} device={device} "
                f"cpu={env.get('cpu_name', env['processor'])} cuda={env.get('cuda_available')}")

    stages = STAGES if args.stage == "all" else [args.stage]
    t0 = time.perf_counter()
    for st in stages:
        ts = time.perf_counter()
        logger.info(f"========== stage: {st} ==========")
        if st == "prepare":
            from lasa.stages import prepare
            prepare.run(cfg, logger, force=args.force)
        elif st == "train":
            from lasa.stages import train
            train.run(cfg, logger, device)
        elif st == "evaluate":
            from lasa.stages import evaluate
            evaluate.run(cfg, logger)
        elif st == "benchmark":
            from lasa.stages import benchmark
            benchmark.run(cfg, logger)
        elif st == "report":
            from lasa.reporting import build
            build.run(cfg, logger)
        logger.info(f"stage {st} finished in {(time.perf_counter() - ts) / 60:.1f} min")
    logger.info(f"all requested stages finished in {(time.perf_counter() - t0) / 60:.1f} min")
    logger.info(f"outputs: {rd}")


if __name__ == "__main__":
    sys.exit(main())
