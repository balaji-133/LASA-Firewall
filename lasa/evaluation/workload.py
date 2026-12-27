"""Open-loop workload replay with real queueing, worker threads, adaptive control
and resource sampling.

Timing definitions
  arrival     = *scheduled* Poisson arrival time (open loop, so queueing delay is
                never hidden by a slow generator - no coordinated omission)
  service_ms  = wall-clock time spent inside the inspection pipeline
  e2e_ms      = completion time - scheduled arrival time (queueing + service)
  throughput  = units completed inside a segment / segment duration
"""
from __future__ import annotations

import queue
import threading
import time

import numpy as np
import pandas as pd
import psutil

from ..pipeline.controller import AdaptiveController
from .metrics import classification, latency_stats


class ResourceSampler(threading.Thread):
    def __init__(self, period_s: float, device):
        super().__init__(daemon=True)
        self.period = period_s
        self.proc = psutil.Process()
        self.ncpu = psutil.cpu_count(logical=True)
        self.rows = []
        self.stop_evt = threading.Event()
        self.t0 = time.perf_counter()
        self.device = device
        self.nvml = None
        if getattr(device, "type", "cpu") == "cuda":
            try:
                import pynvml
                pynvml.nvmlInit()
                self.nvml = pynvml
                self.h = pynvml.nvmlDeviceGetHandleByIndex(0)
            except Exception:
                self.nvml = None

    def run(self):
        self.proc.cpu_percent(None)
        while not self.stop_evt.wait(self.period):
            row = {"t_s": time.perf_counter() - self.t0,
                   "cpu_pct": self.proc.cpu_percent(None) / self.ncpu,     # % of all logical cores
                   "system_cpu_pct": psutil.cpu_percent(None),
                   "rss_gb": self.proc.memory_info().rss / 1e9}
            if self.nvml is not None:
                row["gpu_pct"] = self.nvml.nvmlDeviceGetUtilizationRates(self.h).gpu
                row["gpu_mem_gb"] = self.nvml.nvmlDeviceGetMemoryInfo(self.h).used / 1e9
            self.rows.append(row)


def build_pool(data: dict, datasets: list[str], partition: str):
    pool = []
    parts = ["test", "holdout"] if partition == "test_and_holdout" else [partition]
    for d in datasets:
        for p in parts:
            for i in range(len(data[d][f"y_{p}"])):
                pool.append((d, p, i))
    return pool


def run_replay(inspectors: dict, data: dict, pool: list, schedule: list[tuple[str, float, float]],
               ccfg: dict, wcfg: dict, ctrl_enabled: bool, seed: int, device, lam=None,
               budget_ms=None, closed_loop_units: int | None = None) -> dict:
    rng = np.random.default_rng(seed)
    ctrl = AdaptiveController(ccfg, enabled=ctrl_enabled, lam=lam, budget_ms=budget_ms)
    q: queue.Queue = queue.Queue()
    results = []
    stop = threading.Event()
    gen_done = threading.Event()
    bs = int(wcfg["batch_size"])
    signal = ccfg["latency_signal"]

    def unit(i):
        d, p, j = pool[rng.integers(len(pool))]
        return {"uid": i, "ds": d, "part": p, "j": j}

    # ---------------- warm-up (not measured)
    for i in range(int(wcfg["warmup_units"])):
        u = unit(-1)
        inspectors[u["ds"]].inspect(data[u["ds"]][f"X_{u['part']}"][u["j"]:u["j"] + 1], *ctrl.thresholds())

    t_start = time.perf_counter()
    seg_bounds = []
    offered = {}

    def generator():
        uid, t = 0, 0.0
        if closed_loop_units:
            seg_bounds.append(("saturation", 0.0, None))
            for _ in range(closed_loop_units):
                u = unit(uid); u["t_arr"] = t_start; u["seg"] = 0; q.put(u); uid += 1
            offered[0] = closed_loop_units
            gen_done.set()
            return
        for k, (name, rate, dur) in enumerate(schedule):
            seg_start = t
            seg_bounds.append((name, seg_start, seg_start + dur))
            while True:
                gap = rng.exponential(1.0 / rate) if wcfg["arrival_process"] == "poisson" else 1.0 / rate
                if t + gap > seg_start + dur:
                    t = seg_start + dur
                    break
                t += gap
                delay = t_start + t - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
                if stop.is_set():
                    return
                u = unit(uid); u["t_arr"] = t_start + t; u["seg"] = k
                q.put(u); uid += 1
                offered[k] = offered.get(k, 0) + 1
            # wait for the segment end before starting the next segment
            delay = t_start + t - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
        gen_done.set()

    def worker():
        while not stop.is_set():
            try:
                first = q.get(timeout=0.02)
            except queue.Empty:
                if gen_done.is_set() and q.empty():
                    return
                continue
            batch = [first]
            while len(batch) < bs:
                try:
                    batch.append(q.get_nowait())
                except queue.Empty:
                    break
            tau, e = ctrl.thresholds()
            for ds in {u["ds"] for u in batch}:
                grp = [u for u in batch if u["ds"] == ds]
                X = np.stack([data[ds][f"X_{u['part']}"][u["j"]] for u in grp])
                ts = time.perf_counter()
                out = inspectors[ds].inspect(X, tau, e)
                te = time.perf_counter()
                for k, u in enumerate(grp):
                    results.append((u["uid"], u["ds"], u["part"], u["j"], u["seg"], u["t_arr"] - t_start,
                                    ts - t_start, te - t_start, 1000 * (te - ts), 1000 * (te - u["t_arr"]),
                                    int(out["tier"][k]), int(out["pred"][k]), float(out["score"][k]),
                                    int(data[ds][f"y_{u['part']}"][u["j"]]), tau, e,
                                    out["t0_ms"], out["t1_ms"], out["t2_ms"], len(grp)))

    def control_loop():
        seen = 0
        interval = float(ccfg["interval_s"])
        nxt = time.perf_counter() + interval
        while not stop.is_set():
            time.sleep(max(0.0, nxt - time.perf_counter()))
            nxt += interval
            now = time.perf_counter()
            new = results[seen:]
            seen += len(new)
            col = 9 if signal == "end_to_end" else 8
            if new:
                obs = float(np.percentile([r[col] for r in new], 95))
            else:
                try:
                    obs = 1000 * (now - q.queue[0]["t_arr"]) if q.qsize() else None
                except IndexError:
                    obs = None
            seg = next((f"{i}:{n}" for i, (n, a, b) in reversed(list(enumerate(seg_bounds)))
                        if now - t_start >= a), None)
            ctrl.update(obs, now - t_start, {"segment": seg, "completed": len(new), "queue_len": q.qsize(),
                                             "tier2_frac": (np.mean([r[10] == 2 for r in new]) if new else None)})

    sampler = ResourceSampler(float(wcfg["resource_sample_s"]), device)
    threads = [threading.Thread(target=generator, daemon=True)] + \
              [threading.Thread(target=worker, daemon=True) for _ in range(int(wcfg["workers"]))]
    ctl = threading.Thread(target=control_loop, daemon=True)
    sampler.start(); ctl.start()
    for t in threads:
        t.start()
    threads[0].join()
    t_gen_end = time.perf_counter()
    deadline = t_gen_end + float(wcfg["drain_timeout_s"])
    while time.perf_counter() < deadline and any(t.is_alive() for t in threads[1:]):
        time.sleep(0.05)
    elapsed = time.perf_counter() - t_start
    stop.set()
    for t in threads[1:]:
        t.join(timeout=5)
    ctl.join(timeout=5)
    sampler.stop_evt.set(); sampler.join(timeout=5)

    cols = ["uid", "dataset", "partition", "row", "seg_index", "t_arrival_s", "t_start_s", "t_end_s",
            "service_ms", "e2e_ms", "tier", "pred", "score", "label", "tau", "e",
            "t0_ms", "t1_ms", "t2_ms", "batch"]
    res = pd.DataFrame(results, columns=cols)
    return {"results": res, "offered": offered, "controller": pd.DataFrame(ctrl.log), "resources": pd.DataFrame(sampler.rows),
            "segments": seg_bounds, "elapsed_s": elapsed, "generator_s": t_gen_end - t_start,
            "controller_changes": ctrl.n_changes, "controller_intervals": ctrl.n_intervals,
            "queue_left": q.qsize(), "lambda": ctrl.lam, "budget_ms": ctrl.budget}


def summarize_segments(out: dict) -> list[dict]:
    res = out["results"]
    rows = []
    for k, (name, a, b) in enumerate(out["segments"]):
        seg = res[res.seg_index == k]
        if b is None:                                  # closed-loop saturation run
            dur = max(res.t_end_s.max() - res.t_arrival_s.min(), 1e-9) if len(res) else float("nan")
            done_in = len(seg)
        else:
            seg = res[(res.t_arrival_s >= a) & (res.t_arrival_s < b)]
            dur = b - a
            done_in = int(((res.t_end_s >= a) & (res.t_end_s < b)).sum())
        n_off = out["offered"].get(k, 0)
        row = {"segment": name, "seg_index": k, "start_s": a, "end_s": b, "duration_s": dur, "offered_units": n_off,
               "offered_rate_units_s": n_off / dur if (b is not None and dur) else None,
               "completed_arrivals": len(seg), "not_completed": max(n_off - len(seg), 0),
               "throughput_units_s": done_in / dur if dur else float("nan")}
        row.update({f"e2e_{k}": v for k, v in latency_stats(seg.e2e_ms).items()})
        row.update({f"service_{k}": v for k, v in latency_stats(seg.service_ms).items()})
        if len(seg) and seg.label.nunique() == 2:
            m = classification(seg.label, seg.pred, seg.score)
            row.update({"f1": m["f1"], "accuracy": m["accuracy"]})
        else:
            row.update({"f1": float("nan"), "accuracy": float("nan")})
        row["tier2_pct"] = 100 * float((seg.tier == 2).mean()) if len(seg) else float("nan")
        row["tier0_pct"] = 100 * float((seg.tier == 0).mean()) if len(seg) else float("nan")
        rows.append(row)
    return rows


def transition_metrics(out: dict, settle: int, budget: float) -> list[dict]:
    """Adaptation delay, post-adaptation P95 and recovery time for each segment boundary.

    adaptation delay = first controller *change* after the boundary - boundary time
    recovery time    = time from the boundary until the EWMA latency is within the
                       budget AND the configuration has been unchanged for
                       `settle` consecutive intervals (so recovery >= adaptation)
    """
    log, res = out["controller"], out["results"]
    rows = []
    segs = out["segments"]
    for k in range(1, len(segs)):
        prev, (name, a, b) = segs[k - 1][0], segs[k]
        win = log[(log.t_s >= a) & (log.t_s < b)].reset_index(drop=True)
        ch = win[win.changed]
        adapt_t = float(ch.t_s.iloc[0]) if len(ch) else None
        before = log[log.t_s < a]
        pre_action = before.action.iloc[-1] if len(before) else None
        pre_changed = bool(before.changed.iloc[-1]) if len(before) else False
        rec_t = None
        streak = 0
        for i, r in win.iterrows():
            ok = (r.ewma_ms is not None and not pd.isna(r.ewma_ms) and r.ewma_ms <= budget) and not r.changed
            streak = streak + 1 if ok else 0
            if streak >= settle and (adapt_t is None or r.t_s >= adapt_t):
                rec_t = float(win.t_s.iloc[i - settle + 1])
                break
        after = res[(res.t_arrival_s >= (adapt_t if adapt_t is not None else a)) & (res.t_arrival_s < b)]
        rows.append({"transition": f"{prev} -> {name}", "boundary_s": a,
                     "adapted": adapt_t is not None,
                     "adaptation_delay_ms": 1000 * (adapt_t - a) if adapt_t is not None else None,
                     "adaptation_direction": ch.action.iloc[0] if len(ch) else None,
                     "already_adapting_before": pre_changed and len(ch) > 0 and ch.action.iloc[0] == pre_action,
                     "recovered": rec_t is not None,
                     "recovery_time_ms": 1000 * (rec_t - a) if rec_t is not None else None,
                     "post_adaptation_p95_ms": float(np.percentile(after.e2e_ms, 95)) if len(after) else None,
                     "controller_changes_in_segment": int(win.changed.sum())})
    return rows
