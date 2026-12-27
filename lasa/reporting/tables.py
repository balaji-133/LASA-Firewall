"""Build every manuscript / supplementary table from the run outputs.

All numbers come from results/detection.json, results/benchmark.json, the
processed-data manifests and the training logs. Nothing is typed in by hand.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import run_dir
from ..evaluation.metrics import mean_sd_ci
from ..pipeline.cascade import ABLATIONS, CONFIGS, LABELS, PRINCIPAL
from ..utils import load_json

DS_LABEL = {"ember": "EMBER", "malmem": "CIC-MalMem-2022", "cicids": "CICIDS2017"}
METRICS = [("accuracy", "Accuracy (%)"), ("precision", "Precision (%)"), ("recall", "Recall (%)"),
           ("f1", "F1-score (%)"), ("roc_auc", "ROC-AUC")]


def ms(vals, d=2):
    v = [x for x in vals if x is not None and not (isinstance(x, float) and np.isnan(x))]
    if not v:
        return "n/a"
    if len(v) == 1:
        return f"{v[0]:.{d}f}"
    return f"{np.mean(v):.{d}f} ± {np.std(v, ddof=1):.{d}f}"


def _d(metric):
    return 4 if metric == "roc_auc" else 2


class Results:
    def __init__(self, cfg):
        self.cfg = cfg
        rd = run_dir(cfg, "results")
        self.det = load_json(rd / "detection.json")
        bpath = rd / "benchmark.json"
        self.bench = load_json(bpath) if bpath.exists() else None
        self.seeds = [str(s) for s in self.det["seeds"]]
        self.dss = self.det["datasets"]
        self.agg = cfg["reporting"]["aggregate"]
        self.manifests = {d: load_json(run_dir(cfg, "processed") / f"{d}_manifest.json") for d in self.dss}

    # -------------------------------------------------------- helpers
    def det_vals(self, config, metric, scope=None):
        scope = scope or self.agg
        out = []
        for s in self.seeds:
            r = self.det["per_seed"][s][config]
            out.append(r["datasets"][scope][metric] if scope in self.dss else r[scope][metric])
        return out

    def ref_seg(self, config, key):
        if not self.bench:
            return []
        return [r["segments"][0][key] for r in self.bench["reference"][config]]

    def ref_res(self, config, key):
        if not self.bench:
            return []
        return [r["resources"][key] for r in self.bench["reference"][config]]

    def train_info(self, ds, seed, comp):
        return load_json(run_dir(self.cfg, "outputs", ds) / f"seed{seed}_{comp}.json")

    # -------------------------------------------------------- Table 4
    def table4(self):
        rows = []
        for c in PRINCIPAL:
            row = {"Configuration": LABELS[c]}
            for k, lab in METRICS:
                row[lab] = ms(self.det_vals(c, k), _d(k))
            row["Unseen-family TPR (%)"] = ms(self.det_vals(c, "unseen_tpr"))
            row["FPR (%)"] = ms(self.det_vals(c, "fpr"))
            row["Tier-2 invocation (%)"] = ms(self.det_vals(c, "tier2_invocation_pct"), 1)
            rows.append(row)
        return pd.DataFrame(rows)

    # -------------------------------------------------------- Table 5
    def table5(self):
        rows = []
        for c in PRINCIPAL:
            rows.append({"Configuration": LABELS[c],
                         "Mean latency (ms)": ms(self.ref_seg(c, "e2e_mean")),
                         "P95 latency (ms)": ms(self.ref_seg(c, "e2e_p95")),
                         "P99 latency (ms)": ms(self.ref_seg(c, "e2e_p99")),
                         "Mean service time (ms)": ms(self.ref_seg(c, "service_mean")),
                         "P95 service time (ms)": ms(self.ref_seg(c, "service_p95")),
                         "Completed / offered": ms([a / max(b, 1) for a, b in zip(
                             self.ref_seg(c, "completed_arrivals"), self.ref_seg(c, "offered_units"))], 3)})
        return pd.DataFrame(rows)

    # -------------------------------------------------------- Table 6
    def table6(self):
        rows = []
        for d in self.dss + ["micro", "macro"]:
            name = DS_LABEL.get(d, f"Aggregate ({d})")
            row = {"Dataset": name}
            for k, lab in METRICS:
                row[lab] = ms(self.det_vals("lasa", k, d), _d(k))
            row["Unseen-family TPR (%)"] = ms(self.det_vals("lasa", "unseen_tpr", d))
            row["FPR (%)"] = ms(self.det_vals("lasa", "fpr", d))
            rows.append(row)
        return pd.DataFrame(rows)

    # -------------------------------------------------------- Table 7
    def table7(self):
        rows = []
        for c, reps in (self.bench or {}).get("workloads", {}).items():
            seg = [r["segments"][0] for r in reps]
            g = lambda k: [s[k] for s in seg]
            rows.append({"Workload condition": c.replace("_", " "),
                         "Configured arrival rate (units/s)": self.cfg["workload"]["conditions"][c]["rate"],
                         "Offered rate (units/s)": ms(g("offered_rate_units_s"), 1),
                         "Mean latency (ms)": ms(g("e2e_mean")), "P95 latency (ms)": ms(g("e2e_p95")),
                         "P99 latency (ms)": ms(g("e2e_p99")),
                         "Throughput (units/s)": ms(g("throughput_units_s"), 1),
                         "F1-score (%)": ms(g("f1")), "Tier-2 invocation (%)": ms(g("tier2_pct"), 1),
                         "Not completed (units)": ms(g("not_completed"), 0)})
        return pd.DataFrame(rows)

    # -------------------------------------------------------- Table 8
    def table8(self):
        rows = []
        sat = (self.bench or {}).get("saturation", {})
        for c in ("static", "bert_base", "lasa"):
            if c not in sat:
                continue
            gpu = self.ref_res(c, "gpu_pct_mean")
            rows.append({"Model configuration": LABELS[c],
                         "CPU utilization (%)": ms(self.ref_res(c, "cpu_pct_mean"), 1),
                         "GPU utilization (%)": ms(gpu, 1) if any(g is not None for g in gpu) else "no GPU",
                         "Peak memory (GB)": ms(self.ref_res(c, "peak_rss_gb"), 2),
                         "Model parameters (GB)": ms(self.ref_res(c, "model_parameter_memory_gb"), 3),
                         "Saturation throughput (units/s)": ms([r["segments"][0]["throughput_units_s"] for r in sat[c]], 1),
                         "CPU at saturation (%)": ms([r["resources"]["cpu_pct_mean"] for r in sat[c]], 1),
                         "Mean latency (ms)": ms(self.ref_seg(c, "e2e_mean"))})
        return pd.DataFrame(rows)

    # -------------------------------------------------------- Table 9
    def table9(self):
        rows = []
        mark = lambda b: "✓" if b else "X"
        for c in ABLATIONS:
            k = CONFIGS[c]
            rows.append({"Configuration": LABELS[c], "Tier 0": mark(k["t0"]), "Adaptive controller": mark(k["ctrl"]),
                         "Knowledge distillation": mark(k["student"] == "student_kd"), "Tier 2": mark(k["t2"]),
                         f"P95 latency (ms), mean ± SD of {len(self.ref_seg(c, 'e2e_p95'))} replays":
                             ms(self.ref_seg(c, "e2e_p95")),
                         f"F1-score (%), mean ± SD of {len(self.seeds)} seeds": ms(self.det_vals(c, "f1"))})
        return pd.DataFrame(rows)

    # -------------------------------------------------------- Table 10, S6, S13
    def table10(self):
        rows = []
        for c in ("static", "bert_base", "lasa"):
            row = {"Model": LABELS[c]}
            for k, lab in METRICS:
                row[lab] = ms(self.det_vals(c, k), _d(k))
            rows.append(row)
        return pd.DataFrame(rows)

    def table_s6(self, config):
        rows = []
        for i, s in enumerate(self.seeds):
            row = {"Run": f"Run {i + 1} (seed {s})"}
            for k, lab in METRICS:
                v = self.det["per_seed"][s][config][self.agg][k]
                row[lab] = round(v, 4 if k == "roc_auc" else 3)
            rows.append(row)
        rows.append({"Run": "Mean ± SD", **{lab: ms(self.det_vals(config, k), _d(k)) for k, lab in METRICS}})
        return pd.DataFrame(rows)

    def table_s13(self):
        rows = []
        lvl = float(self.cfg["experiments"]["ci_level"])
        for k, lab in (("accuracy", "Accuracy"), ("f1", "F1-score"), ("precision", "Precision"),
                       ("recall", "Recall"), ("roc_auc", "ROC-AUC")):
            for c in ("static", "bert_base", "lasa"):
                st = mean_sd_ci(self.det_vals(c, k), lvl)
                d = 4 if k == "roc_auc" else 3
                rows.append({"Configuration": LABELS[c], "Metric": lab, "n": st["n"], "Mean": round(st["mean"], d),
                             "SD": round(st["sd"], d) if st["n"] > 1 else None,
                             "t critical": round(st["t_crit"], 3) if st["n"] > 1 else None,
                             f"{int(lvl * 100)}% CI lower": round(st["ci_low"], d) if st["n"] > 1 else None,
                             f"{int(lvl * 100)}% CI upper": round(st["ci_high"], d) if st["n"] > 1 else None})
        return pd.DataFrame(rows)

    # -------------------------------------------------------- S1
    def table_s1(self):
        rows = []
        for c in ("static", "bert_base", "lasa"):
            f1 = np.mean(self.det_vals(c, "f1"))
            p95 = self.ref_seg(c, "e2e_p95")
            p99 = self.ref_seg(c, "e2e_p99")
            rows.append({"Configuration": LABELS[c], "F1-score (%)": round(f1, 2), "P95 latency (ms)": ms(p95),
                         "P99 latency (ms)": ms(p99),
                         "F1/P95 ratio (% per ms)": round(f1 / np.mean(p95), 3) if p95 else "n/a"})
        return pd.DataFrame(rows)

    # -------------------------------------------------------- S2 (lambda)
    def table_s2(self):
        rows = []
        for lam, reps in (self.bench or {}).get("lambda_sweep", {}).items():
            o = [r["overall"] for r in reps]
            rows.append({"EWMA smoothing factor λ": float(lam),
                         "Mean latency (ms)": ms([x["e2e_mean"] for x in o]),
                         "P95 latency (ms)": ms([x["e2e_p95"] for x in o]),
                         "F1-score (%)": ms([x["f1"] for x in o]),
                         "Tier-2 invocation (%)": ms([x["tier2_pct"] for x in o], 1),
                         "Controller changes per 1,000 intervals": ms([r["changes_per_1000_intervals"] for r in reps], 0),
                         "Control intervals": ms([r["controller_intervals"] for r in reps], 0)})
        return pd.DataFrame(rows)

    # -------------------------------------------------------- S3 (tau)
    def table_s3(self, part="test"):
        rows = []
        sw = self.det["tau_sweep"][part]
        for tau in [str(t) for t in self.cfg["experiments"]["tau_sweep"]]:
            g = lambda k: [sw[s][tau]["micro"][k] for s in self.seeds]
            rows.append({"Confidence threshold τ": float(tau), "Accuracy (%)": ms(g("accuracy")),
                         "Precision (%)": ms(g("precision")), "Recall (%)": ms(g("recall")),
                         "F1-score (%)": ms(g("f1")), "Tier-2 invocation (%)": ms(g("tier2_invocation_pct"), 2)})
        return pd.DataFrame(rows)

    # -------------------------------------------------------- S5 (transitions)
    def table_s5(self):
        rows = []
        reps = (self.bench or {}).get("transitions", [])
        if not reps:
            return pd.DataFrame()
        for k, t in enumerate(reps[0]["transitions"]):
            g = lambda key: [r["transitions"][k][key] for r in reps]
            rows.append({"Workload transition": t["transition"],
                         "Adapted in n/N replays": f"{sum(g('adapted'))}/{len(reps)}",
                         "Adaptation delay (ms)": ms(g("adaptation_delay_ms"), 0),
                         "Direction": ", ".join(sorted({str(x) for x in g("adaptation_direction") if x})) or "none",
                         "Already adapting before transition (n/N)": f"{sum(bool(x) for x in g('already_adapting_before'))}/{len(reps)}",
                         "P95 latency after adaptation (ms)": ms(g("post_adaptation_p95_ms")),
                         "Recovered in n/N replays": f"{sum(g('recovered'))}/{len(reps)}",
                         "Recovery time (ms)": ms(g("recovery_time_ms"), 0),
                         "Controller changes in segment": ms(g("controller_changes_in_segment"), 1)})
        return pd.DataFrame(rows)

    # -------------------------------------------------------- S8 (partitions)
    def table_s8(self):
        rows = []
        for d in self.dss:
            m = self.manifests[d]
            for p, lab in (("train", "Training"), ("val", "Validation"), ("test", "Testing (known)"),
                           ("holdout", "Unseen-family holdout")):
                q = m["partitions"][p]
                rows.append({"Dataset": DS_LABEL[d], "Partition": lab, "Benign": q["benign"],
                             "Malicious": q["malicious"], "Total": q["n"], "Partition id (SHA-256/16)": q["partition_id"]})
        return pd.DataFrame(rows)

    def table_holdout(self):
        rows = []
        for d in self.dss:
            m = self.manifests[d]
            for fam, n in (m["partitions"]["holdout"]["families"] or {}).items():
                avail = next((r["count"] for r in m["family_counts"] if r["family"] == fam), None)
                rows.append({"Dataset": DS_LABEL[d], "Held-out family / attack category": fam,
                             "Samples available": avail, "Samples evaluated": n,
                             "Split seed": m["split_seed"],
                             "Holdout partition id": m["partitions"]["holdout"]["partition_id"]})
        return pd.DataFrame(rows)

    # -------------------------------------------------------- S9 (architecture)
    def table_s9(self):
        t, s = self.cfg["teacher"], self.cfg["student"]
        info_t = self.train_info(self.dss[0], self.seeds[0], "teacher")
        info_s = self.train_info(self.dss[0], self.seeds[0], "student_kd")
        rows = [("Initialisation", t["init_from"], s["init_from"]),
                ("Encoder layers", t["num_layers"], s["num_layers"]),
                ("Hidden dimension", t["hidden_size"], s["hidden_size"]),
                ("Attention heads", t["num_heads"], s["num_heads"]),
                ("Attention head dimension", t["hidden_size"] // t["num_heads"], s["hidden_size"] // s["num_heads"]),
                ("Feed-forward dimension", t["intermediate_size"], s["intermediate_size"]),
                ("Max sequence length", self.cfg["tokenizer"]["max_seq_len"], self.cfg["tokenizer"]["max_seq_len"]),
                ("Activation / dropout", f"{t['activation']} / {t['dropout']}", f"{s['activation']} / {s['dropout']}"),
                (f"Parameters ({DS_LABEL[self.dss[0]]})", f"{info_t['parameters']:,}", f"{info_s['parameters']:,}"),
                ("Optimiser / LR / batch", f"AdamW / {t['lr']} / {t['batch_size']}", f"AdamW / {s['lr']} / {s['batch_size']}"),
                ("Max epochs / patience", f"{t['epochs']} / {t['patience']}", f"{s['epochs']} / {s['patience']}"),
                ("Loss", "cross-entropy", f"β·CE + (1-β)·T²·KL, β={self.cfg['distillation']['beta']}, "
                                          f"T={self.cfg['distillation']['temperature']}")]
        return pd.DataFrame(rows, columns=["Parameter", "Teacher (BERT-base)", "Student (Tier 1)"])

    def table_training(self):
        rows = []
        for d in self.dss:
            for s in self.seeds:
                for comp in ("teacher", "student_kd", "student_ce"):
                    i = self.train_info(d, s, comp)
                    rows.append({"Dataset": DS_LABEL[d], "Seed": int(s), "Model": comp,
                                 "Epochs run": len(i["history"]), "Best epoch": i["best_epoch"],
                                 "Best val loss": round(i["best_val_loss"], 5),
                                 "Calibration temperature": round(i["temperature"], 4),
                                 "Train time (s)": round(i["train_seconds"], 1)})
        return pd.DataFrame(rows)

    def table_tokens(self):
        rows = []
        for d in self.dss:
            lay = self.train_info(d, self.seeds[0], "student_kd")["layout"]
            pre = self.manifests[d]["preprocessing"]
            rows.append({"Dataset": DS_LABEL[d], "Raw features": pre["n_features_in"],
                         "Features after preprocessing": lay["n_features"],
                         "Dropped (constant on train)": len(pre["dropped_constant"]),
                         "log1p-transformed": pre["log_transformed"],
                         "Features per token (chunk)": lay["chunk"], "Feature tokens": lay["n_tokens"],
                         "Sequence length ([CLS]+tokens)": lay["seq_len"], "Zero-pad slots": lay["pad"],
                         "Max sequence length": lay["max_seq_len"], "Truncation": "none"})
        return pd.DataFrame(rows)

    def table_tier0(self):
        rows = []
        for d in self.dss:
            i = self.train_info(d, self.seeds[0], "tier0")
            for g in i["threshold_selection_on_validation"]:
                rows.append({"Dataset": DS_LABEL[d], "Benign-confidence threshold": g["t_benign"],
                             "Validation false-allow rate (%)": round(100 * g["val_false_allow_rate"], 3),
                             "Validation units resolved at Tier 0 (%)": round(100 * g["val_resolved_frac"], 2),
                             "Selected": g["t_benign"] == i["t_benign_selected"]})
        return pd.DataFrame(rows)

    def table_confusion(self, config="lasa"):
        rows = []
        for d in self.dss + ["micro"]:
            tot = {k: 0 for k in ("tn", "fp", "fn", "tp")}
            for s in self.seeds:
                r = self.det["per_seed"][s][config]
                m = r["datasets"][d] if d in self.dss else r["micro"]
                for k in tot:
                    tot[k] += m[k]
            rows.append({"Dataset": DS_LABEL.get(d, "Pooled (micro)"), "TN": tot["tn"], "FP": tot["fp"],
                         "FN": tot["fn"], "TP": tot["tp"], "Seeds summed": len(self.seeds),
                         "TPR (%)": round(100 * tot["tp"] / max(tot["tp"] + tot["fn"], 1), 3),
                         "FPR (%)": round(100 * tot["fp"] / max(tot["fp"] + tot["tn"], 1), 3)})
        return pd.DataFrame(rows)

    def table_s10(self):
        rows = []
        for c in ABLATIONS:
            for i, s in enumerate(self.seeds):
                rows.append({"Configuration": LABELS[c], "Kind": "offline detection", "Run": f"seed {s}",
                             "F1-score (%)": round(self.det["per_seed"][s][c][self.agg]["f1"], 3)})
            for i, r in enumerate((self.bench or {}).get("reference", {}).get(c, [])):
                sg = r["segments"][0]
                rows.append({"Configuration": LABELS[c], "Kind": "workload replay", "Run": f"replay {i + 1}",
                             "F1-score (%)": round(sg["f1"], 3) if sg["f1"] == sg["f1"] else None,
                             "Mean latency (ms)": round(sg["e2e_mean"], 2), "P95 latency (ms)": round(sg["e2e_p95"], 2),
                             "P99 latency (ms)": round(sg["e2e_p99"], 2)})
        return pd.DataFrame(rows)

    def table_s11(self):
        rows = []
        w = self.cfg["workload"]
        for c, v in w["conditions"].items():
            reps = (self.bench or {}).get("workloads", {}).get(c, [])
            dur = [r["segments"][0]["duration_s"] for r in reps]
            off = [r["segments"][0]["offered_units"] for r in reps]
            rows.append({"Workload condition": c.replace("_", " "), "Arrival rate (units/s)": v["rate"],
                         "Configured duration (s)": v["duration"], "Duration scale": w["duration_scale"],
                         "Executed duration (s)": ms(dur, 1), "Generated units": ms(off, 0),
                         "Arrival process": w["arrival_process"]})
        return pd.DataFrame(rows)

    def table_s12(self):
        c = self.cfg["controller"]
        budget = (self.bench or {}).get("settings", {}).get("latency_budget_ms", c["latency_budget_ms"])
        rows = [("EWMA smoothing factor", "λ", c["ewma_lambda"]), ("Tier-1 confidence threshold (initial)", "τ", c["tau_init"]),
                ("Latency budget (ms)", "L_max", budget), ("Hysteresis margin (ms)", "H", c["hysteresis_ms"]),
                ("Confidence threshold adjustment", "Δτ", c["delta_tau"]), ("Novelty threshold adjustment", "Δe", c["delta_e"]),
                ("Confidence threshold range", "[τ_min, τ_max]", f"[{c['tau_min']}, {c['tau_max']}]"),
                ("Novelty-escalation threshold (initial)", "e", c["e_init"]),
                ("Novelty threshold range", "[e_min, e_max]", f"[{c['e_min']}, {c['e_max']}]"),
                ("Controller evaluation interval (s)", "—", c["interval_s"]),
                ("Latency signal", "—", c["latency_signal"]),
                ("Recovery criterion (stable intervals)", "—", c["settle_intervals"]),
                ("Escalation rule", "—", "Tier 2 if max(p,1-p) < τ or novelty > e")]
        return pd.DataFrame(rows, columns=["Parameter", "Symbol", "Value"])

    def table_s14(self, env):
        w = self.cfg["workload"]
        s = (self.bench or {}).get("settings", {})
        rows = [("Processor", env.get("cpu_name", env.get("processor"))),
                ("Cores / threads", f"{env['cpu_physical_cores']} / {env['cpu_logical_cores']}"),
                ("GPU", env.get("gpu", "none (CPU inference)")), ("System memory (GB)", env["ram_gb"]),
                ("Operating system", env["os"]), ("Python", env["python"]),
                ("PyTorch", env["packages"]["torch"]), ("Transformers", env["packages"]["transformers"]),
                ("CUDA", env.get("cuda_version") or "n/a"),
                ("Inference batch size (units)", w["batch_size"]), ("Concurrent workers", w["workers"]),
                ("Warm-up units (discarded)", w["warmup_units"]), ("Repetitions per measurement", w["repetitions"]),
                ("Replay datasets / partitions", f"{', '.join(w['replay_datasets'])} / {w['replay_partition']}"),
                ("Arrival process", w["arrival_process"]),
                ("Resource sampling", s.get("resource_sampling", "")),
                ("Latency definition", "end-to-end = completion − scheduled arrival (queue + service)"),
                ("Throughput definition", "units completed within the segment / segment duration")]
        return pd.DataFrame(rows, columns=["Parameter", "Value"])

    def table2_measured(self):
        if not self.bench:
            return pd.DataFrame()
        rows = []
        import glob
        units = [pd.read_csv(f) for f in glob.glob(str(run_dir(self.cfg, "benchmark") / "ref_lasa_r*_units.csv.gz"))]
        if not units:
            return pd.DataFrame()
        u = pd.concat(units)
        for t, comp, col in ((0, "GBDT + heuristic envelope + Mahalanobis anomaly", "t0_ms"),
                             (1, "Distilled 4-layer transformer + novelty score", "t1_ms"),
                             (2, "BERT-base teacher re-inspection + probability fusion", "t2_ms")):
            sub = u[u.tier >= t] if t < 2 else u[u.tier == 2]
            x = sub[col][sub[col] > 0]
            rows.append({"Tier": f"Tier {t}", "Implemented component": comp,
                         "Units reaching tier (%)": round(100 * len(sub) / len(u), 2),
                         "Units resolved at tier (%)": round(100 * (u.tier == t).mean(), 2),
                         "Measured stage time mean (ms)": round(x.mean(), 2) if len(x) else None,
                         "Measured stage time P95 (ms)": round(np.percentile(x, 95), 2) if len(x) else None})
        return pd.DataFrame(rows)
