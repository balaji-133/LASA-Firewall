"""Figures 2-13 and S1-S4 (+ diagnostic figures), each saved as an individual PNG.

Reviewer figure requests implemented here:
 1. ROC-AUC plotted on a percentage scale is labelled "ROC-AUC (%)".
 2. Fig. 4B: P95/P99 (ms, left axis) separated from the F1/P95 ratio (% per ms, right axis).
 3. EWMA smoothing factor labelled λ (not α) everywhere.
 4. Ablation figures state how many runs each bar summarises.
 5./6. Fig. 13 and S3/S4 are drawn from the same data as Table 10 and Table 7.
 7. Upper-case panel letters (A, B, C, D), axis labels with units.
"""
from __future__ import annotations

import glob

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..config import run_dir
from ..pipeline.cascade import ABLATIONS, LABELS, PRINCIPAL
from .tables import DS_LABEL

PALETTE = ["#2f6db3", "#e07b39", "#3a9e6f", "#b8476b", "#7d5fb2", "#8c8c3a", "#4fa3b8", "#a0522d"]
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 300, "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25, "axes.axisbelow": True})


def _panel(ax, letter):
    ax.text(-0.12, 1.06, letter, transform=ax.transAxes, fontsize=13, fontweight="bold", va="bottom")


def _mean_sd(vals):
    v = np.array([x for x in vals if x is not None and x == x], dtype=float)
    if len(v) == 0:
        return np.nan, 0.0
    return v.mean(), (v.std(ddof=1) if len(v) > 1 else 0.0)


def _bars(ax, groups, series, values, errs=None, ylabel="", fmt="{:.1f}"):
    n = len(series)
    x = np.arange(len(groups))
    w = 0.8 / n
    for i, s in enumerate(series):
        vals = [values[s][g] for g in groups]
        e = [errs[s][g] for g in groups] if errs else None
        b = ax.bar(x + (i - (n - 1) / 2) * w, vals, w, yerr=e, capsize=2, label=s, color=PALETTE[i % len(PALETTE)])
        for r, v in zip(b, vals):
            if v == v:
                ax.annotate(fmt.format(v), (r.get_x() + r.get_width() / 2, r.get_height()), ha="center",
                            va="bottom", fontsize=7, xytext=(0, 2), textcoords="offset points")
    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=8)
    ax.set_ylabel(ylabel)


class Figures:
    def __init__(self, R, cfg):
        self.R, self.cfg = R, cfg
        self.out = run_dir(cfg, "results", "figures")
        self.files = {}
        b = (R.bench or {}).get("settings", {}).get("latency_budget_ms", cfg["controller"]["latency_budget_ms"])
        try:
            self.budget = float(b)
        except (TypeError, ValueError):
            self.budget = float("nan")

    def bline(self, ax):
        if self.budget == self.budget:
            ax.axhline(self.budget, ls="--", c="k", lw=1, label=f"Latency budget {self.budget:g} ms")

    def save(self, fig, name, caption):
        p = self.out / f"{name}.png"
        fig.tight_layout()
        fig.savefig(p, bbox_inches="tight")
        plt.close(fig)
        self.files[name] = {"path": p, "caption": caption}

    def det(self, c, k, scope=None):
        return _mean_sd(self.R.det_vals(c, k, scope))

    # ---------------------------------------------------------------- Fig 2
    def fig2(self):
        metrics = [("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"), ("f1", "F1-score"),
                   ("roc_auc", "ROC-AUC (%)"), ("unseen_tpr", "Unseen-family TPR")]
        vals, errs = {}, {}
        for c in PRINCIPAL:
            vals[LABELS[c]], errs[LABELS[c]] = {}, {}
            for k, lab in metrics:
                m, s = self.det(c, k)
                f = 100 if k == "roc_auc" else 1
                vals[LABELS[c]][lab], errs[LABELS[c]][lab] = m * f, s * f
        fig, ax = plt.subplots(figsize=(10, 4.2))
        _bars(ax, [m[1] for m in metrics], [LABELS[c] for c in PRINCIPAL], vals, errs, "Value (%)")
        ax.set_title(f"Detection performance (mean ± SD, n = {len(self.R.seeds)} seeds; ROC-AUC shown ×100)")
        ax.legend(fontsize=8, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.32))
        self.save(fig, "Figure_02_detection", "Detection performance of the evaluated configurations.")

    # ---------------------------------------------------------------- Fig 3
    def fig3(self):
        keys = [("e2e_mean", "Mean"), ("e2e_p95", "P95"), ("e2e_p99", "P99")]
        vals, errs = {}, {}
        for k, lab in keys:
            vals[lab], errs[lab] = {}, {}
            for c in PRINCIPAL:
                vals[lab][LABELS[c]], errs[lab][LABELS[c]] = _mean_sd(self.R.ref_seg(c, k))
        fig, ax = plt.subplots(figsize=(8.5, 4.2))
        _bars(ax, [LABELS[c] for c in PRINCIPAL], [k[1] for k in keys], vals, errs, "Latency (ms)")
        ax.set_yscale("log")
        self.bline(ax)
        ax.set_title(f"End-to-end inference latency, {self.cfg['workload']['reference_condition']} workload "
                     f"(mean ± SD of {len(self.R.ref_seg('lasa', 'e2e_p95'))} replays)")
        ax.legend(fontsize=8)
        self.save(fig, "Figure_03_latency", "Inference latency of the evaluated configurations.")

    # ---------------------------------------------------------------- Fig 4
    def fig4(self):
        cs = ["static", "bert_base", "lasa"]
        fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2))
        f1 = [self.det(c, "f1") for c in cs]
        a.bar([LABELS[c] for c in cs], [m for m, _ in f1], yerr=[s for _, s in f1], color=PALETTE[:3], capsize=3)
        a.set_ylabel("F1-score (%)")
        lo = min(m for m, _ in f1)
        a.set_ylim(max(0, lo - 5), 100)
        a.tick_params(axis="x", labelsize=8)
        _panel(a, "A")
        x = np.arange(len(cs))
        p95 = [_mean_sd(self.R.ref_seg(c, "e2e_p95"))[0] for c in cs]
        p99 = [_mean_sd(self.R.ref_seg(c, "e2e_p99"))[0] for c in cs]
        b.bar(x - 0.2, p95, 0.4, label="P95 latency (ms)", color=PALETTE[0])
        b.bar(x + 0.2, p99, 0.4, label="P99 latency (ms)", color=PALETTE[1])
        b.set_ylabel("Latency (ms)")
        b.set_xticks(x)
        b.set_xticklabels([LABELS[c] for c in cs], fontsize=8)
        b2 = b.twinx()
        ratio = [m[0] / p if p else np.nan for m, p in zip(f1, p95)]
        b2.plot(x, ratio, "ko-", label="F1/P95 ratio (% per ms)")
        b2.set_ylabel("F1/P95 efficiency ratio (% per ms)")
        b2.grid(False)
        h1, l1 = b.get_legend_handles_labels()
        h2, l2 = b2.get_legend_handles_labels()
        b.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper left")
        _panel(b, "B")
        self.save(fig, "Figure_04_tradeoff", "Detection performance versus latency; ratio = F1 (%) / P95 (ms).")

    # ---------------------------------------------------------------- Fig 5
    def fig5(self):
        mets = [("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"), ("f1", "F1-score")]
        fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [2.2, 1]})
        vals, errs = {}, {}
        for d in self.R.dss:
            vals[DS_LABEL[d]], errs[DS_LABEL[d]] = {}, {}
            for k, lab in mets:
                vals[DS_LABEL[d]][lab], errs[DS_LABEL[d]][lab] = self.det("lasa", k, d)
        _bars(a, [m[1] for m in mets], [DS_LABEL[d] for d in self.R.dss], vals, errs, "Value (%)")
        a.legend(fontsize=8)
        _panel(a, "A")
        au = [self.det("lasa", "roc_auc", d) for d in self.R.dss]
        b.bar([DS_LABEL[d] for d in self.R.dss], [m for m, _ in au], yerr=[s for _, s in au], color=PALETTE[:3], capsize=3)
        b.set_ylabel("ROC-AUC")
        b.set_ylim(max(0, min(m for m, _ in au) - 0.05), 1.0)
        b.tick_params(axis="x", labelsize=8)
        _panel(b, "B")
        self.save(fig, "Figure_05_datasets", "Dataset-wise classification performance of LASA-Firewall.")

    # ---------------------------------------------------------------- Fig 6 / S3 / S4
    def _wl(self):
        wl = (self.R.bench or {}).get("workloads", {})
        conds = list(wl)
        get = lambda k: [_mean_sd([r["segments"][0][k] for r in wl[c]]) for c in conds]
        return conds, get

    def fig6(self):
        conds, get = self._wl()
        if not conds:
            return
        lab = [c.replace("_", "\n") for c in conds]
        x = np.arange(len(conds))
        fig, ax = plt.subplots(2, 2, figsize=(11, 7.5))
        for k, (key, name) in enumerate((("e2e_mean", "Mean"), ("e2e_p95", "P95"), ("e2e_p99", "P99"))):
            v = get(key)
            ax[0, 0].errorbar(x, [m for m, _ in v], [s for _, s in v], marker="o", capsize=3, label=name)
        self.bline(ax[0, 0])
        ax[0, 0].set_ylabel("Latency (ms)")
        ax[0, 0].set_yscale("log")
        ax[0, 0].legend(fontsize=8)
        thr = get("throughput_units_s")
        rate = [self.cfg["workload"]["conditions"][c]["rate"] for c in conds]
        ax[0, 1].bar(x, [m for m, _ in thr], yerr=[s for _, s in thr], color=PALETTE[2], capsize=3, label="Completed")
        ax[0, 1].plot(x, rate, "k^--", label="Configured arrival rate")
        ax[0, 1].set_ylabel("Units / s")
        ax[0, 1].legend(fontsize=8)
        f1 = get("f1")
        ax[1, 0].errorbar(x, [m for m, _ in f1], [s for _, s in f1], marker="s", c=PALETTE[3], capsize=3)
        ax[1, 0].set_ylabel("F1-score (%)")
        t2 = get("tier2_pct")
        ax[1, 1].bar(x, [m for m, _ in t2], yerr=[s for _, s in t2], color=PALETTE[4], capsize=3)
        ax[1, 1].set_ylabel("Tier-2 invocation (%)")
        for a, L in zip(ax.flat, "ABCD"):
            a.set_xticks(x)
            a.set_xticklabels(lab, fontsize=8)
            _panel(a, L)
        self.save(fig, "Figure_06_workloads", "LASA-Firewall under the five workload conditions (same data as Table 7).")
        # S3 / S4 drawn from identical numbers
        fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4))
        a.bar(x, [m for m, _ in thr], yerr=[s for _, s in thr], color=PALETTE[2], capsize=3)
        a.set_ylabel("Throughput (units/s)")
        b.errorbar(x, [m for m, _ in f1], [s for _, s in f1], marker="s", capsize=3, c=PALETTE[3])
        b.set_ylabel("F1-score (%)")
        for ax_, L in ((a, "A"), (b, "B")):
            ax_.set_xticks(x); ax_.set_xticklabels(lab, fontsize=8); _panel(ax_, L)
        self.save(fig, "Figure_S3_throughput_f1", "Throughput and F1 under varying workloads (identical data to Table 7).")
        fig, a = plt.subplots(figsize=(7, 4))
        for key, name in (("e2e_mean", "Mean"), ("e2e_p95", "P95"), ("e2e_p99", "P99")):
            v = get(key)
            a.errorbar(x, [m for m, _ in v], [s for _, s in v], marker="o", capsize=3, label=name)
        self.bline(a)
        a.set_yscale("log"); a.set_ylabel("Latency (ms)"); a.set_xticks(x); a.set_xticklabels(lab, fontsize=8)
        a.legend(fontsize=8)
        self.save(fig, "Figure_S4_latency_workloads", "Latency across workload conditions (identical data to Table 7).")

    # ---------------------------------------------------------------- Fig 7
    def fig7(self):
        cs = [c for c in ("static", "bert_base", "lasa") if c in (self.R.bench or {}).get("saturation", {})]
        if not cs:
            return
        names = [LABELS[c] for c in cs]
        fig, ax = plt.subplots(2, 2, figsize=(11, 7.5))
        cpu = [_mean_sd(self.R.ref_res(c, "cpu_pct_mean")) for c in cs]
        gpu = [_mean_sd(self.R.ref_res(c, "gpu_pct_mean")) for c in cs]
        x = np.arange(len(cs))
        ax[0, 0].bar(x - 0.2, [m for m, _ in cpu], 0.4, yerr=[s for _, s in cpu], label="CPU", color=PALETTE[0], capsize=3)
        if not all(np.isnan(m) for m, _ in gpu):
            ax[0, 0].bar(x + 0.2, [m for m, _ in gpu], 0.4, label="GPU", color=PALETTE[1])
        else:
            ax[0, 0].text(0.5, 0.92, "no GPU on this machine", transform=ax[0, 0].transAxes, ha="center", fontsize=8)
        ax[0, 0].set_ylabel("Utilisation (%)"); ax[0, 0].legend(fontsize=8)
        mem = [_mean_sd(self.R.ref_res(c, "peak_rss_gb")) for c in cs]
        ax[0, 1].bar(x, [m for m, _ in mem], yerr=[s for _, s in mem], color=PALETTE[2], capsize=3)
        ax[0, 1].set_ylabel("Peak process memory (GB)")
        sat = [_mean_sd([r["segments"][0]["throughput_units_s"] for r in self.R.bench["saturation"][c]]) for c in cs]
        ax[1, 0].bar(x, [m for m, _ in sat], yerr=[s for _, s in sat], color=PALETTE[3], capsize=3)
        ax[1, 0].set_ylabel("Saturation throughput (units/s)")
        lat = [_mean_sd(self.R.ref_seg(c, "e2e_mean")) for c in cs]
        ax[1, 1].bar(x, [m for m, _ in lat], yerr=[s for _, s in lat], color=PALETTE[4], capsize=3)
        ax[1, 1].set_ylabel("Mean latency (ms)"); ax[1, 1].set_yscale("log")
        for a, L in zip(ax.flat, "ABCD"):
            a.set_xticks(x); a.set_xticklabels(names, fontsize=8); _panel(a, L)
        self.save(fig, "Figure_07_resources", "Computational resource utilisation and processing performance.")

    # ---------------------------------------------------------------- Fig 8 / S2
    def fig8(self):
        sw = (self.R.bench or {}).get("lambda_sweep", {})
        if not sw:
            return
        lams = sorted(sw, key=float)
        x = [float(l) for l in lams]
        g = lambda f: [_mean_sd([f(r) for r in sw[l]]) for l in lams]
        series = [("Mean latency (ms)", g(lambda r: r["overall"]["e2e_mean"])),
                  ("P95 latency (ms)", g(lambda r: r["overall"]["e2e_p95"])),
                  ("F1-score (%)", g(lambda r: r["overall"]["f1"])),
                  ("Controller changes per 1,000 intervals", g(lambda r: r["changes_per_1000_intervals"]))]
        fig, ax = plt.subplots(2, 2, figsize=(10, 7))
        for a, (lab, v), L in zip(ax.flat, series, "ABCD"):
            a.errorbar(x, [m for m, _ in v], [s for _, s in v], marker="o", capsize=3)
            a.axvline(self.cfg["controller"]["ewma_lambda"], ls="--", c="grey", lw=1)
            a.set_xlabel("EWMA smoothing factor λ"); a.set_ylabel(lab); _panel(a, L)
        self.save(fig, "Figure_08_lambda", "Sensitivity to the EWMA smoothing factor λ (dashed: configured λ).")
        self.files["Figure_S2_lambda"] = self.files["Figure_08_lambda"]

    # ---------------------------------------------------------------- Fig 9
    def fig9(self):
        sw = self.R.det["tau_sweep"]["test"]
        taus = [str(t) for t in self.cfg["experiments"]["tau_sweep"]]
        x = [float(t) for t in taus]
        fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2))
        for k, lab in (("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"), ("f1", "F1-score")):
            v = [_mean_sd([sw[s][t]["micro"][k] for s in self.R.seeds]) for t in taus]
            a.errorbar(x, [m for m, _ in v], [s for _, s in v], marker="o", capsize=3, label=lab)
        a.set_xlabel("Confidence threshold τ"); a.set_ylabel("Value (%)"); a.legend(fontsize=8)
        v = [_mean_sd([sw[s][t]["micro"]["tier2_invocation_pct"] for s in self.R.seeds]) for t in taus]
        b.errorbar(x, [m for m, _ in v], [s for _, s in v], marker="s", capsize=3, c=PALETTE[4])
        b.set_xlabel("Confidence threshold τ"); b.set_ylabel("Tier-2 invocation (%)")
        for ax_ in (a, b):
            ax_.axvline(self.cfg["controller"]["tau_init"], ls="--", c="r", lw=1)
        _panel(a, "A"); _panel(b, "B")
        self.save(fig, "Figure_09_tau", "Confidence-threshold sensitivity (test partition, e fixed at its initial value).")

    # ---------------------------------------------------------------- Fig 10/11
    def fig10_11(self):
        names = [LABELS[c] for c in ABLATIONS]
        v = [_mean_sd(self.R.ref_seg(c, "e2e_p95")) for c in ABLATIONS]
        n = len(self.R.ref_seg("lasa", "e2e_p95"))
        fig, a = plt.subplots(figsize=(9, 4))
        a.bar(names, [m for m, _ in v], yerr=[s for _, s in v], color=PALETTE[0], capsize=3)
        a.set_ylabel("P95 latency (ms)"); a.tick_params(axis="x", labelsize=8, rotation=15)
        a.set_title(f"Ablation: P95 latency (mean ± SD of {n} replays per configuration)")
        self.save(fig, "Figure_10_ablation_p95", "P95 latency across ablation configurations.")
        v = [self.det(c, "f1") for c in ABLATIONS]
        fig, a = plt.subplots(figsize=(9, 4))
        a.bar(names, [m for m, _ in v], yerr=[s for _, s in v], color=PALETTE[2], capsize=3)
        a.set_ylim(max(0, min(m for m, _ in v) - 5), 100)
        a.set_ylabel("F1-score (%)"); a.tick_params(axis="x", labelsize=8, rotation=15)
        a.set_title(f"Ablation: F1-score (mean ± SD of {len(self.R.seeds)} seeds per configuration)")
        self.save(fig, "Figure_11_ablation_f1", "F1-score across ablation configurations.")

    # ---------------------------------------------------------------- Fig 12 / S1
    def fig12(self):
        df = self.R.table_s5()
        reps = (self.R.bench or {}).get("transitions", [])
        if df.empty:
            return
        tr = [t["transition"] for t in reps[0]["transitions"]]
        g = lambda k: [_mean_sd([r["transitions"][i][k] for r in reps]) for i in range(len(tr))]
        x = np.arange(len(tr))
        fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2))
        ad, rc = g("adaptation_delay_ms"), g("recovery_time_ms")
        a.bar(x - 0.2, [m for m, _ in ad], 0.4, yerr=[s for _, s in ad], label="Adaptation delay", capsize=3)
        a.bar(x + 0.2, [m for m, _ in rc], 0.4, yerr=[s for _, s in rc], label="Recovery time", capsize=3)
        a.set_ylabel("Time after transition (ms)"); a.legend(fontsize=8)
        p = g("post_adaptation_p95_ms")
        b.bar(x, [m for m, _ in p], yerr=[s for _, s in p], color=PALETTE[2], capsize=3)
        self.bline(b); b.legend(fontsize=8)
        b.set_ylabel("P95 latency after adaptation (ms)"); b.set_yscale("log")
        for ax_, L in ((a, "A"), (b, "B")):
            ax_.set_xticks(x); ax_.set_xticklabels([t.replace(" -> ", "→\n") for t in tr], fontsize=8); _panel(ax_, L)
        self.save(fig, "Figure_12_transitions", "Controller response to workload transitions (missing bars = no adaptation / not recovered).")
        self.files["Figure_S1_transitions"] = self.files["Figure_12_transitions"]

    def fig_controller_timeline(self):
        f = sorted(glob.glob(str(run_dir(self.cfg, "benchmark") / "trans_r0_controller_log.csv")))
        if not f:
            return
        log = pd.read_csv(f[0])
        fig, ax = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
        ax[0].plot(log.t_s, log.observed_p95_ms, ".", ms=3, label="Observed P95 per interval")
        ax[0].plot(log.t_s, log.ewma_ms, "-", label="EWMA estimate L̂")
        self.bline(ax[0])
        if self.budget == self.budget:
            ax[0].axhline(self.budget - self.cfg["controller"]["hysteresis_ms"], ls=":", c="k", lw=1, label="Budget − H")
        ax[0].set_yscale("log"); ax[0].set_ylabel("Latency (ms)"); ax[0].legend(fontsize=7, ncol=4)
        ax[1].step(log.t_s, log.tau, where="post", label="τ"); ax[1].step(log.t_s, log.e, where="post", label="e")
        ax[1].set_ylabel("Threshold"); ax[1].legend(fontsize=8)
        ax[2].plot(log.t_s, log.queue_len, c=PALETTE[3]); ax[2].set_ylabel("Queue length (units)")
        ax[2].set_xlabel("Time since start (s)")
        for i, (seg, grp) in enumerate(log.groupby("segment", sort=False)):
            for a in ax:
                a.axvline(grp.t_s.min(), c="grey", lw=0.6, alpha=0.6)
            ax[0].text(grp.t_s.min(), ax[0].get_ylim()[1], str(seg), fontsize=7, va="top")
        for a, L in zip(ax, "ABC"):
            _panel(a, L)
        self.save(fig, "Figure_S5_controller_timeline", "Timestamped controller log of the transition replay (run 1).")

    # ---------------------------------------------------------------- Fig 13
    def fig13(self):
        cs = ["static", "bert_base", "lasa"]
        mets = [("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"), ("f1", "F1-score")]
        vals, errs = {}, {}
        for c in cs:
            vals[LABELS[c]], errs[LABELS[c]] = {}, {}
            for k, lab in mets:
                vals[LABELS[c]][lab], errs[LABELS[c]][lab] = self.det(c, k)
        fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [2.2, 1]})
        _bars(a, [m[1] for m in mets], [LABELS[c] for c in cs], vals, errs, "Value (%)")
        a.legend(fontsize=8); _panel(a, "A")
        au = [self.det(c, "roc_auc") for c in cs]
        b.bar([LABELS[c] for c in cs], [m for m, _ in au], yerr=[s for _, s in au], color=PALETTE[:3], capsize=3)
        b.set_ylim(max(0, min(m for m, _ in au) - 0.05), 1.0); b.set_ylabel("ROC-AUC")
        b.tick_params(axis="x", labelsize=7); _panel(b, "B")
        fig.suptitle(f"Mean ± sample SD over n = {len(self.R.seeds)} independent runs (same data as Table 10 / S6)", fontsize=9)
        self.save(fig, "Figure_13_runs", "Classification performance across independent runs.")

    def fig_roc(self):
        from sklearn.metrics import roc_curve
        fig, ax = plt.subplots(1, len(self.R.dss), figsize=(4 * len(self.R.dss), 3.8))
        ax = np.atleast_1d(ax)
        s = self.R.seeds[0]
        for a, d, L in zip(ax, self.R.dss, "ABC"):
            f = run_dir(self.cfg, "results", "predictions") / f"{d}_seed{s}_lasa.csv.gz"
            p = pd.read_csv(f)
            p = p[p.partition == "test"]
            for col, lab in (("final_score", "LASA-Firewall"), ("tier1_p", "Static transformer"),
                             ("teacher_p", "BERT-base"), ("tier0_p_mal", "Tier 0")):
                fpr, tpr, _ = roc_curve(p.label, p[col])
                a.plot(fpr, tpr, label=lab, lw=1.2)
            a.plot([0, 1], [0, 1], "k:", lw=0.8)
            a.set_title(DS_LABEL[d]); a.set_xlabel("False-positive rate"); a.set_ylabel("True-positive rate")
            a.legend(fontsize=7); _panel(a, L)
        self.save(fig, "Figure_S6_roc", f"ROC curves on the test partitions (seed {s}).")

    def all(self, logger=None):
        offline = (self.fig2, self.fig5, self.fig9, self.fig13, self.fig_roc)
        online = (self.fig3, self.fig4, self.fig6, self.fig7, self.fig8, self.fig10_11, self.fig12,
                  self.fig_controller_timeline)
        for f in offline + (online if self.R.bench else ()):
            try:
                f()
            except Exception as e:                      # one bad figure must not stop the report
                plt.close("all")
                if logger:
                    logger.warning(f"[report] figure {f.__name__} failed: {e!r}")
        if not self.R.bench and logger:
            logger.warning("[report] no benchmark results - latency/workload figures skipped")
        return self.files
