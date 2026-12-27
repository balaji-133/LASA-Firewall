"""Stage 3 - evaluate: offline detection metrics from the cached per-sample outputs.

Aggregation across datasets (reviewer comment on Tables 4, 6, 10):
  * micro  = all test predictions of EMBER, CIC-MalMem-2022 and CICIDS2017 pooled
             into one set; accuracy/precision/recall/F1 from the pooled confusion
             matrix; ROC-AUC from the pooled prediction scores;
  * macro  = unweighted mean of the three per-dataset metrics.
  Unseen-family TPR = fraction of held-out-family malicious samples labelled malicious
  (pooled for micro, averaged for macro); FPR is measured on the benign test pool.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import run_dir
from ..evaluation.metrics import classification
from ..pipeline.cascade import ABLATIONS, CONFIGS, PRINCIPAL, route
from ..utils import load_json, save_json
from .prepare import load_processed
from .train import _paths

COMPONENTS = ("tier0", "teacher", "student_kd", "student_ce")


def load_cache(cfg, ds, seed):
    c = {}
    for comp in COMPONENTS:
        z = np.load(_paths(cfg, ds, seed, comp)[0], allow_pickle=True)
        c[comp] = {k: z[k] for k in z.files if k != "train_logits"}
        c[comp + "_info"] = load_json(_paths(cfg, ds, seed, comp)[1])
    c["fusion"] = load_json(_paths(cfg, ds, seed, "fusion")[1])
    return c


def _eval_config(c, labels, name, tau, e, thr, part="test"):
    pred, score, tier = route(c, part, name, tau, e, thr)
    m = classification(labels[f"y_{part}"], pred, score)
    m["tier0_resolved_pct"] = 100 * float((tier == 0).mean())
    m["tier2_invocation_pct"] = 100 * float((tier == 2).mean())
    hp, _, _ = route(c, "holdout", name, tau, e, thr)
    m["unseen_tpr"] = 100 * float(hp.mean()) if len(hp) else float("nan")
    m["n_holdout"] = int(len(hp))
    return m, (pred, score, tier, hp)


def _pool(per_ds: dict, labels: dict, raw: dict) -> dict:
    """micro + macro aggregate over datasets."""
    y = np.concatenate([labels[d]["y_test"] for d in per_ds])
    pred = np.concatenate([raw[d][0] for d in per_ds])
    score = np.concatenate([raw[d][1] for d in per_ds])
    tier = np.concatenate([raw[d][2] for d in per_ds])
    hp = np.concatenate([raw[d][3] for d in per_ds])
    micro = classification(y, pred, score)
    micro["tier0_resolved_pct"] = 100 * float((tier == 0).mean())
    micro["tier2_invocation_pct"] = 100 * float((tier == 2).mean())
    micro["unseen_tpr"] = 100 * float(hp.mean())
    keys = ["accuracy", "precision", "recall", "f1", "roc_auc", "fpr", "unseen_tpr",
            "tier0_resolved_pct", "tier2_invocation_pct"]
    macro = {k: float(np.mean([per_ds[d][k] for d in per_ds])) for k in keys}
    return {"micro": micro, "macro": macro}


def run(cfg, logger):
    dss = cfg["datasets"]["enabled"]
    seeds = [int(s) for s in cfg["experiments"]["seeds"]]
    cc = cfg["controller"]
    thr = float(cfg["decision_threshold"])
    labels = {d: load_processed(cfg, d) for d in dss}
    res = {"definition": __doc__, "seeds": seeds, "datasets": dss,
           "tau_init": cc["tau_init"], "e_init": cc["e_init"], "per_seed": {},
           "tau_sweep": {"val": {}, "test": {}}, "selected_thresholds": {}}
    pred_dir = run_dir(cfg, "results", "predictions")
    for seed in seeds:
        caches = {d: load_cache(cfg, d, seed) for d in dss}
        res["selected_thresholds"][seed] = {d: {
            "tier0_t_benign": caches[d]["tier0_info"]["t_benign_selected"],
            "student_kd_temperature": caches[d]["student_kd_info"]["temperature"],
            "student_ce_temperature": caches[d]["student_ce_info"]["temperature"],
            "teacher_temperature": caches[d]["teacher_info"]["temperature"],
            "fusion_w_kd": caches[d]["fusion"]["student_kd"]["selected_w"],
            "fusion_w_ce": caches[d]["fusion"]["student_ce"]["selected_w"]} for d in dss}
        out = {}
        for name in CONFIGS:
            per_ds, raw = {}, {}
            for d in dss:
                per_ds[d], raw[d] = _eval_config(caches[d], labels[d], name, cc["tau_init"], cc["e_init"], thr)
            out[name] = {"datasets": per_ds, **_pool(per_ds, labels, raw)}
            if name == "lasa":
                for d in dss:
                    _save_predictions(pred_dir / f"{d}_seed{seed}_lasa.csv.gz", labels[d], caches[d],
                                      raw[d], cc, thr, d, seed)
        res["per_seed"][seed] = out
        # confidence-threshold sweep (Table S3) on validation (selection) and test (reporting)
        for part in ("val", "test"):
            sweep = {}
            for tau in cfg["experiments"]["tau_sweep"]:
                per_ds, raw = {}, {}
                for d in dss:
                    pred, score, tier = route(caches[d], part, "lasa", tau, cc["e_init"], thr)
                    m = classification(labels[d][f"y_{part}"], pred, score)
                    m["tier2_invocation_pct"] = 100 * float((tier == 2).mean())
                    m["tier0_resolved_pct"] = 100 * float((tier == 0).mean())
                    per_ds[d] = m
                    raw[d] = (pred, score, tier, np.array([]))
                y = np.concatenate([labels[d][f"y_{part}"] for d in dss])
                micro = classification(y, np.concatenate([raw[d][0] for d in dss]),
                                       np.concatenate([raw[d][1] for d in dss]))
                micro["tier2_invocation_pct"] = 100 * float(np.concatenate([raw[d][2] for d in dss]).__eq__(2).mean())
                sweep[str(tau)] = {"micro": micro, "datasets": per_ds}
            res["tau_sweep"][part][seed] = sweep
        logger.info(f"[evaluate] seed {seed}: " + ", ".join(
            f"{n}: F1={out[n]['micro']['f1']:.2f}" for n in PRINCIPAL + ABLATIONS[1:5]))
    save_json(res, run_dir(cfg, "results") / "detection.json")
    return res


def _save_predictions(path, lab, c, raw, cc, thr, ds, seed):
    pred, score, tier, hp = raw
    _, hscore, htier = route(c, "holdout", "lasa", cc["tau_init"], cc["e_init"], thr)
    rows = []
    for part, pr, sc, ti in (("test", pred, score, tier), ("holdout", hp, hscore, htier)):
        rows.append(pd.DataFrame({
            "dataset": ds, "seed": seed, "partition": part, "id": lab[f"ids_{part}"],
            "family": lab[f"fam_{part}"], "label": lab[f"y_{part}"],
            "tier0_p_mal": c["tier0"][f"{part}_p_mal"], "tier0_allow": c["tier0"][f"{part}_allow"],
            "tier1_p": c["student_kd"][f"{part}_p"], "tier1_novelty": c["student_kd"][f"{part}_novelty"],
            "teacher_p": c["teacher"][f"{part}_p"], "resolved_tier": ti, "final_score": sc,
            "final_pred": pr}))
    pd.concat(rows).to_csv(path, index=False, float_format="%.6f")
