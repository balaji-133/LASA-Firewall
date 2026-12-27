"""LASA-Firewall decision rule (shared by offline evaluation and the online pipeline).

For one inspection unit with
    a0   = Tier-0 ALLOW flag,  p0 = Tier-0 GBDT malicious probability
    p1   = calibrated Tier-1 (student) malicious probability,  conf = max(p1, 1-p1)
    nov  = Tier-1 novelty score in [0, 1]
    p2   = w * p_teacher + (1 - w) * p1        (Tier-2 fused probability)
the routing is

    if Tier 0 enabled and a0:                     resolved at Tier 0, label benign, score p0
    elif Tier 2 enabled and (conf < tau or nov > e):   escalate -> Tier 2, score p2
    else:                                          resolved at Tier 1, score p1
    label = score >= decision_threshold

The adaptive controller only changes tau and e at run time:
    lowering tau / raising e  -> fewer escalations (used when latency > budget)
    raising tau / lowering e  -> more escalations (used when there is headroom)
so the Tier-2 invocation rate *increases* monotonically with tau.
"""
from __future__ import annotations

import numpy as np

# configuration name -> (use_tier0, use_tier1, use_tier2, student variant, controller on)
CONFIGS = {
    "tier0_only":     dict(t0=True,  t1=False, t2=False, student=None,         ctrl=False, teacher_only=False),
    "static":         dict(t0=False, t1=True,  t2=False, student="student_kd", ctrl=False, teacher_only=False),
    "bert_base":      dict(t0=False, t1=False, t2=False, student=None,         ctrl=False, teacher_only=True),
    "lasa":           dict(t0=True,  t1=True,  t2=True,  student="student_kd", ctrl=True,  teacher_only=False),
    "no_tier0":       dict(t0=False, t1=True,  t2=True,  student="student_kd", ctrl=True,  teacher_only=False),
    "fixed_depth":    dict(t0=True,  t1=True,  t2=True,  student="student_kd", ctrl=False, teacher_only=False),
    "no_kd":          dict(t0=True,  t1=True,  t2=True,  student="student_ce", ctrl=True,  teacher_only=False),
    "no_tier2":       dict(t0=True,  t1=True,  t2=False, student="student_kd", ctrl=True,  teacher_only=False),
}
LABELS = {"tier0_only": "Tier 0 pre-filter", "static": "Static lightweight transformer",
          "bert_base": "BERT-base", "lasa": "LASA-Firewall", "no_tier0": "Without Tier 0",
          "fixed_depth": "Fixed inference depth", "no_kd": "Without knowledge distillation",
          "no_tier2": "Without Tier 2"}
ABLATIONS = ["lasa", "no_tier0", "fixed_depth", "no_kd", "no_tier2", "static"]
PRINCIPAL = ["tier0_only", "static", "bert_base", "lasa"]


def route(c: dict, part: str, name: str, tau: float, e: float, thr: float):
    """Vectorised routing over cached per-sample outputs. Returns (pred, score, tier)."""
    k = CONFIGS[name]
    p0 = c["tier0"][f"{part}_p_mal"]
    n = len(p0)
    if k["teacher_only"]:
        s = c["teacher"][f"{part}_p"]
        return (s >= thr).astype(int), s, np.full(n, 2)
    if not k["t1"]:
        return (p0 >= thr).astype(int), p0, np.zeros(n, int)
    stu = c[k["student"]]
    p1, nov = stu[f"{part}_p"], stu[f"{part}_novelty"]
    score = p1.copy()
    tier = np.ones(n, int)
    if k["t2"]:
        conf = np.maximum(p1, 1 - p1)
        esc = (conf < tau) | (nov > e)
        w = c["fusion"][k["student"]]["selected_w"]
        p2 = w * c["teacher"][f"{part}_p"] + (1 - w) * p1
        score = np.where(esc, p2, score)
        tier = np.where(esc, 2, tier)
    if k["t0"]:
        a0 = c["tier0"][f"{part}_allow"].astype(bool)
        score = np.where(a0, p0, score)
        tier = np.where(a0, 0, tier)
    pred = (score >= thr).astype(int)
    if k["t0"]:
        pred = np.where(c["tier0"][f"{part}_allow"].astype(bool), 0, pred)
    return pred, score, tier
