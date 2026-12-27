"""Classification metrics and run-level statistics (Eqs. 11-12)."""
from __future__ import annotations

import numpy as np
from scipy import stats
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)


def classification(y, pred, score) -> dict:
    y, pred = np.asarray(y).astype(int), np.asarray(pred).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    auc = roc_auc_score(y, score) if len(np.unique(y)) == 2 else float("nan")
    return {"accuracy": 100 * accuracy_score(y, pred),
            "precision": 100 * precision_score(y, pred, zero_division=0),
            "recall": 100 * recall_score(y, pred, zero_division=0),
            "f1": 100 * f1_score(y, pred, zero_division=0),
            "roc_auc": float(auc),
            "fpr": 100 * fp / max(fp + tn, 1),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp), "n": int(len(y))}


def mean_sd_ci(values, level=0.95) -> dict:
    x = np.asarray(values, dtype=float)
    n = len(x)
    m = float(x.mean())
    sd = float(x.std(ddof=1)) if n > 1 else float("nan")          # Eq. 11 (sample SD)
    if n > 1:
        tcrit = float(stats.t.ppf(0.5 + level / 2, df=n - 1))       # Eq. 12
        half = tcrit * sd / np.sqrt(n)
    else:
        tcrit, half = float("nan"), float("nan")
    return {"n": n, "mean": m, "sd": sd, "t_crit": tcrit, "ci_low": m - half, "ci_high": m + half}


def latency_stats(ms) -> dict:
    a = np.asarray(ms, dtype=float)
    if len(a) == 0:
        return {"mean": float("nan"), "p50": float("nan"), "p95": float("nan"), "p99": float("nan"), "n": 0}
    return {"mean": float(a.mean()), "p50": float(np.percentile(a, 50)),
            "p95": float(np.percentile(a, 95)), "p99": float(np.percentile(a, 99)), "n": int(len(a))}
