"""Tier 0 - statistical + heuristic pre-filter.

Components
  * GBDT (scikit-learn HistGradientBoostingClassifier) -> p_mal, benign_conf = 1 - p_mal
  * heuristic rules: a benign "envelope" = per-feature [q_lo, q_hi] quantiles of
    *training benign* samples; a unit violating more than max_violations_frac of
    the envelope is marked suspicious regardless of the GBDT score
  * anomaly score: Mahalanobis distance (Ledoit-Wolf covariance, PCA space)
    relative to a baseline of benign samples, mapped to [0, 1] by the ECDF of
    validation-benign distances. Online, the baseline is a rolling window of
    the most recent Tier-0-allowed units.

Decision: ALLOW (resolved at Tier 0, label benign) iff
    benign_conf >= t_benign  AND  violations <= max_frac  AND  anomaly <= q_max
otherwise SUSPICIOUS -> forwarded to Tier 1.
t_benign is the smallest grid value whose false-allow rate on the validation
malicious samples is <= target_false_allow_rate (selected on validation only).
"""
from __future__ import annotations

from collections import deque

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier


class Tier0:
    def __init__(self, cfg: dict, seed: int):
        self.cfg = cfg
        g = cfg["gbdt"]
        self.gbdt = HistGradientBoostingClassifier(
            max_iter=g["max_iter"], learning_rate=g["learning_rate"], max_leaf_nodes=g["max_leaf_nodes"],
            early_stopping=g["early_stopping"], validation_fraction=g["validation_fraction"],
            random_state=seed)

    # ------------------------------------------------------------------ fit
    def fit(self, Xtr, ytr, Xva, yva):
        self.gbdt.fit(Xtr, ytr)
        ben = Xtr[ytr == 0]
        qlo, qhi = self.cfg["heuristics"]["envelope_quantiles"]
        self.env_lo = np.quantile(ben, qlo, axis=0)
        self.env_hi = np.quantile(ben, qhi, axis=0)
        k = min(int(self.cfg["mahalanobis"]["pca_components"]), ben.shape[1], len(ben) - 1)
        self.pca = PCA(n_components=k, random_state=0).fit(ben)
        self._set_baseline(self.pca.transform(ben))
        self.ref = np.sort(self._dist(self.pca.transform(Xva[yva == 0])))
        self.window = deque(maxlen=int(self.cfg["mahalanobis"]["rolling_window"]))
        self.t_benign = self._select_threshold(Xva, yva)
        return self

    def _set_baseline(self, Z):
        self.mu = Z.mean(axis=0)
        self.prec = LedoitWolf().fit(Z).precision_

    def _dist(self, Z):
        d = Z - self.mu
        return np.sqrt(np.einsum("ij,jk,ik->i", d, self.prec, d).clip(min=0))

    def _select_threshold(self, Xva, yva):
        s = self.score(Xva, t_benign=1.0)
        mal = yva == 1
        self.selection = []
        chosen = None
        for t in sorted(self.cfg["benign_conf_grid"]):
            allow = (s["benign_conf"] >= t) & s["heur_ok"] & s["anom_ok"]
            far = float(allow[mal].mean()) if mal.any() else 0.0
            resolved = float(allow.mean())
            self.selection.append({"t_benign": t, "val_false_allow_rate": far, "val_resolved_frac": resolved})
            if chosen is None and far <= self.cfg["target_false_allow_rate"]:
                chosen = t
        return chosen if chosen is not None else float("inf")      # inf = never allow

    # ---------------------------------------------------------------- score
    def score(self, X, t_benign=None):
        t_benign = self.t_benign if t_benign is None else t_benign
        p = self.gbdt.predict_proba(X)[:, 1]
        viol = ((X < self.env_lo) | (X > self.env_hi)).mean(axis=1)
        heur_ok = viol <= self.cfg["heuristics"]["max_violations_frac"]
        z = self.pca.transform(X)
        anom = np.searchsorted(self.ref, self._dist(z)) / max(len(self.ref), 1)
        anom_ok = anom <= self.cfg["mahalanobis"]["anomaly_quantile_max"]
        benign_conf = 1.0 - p
        allow = (benign_conf >= t_benign) & heur_ok & anom_ok
        return {"p_mal": p, "benign_conf": benign_conf, "violations": viol, "heur_ok": heur_ok,
                "anomaly": anom, "anom_ok": anom_ok, "allow": allow, "z": z}

    # --------------------------------------------------------------- online
    def observe_allowed(self, z_row):
        """Online rolling baseline: refresh mean/covariance every quarter window."""
        self.window.append(z_row)
        w = self.window.maxlen
        if len(self.window) == w and (getattr(self, "_since", 0) + 1) >= max(w // 4, 1):
            self._set_baseline(np.asarray(self.window))
            self._since = 0
        else:
            self._since = getattr(self, "_since", 0) + 1

    def describe(self) -> dict:
        return {"gbdt_iterations": int(self.gbdt.n_iter_), "t_benign_selected": self.t_benign,
                "threshold_selection_on_validation": self.selection,
                "pca_components": int(self.pca.n_components_),
                "envelope_quantiles": self.cfg["heuristics"]["envelope_quantiles"],
                "max_violations_frac": self.cfg["heuristics"]["max_violations_frac"],
                "anomaly_quantile_max": self.cfg["mahalanobis"]["anomaly_quantile_max"],
                "rolling_window": self.cfg["mahalanobis"]["rolling_window"]}
