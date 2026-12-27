"""Training-partition-only preprocessing (fit on train, apply to val/test/holdout).

Steps, in order:
  1. categorical attributes -> frequency encoding (training frequencies; unseen = 0)
  2. +/-inf -> NaN, NaN -> training median
  3. drop features that are constant on the training partition
  4. signed log1p on heavy-tailed features (|skew| > threshold on training data)
  5. z-score standardisation with training mean/std, clipped to +/- clip_z
"""
from __future__ import annotations

import numpy as np
from scipy.stats import skew


class Preprocessor:
    def __init__(self, pcfg: dict, feature_names: list[str], categorical: list[str]):
        self.cfg = dict(pcfg)
        self.names_in = list(feature_names)
        self.cat_idx = [self.names_in.index(c) for c in categorical if c in self.names_in]

    def fit(self, X: np.ndarray):
        X = X.astype(np.float64, copy=True)
        self.freq = {}
        for j in self.cat_idx:
            vals, cnt = np.unique(X[:, j][np.isfinite(X[:, j])], return_counts=True)
            self.freq[j] = dict(zip(vals.tolist(), (cnt / len(X)).tolist()))
            X[:, j] = self._encode(X[:, j], j)
        X[~np.isfinite(X)] = np.nan
        self.median = np.nan_to_num(np.nanmedian(X, axis=0))
        X = np.where(np.isnan(X), self.median, X)
        std = X.std(axis=0)
        self.keep = std > 0 if self.cfg["drop_constant"] else np.ones(X.shape[1], bool)
        X = X[:, self.keep]
        if self.cfg["log1p_heavy_tailed"]:
            sk = np.nan_to_num(skew(X, axis=0))
            self.logcols = np.abs(sk) > self.cfg["heavy_tail_skew"]
        else:
            self.logcols = np.zeros(X.shape[1], bool)
        X[:, self.logcols] = np.sign(X[:, self.logcols]) * np.log1p(np.abs(X[:, self.logcols]))
        self.mean = X.mean(axis=0)
        self.std = X.std(axis=0)
        self.std[self.std == 0] = 1.0
        self.names_out = [n for n, k in zip(self.names_in, self.keep) if k]
        return self

    def _encode(self, col, j):
        f = self.freq[j]
        return np.array([f.get(v, 0.0) for v in col.tolist()])

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = X.astype(np.float64, copy=True)
        for j in self.cat_idx:
            X[:, j] = self._encode(X[:, j], j)
        X[~np.isfinite(X)] = np.nan
        X = np.where(np.isnan(X), self.median, X)
        X = X[:, self.keep]
        X[:, self.logcols] = np.sign(X[:, self.logcols]) * np.log1p(np.abs(X[:, self.logcols]))
        X = (X - self.mean) / self.std
        c = self.cfg["clip_z"]
        return np.clip(X, -c, c).astype(np.float32)

    def summary(self) -> dict:
        return {"n_features_in": len(self.names_in), "n_features_out": int(self.keep.sum()),
                "dropped_constant": [n for n, k in zip(self.names_in, self.keep) if not k],
                "log_transformed": int(self.logcols.sum()),
                "categorical_frequency_encoded": [self.names_in[j] for j in self.cat_idx]}
