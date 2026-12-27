"""Online (per-unit) execution of the three-tier pipeline with real models.

Loads the checkpoints saved by the train stage and executes exactly the
decision rule documented in cascade.py, timing every tier with wall-clock
perf_counter (plus CUDA synchronisation when a GPU is used).
"""
from __future__ import annotations

import threading
import time

import joblib
import numpy as np
import torch

from ..config import run_dir
from ..models.train import NoveltyDetector
from ..models.transformer import TabularTransformer
from ..utils import sync
from .cascade import CONFIGS


class OnlineInspector:
    def __init__(self, cfg, ds: str, config_name: str, device, seed: int = 0):
        self.k = CONFIGS[config_name]
        self.device = device
        self.thr = float(cfg["decision_threshold"])
        d = run_dir(cfg, "models", ds, f"seed{seed}")
        self.tier0 = joblib.load(d / "tier0.joblib") if (self.k["t0"] or not self.k["t1"]) and not self.k["teacher_only"] else None
        self.lock = threading.Lock()
        self.student = self.teacher = None
        if self.k["t1"]:
            self.student = TabularTransformer.load(d / f"{self.k['student']}.pt").to(device)
            aux = joblib.load(d / f"{self.k['student']}_aux.joblib")
            self.T1 = aux["temperature"]
            self.novelty = NoveltyDetector.from_state(aux["novelty"])
            self.w = joblib.load(d / "fusion.joblib")[self.k["student"]]["selected_w"]
        if self.k["t2"] or self.k["teacher_only"]:
            self.teacher = TabularTransformer.load(d / "teacher.pt").to(device)
            self.T2 = joblib.load(d / "teacher_aux.joblib")["temperature"]

    def memory_bytes(self) -> int:
        n = 0
        for m in (self.student, self.teacher):
            if m is not None:
                n += sum(p.numel() * p.element_size() for p in m.parameters())
        return n

    @staticmethod
    def _p(model, x, T, device, emb=False):
        with torch.inference_mode():
            xb = torch.from_numpy(x).to(device)
            lg, e = model(xb, return_embedding=True)
            sync(device)
            p = torch.softmax(lg.float() / T, dim=-1)[:, 1].cpu().numpy()
        return (p, e.float().cpu().numpy()) if emb else p

    def inspect(self, X: np.ndarray, tau: float, e: float) -> dict:
        """X: (B, F). Returns per-unit pred / score / tier and per-tier timings (ms)."""
        B = len(X)
        tier = np.ones(B, int)
        score = np.zeros(B)
        times = {"t0_ms": 0.0, "t1_ms": 0.0, "t2_ms": 0.0}
        if self.k["teacher_only"]:
            t = time.perf_counter()
            score = self._p(self.teacher, X, self.T2, self.device)
            times["t2_ms"] = 1000 * (time.perf_counter() - t)
            return {"pred": (score >= self.thr).astype(int), "score": score, "tier": np.full(B, 2), **times}
        rest = np.ones(B, bool)
        if self.tier0 is not None:
            t = time.perf_counter()
            s0 = self.tier0.score(X)
            if not self.k["t1"]:
                times["t0_ms"] = 1000 * (time.perf_counter() - t)
                return {"pred": (s0["p_mal"] >= self.thr).astype(int), "score": s0["p_mal"],
                        "tier": np.zeros(B, int), **times}
            allow = s0["allow"]
            if allow.any():
                with self.lock:
                    for z in s0["z"][allow]:
                        self.tier0.observe_allowed(z)
            score[allow] = s0["p_mal"][allow]
            tier[allow] = 0
            rest = ~allow
            times["t0_ms"] = 1000 * (time.perf_counter() - t)
        if rest.any():
            t = time.perf_counter()
            idx = np.flatnonzero(rest)
            p1, emb = self._p(self.student, X[idx], self.T1, self.device, emb=True)
            score[idx] = p1
            times["t1_ms"] = 1000 * (time.perf_counter() - t)
            if self.k["t2"]:
                nov = self.novelty.score(emb)
                esc = (np.maximum(p1, 1 - p1) < tau) | (nov > e)
                if esc.any():
                    t = time.perf_counter()
                    j = idx[esc]
                    pt = self._p(self.teacher, X[j], self.T2, self.device)
                    score[j] = self.w * pt + (1 - self.w) * p1[esc]
                    tier[j] = 2
                    times["t2_ms"] = 1000 * (time.perf_counter() - t)
        pred = (score >= self.thr).astype(int)
        pred[tier == 0] = 0
        return {"pred": pred, "score": score, "tier": tier, **times}
