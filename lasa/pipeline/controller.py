"""Latency-aware adaptive controller (Eqs. 2-9, Supplementary Algorithm SA1).

Every control interval:
    L_obs  = P95 latency of the units completed during the interval
             (if nothing completed but units are waiting, the age of the oldest
              waiting unit is used - a lower bound on its latency)
    L_hat  = lambda * L_obs + (1 - lambda) * L_hat_prev                   (Eq. 2)
    if L_hat > L_max:        tau = max(tau_min, tau - d_tau); e = min(e_max, e + d_e)   (Eqs. 4-6)
    elif L_hat < L_max - H:  tau = min(tau_max, tau + d_tau); e = max(e_min, e - d_e)   (Eqs. 7-9)
    else: hold (hysteresis band)
A "controller change" is counted only when tau or e actually changes value.
"""
from __future__ import annotations

import time
from datetime import datetime


class AdaptiveController:
    def __init__(self, c: dict, enabled: bool = True, lam: float | None = None, budget_ms: float | None = None):
        self.c = c
        self.enabled = enabled
        self.lam = float(c["ewma_lambda"] if lam is None else lam)
        b = c["latency_budget_ms"] if budget_ms is None else budget_ms
        try:
            self.budget = float(b)
        except (TypeError, ValueError):          # "auto" not yet resolved (calibration run, controller off)
            self.budget = float("inf")
        self.H = float(c["hysteresis_ms"])
        self.tau = float(c["tau_init"])
        self.e = float(c["e_init"])
        self.ewma = None
        self.log = []
        self.n_intervals = 0
        self.n_changes = 0

    def thresholds(self):
        return self.tau, self.e

    def update(self, observed_ms, t_rel: float, extra: dict | None = None) -> dict:
        self.n_intervals += 1
        action = "no-signal"
        old = (self.tau, self.e)
        if observed_ms is not None:
            self.ewma = observed_ms if self.ewma is None else self.lam * observed_ms + (1 - self.lam) * self.ewma
            if not self.enabled:
                action = "disabled"
            elif self.ewma > self.budget:
                self.tau = max(self.c["tau_min"], round(self.tau - self.c["delta_tau"], 6))
                self.e = min(self.c["e_max"], round(self.e + self.c["delta_e"], 6))
                action = "reduce-tier2"
            elif self.ewma < self.budget - self.H:
                self.tau = min(self.c["tau_max"], round(self.tau + self.c["delta_tau"], 6))
                self.e = max(self.c["e_min"], round(self.e - self.c["delta_e"], 6))
                action = "allow-more-tier2"
            else:
                action = "hold"
        changed = (self.tau, self.e) != old
        self.n_changes += int(changed)
        row = {"t_s": round(t_rel, 4), "timestamp": datetime.now().isoformat(timespec="milliseconds"),
               "observed_p95_ms": observed_ms, "ewma_ms": self.ewma, "budget_ms": self.budget,
               "tau": self.tau, "e": self.e, "action": action, "changed": changed, **(extra or {})}
        self.log.append(row)
        return row
