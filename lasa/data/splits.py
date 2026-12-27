"""Unseen-family holdout selection and balanced 70:15:15 partitioning."""
from __future__ import annotations

import numpy as np
import pandas as pd


def select_holdout_families(y, family, hcfg: dict, seed: int, logger) -> tuple[list[str], pd.DataFrame]:
    """Return the malware families / attack categories excluded from train+val+test-known."""
    mal_fam = pd.Series(family[(y == 1)])
    mal_fam = mal_fam[mal_fam.astype(str) != ""]
    counts = mal_fam.value_counts()
    table = counts.rename_axis("family").reset_index(name="count")
    if hcfg["strategy"] == "list":
        chosen = [f for f in hcfg["families"] if f in counts.index]
        missing = set(hcfg["families"]) - set(chosen)
        if missing:
            raise ValueError(f"holdout families not found in data: {sorted(missing)}")
    else:
        cand = counts.iloc[int(hcfg["max_rank_excluded"]):]
        cand = cand[cand >= int(hcfg["min_count"])]
        if len(cand) < hcfg["n_families"]:
            raise ValueError(f"only {len(cand)} candidate families meet min_count={hcfg['min_count']}")
        rng = np.random.default_rng(seed)
        chosen = sorted(rng.choice(cand.index.to_numpy(), size=int(hcfg["n_families"]), replace=False).tolist())
    logger.info(f"held-out families: {chosen}")
    table["held_out"] = table.family.isin(chosen)
    return chosen, table


def make_partitions(y, family, per_class_total: int, ratios, holdout_families, max_holdout: int,
                    seed: int, logger) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    is_hold = np.isin(family, holdout_families) & (y == 1)
    parts = {"train": [], "val": [], "test": []}
    achieved = {}
    for cls in (0, 1):
        pool = np.flatnonzero((y == cls) & ~is_hold)
        n = min(per_class_total, len(pool))
        achieved[cls] = n
        pick = rng.permutation(pool)[:n]
        n_tr = int(round(ratios[0] * n))
        n_va = int(round(ratios[1] * n))
        parts["train"].append(pick[:n_tr])
        parts["val"].append(pick[n_tr:n_tr + n_va])
        parts["test"].append(pick[n_tr + n_va:])
    # keep classes balanced if one class had fewer samples than requested
    m = min(achieved.values())
    if m < per_class_total:
        logger.warning(f"requested {per_class_total}/class, only {m} available -> balanced to {m}")
        for k in parts:
            frac = {"train": ratios[0], "val": ratios[1], "test": ratios[2]}[k]
            cap = int(round(frac * m)) if k != "test" else m - int(round(ratios[0] * m)) - int(round(ratios[1] * m))
            parts[k] = [p[:cap] for p in parts[k]]
    out = {k: rng.permutation(np.concatenate(v)) for k, v in parts.items()}
    hold = np.flatnonzero(is_hold)
    if len(hold) > max_holdout:
        hold = np.sort(rng.choice(hold, size=max_holdout, replace=False))
    out["holdout"] = hold
    return out
