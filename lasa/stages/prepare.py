"""Stage 1 - prepare: load raw data, hold out unseen families, split, preprocess."""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from ..config import run_dir
from ..data.loaders import load_source
from ..data.preprocess import Preprocessor
from ..data.splits import make_partitions, select_holdout_families
from ..utils import ids_hash, save_json, timed

PARTS = ("train", "val", "test", "holdout")


def processed_path(cfg, ds):
    return run_dir(cfg, "processed") / f"{ds}.npz"


def load_processed(cfg, ds) -> dict:
    z = np.load(processed_path(cfg, ds), allow_pickle=True)
    return {k: z[k] for k in z.files}


def run(cfg, logger, force=False):
    dcfg = cfg["datasets"]
    seed = int(dcfg["split_seed"])
    manifest = {}
    for ds in dcfg["enabled"]:
        out = processed_path(cfg, ds)
        if out.exists() and not force:
            logger.info(f"[prepare] {ds}: already prepared ({out}) - skipping")
            continue
        with timed(logger, f"[prepare] {ds}"):
            src = load_source(ds, cfg, logger, run_dir(cfg, "cache"))
            c = dcfg[ds]
            held, fam_table = select_holdout_families(src.y, src.family, c["holdout"], seed, logger)
            idx = make_partitions(src.y, src.family, int(c["per_class_total"]), dcfg["split_ratios"],
                                  held, int(c["holdout"]["max_holdout_samples"]), seed, logger)
            raw = {p: src.materialize(idx[p]) for p in PARTS}
            pre = Preprocessor(cfg["preprocessing"], src.feature_names, src.categorical).fit(raw["train"])
            arrays = {"feature_names": np.array(pre.names_out, dtype=object)}
            info = {"dataset": ds, "split_seed": seed, "held_out_families": held,
                    "family_counts": fam_table.to_dict(orient="records"),
                    "preprocessing": pre.summary(), "partitions": {}, **src.notes}
            for p in PARTS:
                X = pre.transform(raw[p])
                arrays[f"X_{p}"] = X
                arrays[f"y_{p}"] = src.y[idx[p]]
                arrays[f"fam_{p}"] = src.family[idx[p]].astype(str).astype(object)
                arrays[f"ids_{p}"] = src.ids[idx[p]].astype(str).astype(object)
                yy = arrays[f"y_{p}"]
                info["partitions"][p] = {
                    "n": int(len(yy)), "benign": int((yy == 0).sum()), "malicious": int((yy == 1).sum()),
                    "partition_id": ids_hash(arrays[f"ids_{p}"]),
                    "families": pd.Series(arrays[f"fam_{p}"]).value_counts().to_dict() if p == "holdout" else None}
            np.savez_compressed(out, **arrays)
            joblib.dump(pre, run_dir(cfg, "processed") / f"{ds}_preprocessor.joblib")
            pd.DataFrame({"id": np.concatenate([arrays[f"ids_{p}"] for p in PARTS]),
                          "partition": np.concatenate([[p] * len(arrays[f"ids_{p}"]) for p in PARTS]),
                          "label": np.concatenate([arrays[f"y_{p}"] for p in PARTS]),
                          "family": np.concatenate([arrays[f"fam_{p}"] for p in PARTS])}
                         ).to_csv(run_dir(cfg, "processed") / f"{ds}_split_ids.csv.gz", index=False)
            save_json(info, run_dir(cfg, "processed") / f"{ds}_manifest.json")
            manifest[ds] = info
            logger.info(f"[prepare] {ds}: " + ", ".join(
                f"{p}={info['partitions'][p]['n']}" for p in PARTS) + f", features={len(pre.names_out)}")
    return manifest
