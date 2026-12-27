"""Raw dataset readers.

Each loader returns a `Source`: per-sample metadata (id, binary label, family /
attack category) plus a `materialize(indices)` function returning the feature
matrix for the selected rows only. This keeps memory and disk use small: the
9.4 GB EMBER corpus is scanned once for labels, and only the selected records
are parsed and vectorised.
"""
from __future__ import annotations

import glob
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from ..config import resolve_path
from . import ember_features


@dataclass
class Source:
    name: str
    ids: np.ndarray            # str
    y: np.ndarray              # int8, 1 = malicious
    family: np.ndarray         # str, "benign" for benign rows, "" if unknown
    feature_names: list[str]
    categorical: list[str] = field(default_factory=list)
    materialize: Callable[[np.ndarray], np.ndarray] = None
    notes: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# CIC-MalMem-2022
# ---------------------------------------------------------------------------
def load_malmem(cfg, logger) -> Source:
    c = cfg["datasets"]["malmem"]
    df = pd.read_csv(resolve_path(cfg["paths"]["malmem_csv"]))
    y = (df[c["label_column"]].astype(str) != c["benign_value"]).astype(np.int8).to_numpy()
    fam = df[c["family_column"]].astype(str).str.split("-").map(
        lambda t: "-".join(t[: c["family_tokens"]]))
    fam = np.where(y == 0, "benign", fam.to_numpy()).astype(object)
    X = df.drop(columns=c["leak_columns"]).apply(pd.to_numeric, errors="coerce")
    X = X.to_numpy(dtype=np.float32)
    ids = np.array([f"malmem:{i}" for i in range(len(df))], dtype=object)
    logger.info(f"MalMem: {len(df)} rows, {X.shape[1]} features, {int(y.sum())} malicious")
    return Source("malmem", ids, y, fam, [c_ for c_ in df.columns if c_ not in c["leak_columns"]],
                  materialize=lambda idx: X[idx])


# ---------------------------------------------------------------------------
# CICIDS2017
# ---------------------------------------------------------------------------
def _clean_label(s: str) -> str:
    s = re.sub(r"[^\x20-\x7e]", "-", str(s))
    return re.sub(r"\s+", " ", s).strip()


def load_cicids(cfg, logger) -> Source:
    c = cfg["datasets"]["cicids"]
    files = sorted(glob.glob(str(resolve_path(cfg["paths"]["cicids_dir"]) / "*.csv")))
    if not files:
        raise FileNotFoundError("No CICIDS2017 CSV files found")
    parts, labels, ids = [], [], []
    names = None
    for f in files:
        stem = Path(f).name.split(".")[0]
        for k, chunk in enumerate(pd.read_csv(f, encoding="latin-1", chunksize=c["read_chunksize"],
                                              low_memory=False)):
            chunk.columns = [col.strip() for col in chunk.columns]
            lab = chunk.pop(c["label_column"]).map(_clean_label)
            if names is None:
                names = list(chunk.columns)
            chunk = chunk[names].apply(pd.to_numeric, errors="coerce").astype(np.float32)
            parts.append(chunk.to_numpy())
            labels.append(lab.to_numpy())
            start = k * c["read_chunksize"]
            ids.append(np.array([f"cicids:{stem}:{start + i}" for i in range(len(chunk))], dtype=object))
        logger.info(f"CICIDS2017: read {Path(f).name}")
    X = np.concatenate(parts)
    del parts
    X[~np.isfinite(X)] = np.nan
    lab = np.concatenate(labels)
    y = (lab != c["benign_value"]).astype(np.int8)
    fam = np.where(y == 0, "benign", lab).astype(object)
    logger.info(f"CICIDS2017: {len(y)} flows, {X.shape[1]} features, {int(y.sum())} attacks")
    return Source("cicids", np.concatenate(ids), y, fam, names,
                  categorical=[n for n in c["categorical_columns"] if n in names],
                  materialize=lambda idx: X[idx])


# ---------------------------------------------------------------------------
# EMBER 2018
# ---------------------------------------------------------------------------
_RE_LABEL = re.compile(rb'"label":\s*(-?\d+)')
_RE_FAM = re.compile(rb'"avclass":\s*"([^"]*)"')
_RE_SHA = re.compile(rb'"sha256":\s*"([0-9a-f]+)"')


def _ember_files(cfg):
    d = resolve_path(cfg["paths"]["ember_dir"])
    files = sorted(glob.glob(str(d / "train_features_*.jsonl"))) + sorted(glob.glob(str(d / "test_features.jsonl")))
    if not files:
        raise FileNotFoundError(f"No EMBER jsonl files in {d}")
    return files


def _scan_ember(cfg, logger, cache: Path) -> pd.DataFrame:
    if cache.exists():
        return pd.read_parquet(cache) if cache.suffix == ".parquet" else pd.read_pickle(cache)
    nbytes = int(cfg["datasets"]["ember"]["scan_bytes"])
    rows = []
    for fi, f in enumerate(_ember_files(cfg)):
        off = 0
        with open(f, "rb") as fh:
            for line in fh:
                head = line[:nbytes]
                lab = _RE_LABEL.search(head)
                fam = _RE_FAM.search(head)
                sha = _RE_SHA.search(head)
                if lab is None:          # field not in the scanned prefix: fall back to full parse
                    r = json.loads(line)
                    lab_v, fam_v, sha_v = r["label"], r.get("avclass", ""), r["sha256"]
                else:
                    lab_v = int(lab.group(1))
                    fam_v = fam.group(1).decode() if fam else ""
                    sha_v = sha.group(1).decode() if sha else f"{fi}:{off}"
                rows.append((fi, off, lab_v, fam_v, sha_v))
                off += len(line)
        logger.info(f"EMBER: scanned {Path(f).name} ({len(rows)} records so far)")
    meta = pd.DataFrame(rows, columns=["file", "offset", "label", "family", "sha256"])
    meta.to_pickle(cache)
    return meta


def load_ember(cfg, logger, cache_dir: Path) -> Source:
    meta = _scan_ember(cfg, logger, cache_dir / "ember_meta.pkl")
    files = _ember_files(cfg)
    unlabeled = int((meta.label < 0).sum())
    meta = meta[meta.label >= 0].reset_index(drop=True)
    y = meta.label.to_numpy().astype(np.int8)
    fam = np.where(y == 0, "benign", meta.family.to_numpy()).astype(object)
    logger.info(f"EMBER: {len(meta)} labelled records ({unlabeled} unlabelled excluded)")

    def materialize(idx: np.ndarray) -> np.ndarray:
        out = np.zeros((len(idx), ember_features.DIM), dtype=np.float32)
        sub = meta.iloc[idx]
        order = np.lexsort((sub.offset.to_numpy(), sub.file.to_numpy()))   # sequential disk reads
        handles = {}
        try:
            for n, j in enumerate(order):
                r = sub.iloc[j]
                fh = handles.get(r.file) or handles.setdefault(r.file, open(files[r.file], "rb"))
                fh.seek(int(r.offset))
                out[j] = ember_features.vectorize(json.loads(fh.readline()))
                if (n + 1) % 20000 == 0:
                    logger.info(f"EMBER: vectorised {n + 1}/{len(idx)}")
        finally:
            for h in handles.values():
                h.close()
        return out

    return Source("ember", meta.sha256.to_numpy().astype(object), y, fam,
                  ember_features.feature_names(), materialize=materialize,
                  notes={"unlabelled_excluded": unlabeled})


def load_source(name: str, cfg, logger, cache_dir: Path) -> Source:
    if name == "ember":
        return load_ember(cfg, logger, cache_dir)
    if name == "malmem":
        return load_malmem(cfg, logger)
    if name == "cicids":
        return load_cicids(cfg, logger)
    raise ValueError(name)
