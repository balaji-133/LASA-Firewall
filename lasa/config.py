"""Configuration loading: base.yaml <- configs/local.yaml (optional, not in git) <- profile yaml <- --set overrides."""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]          # repository root
LOCAL_CONFIG = PROJECT_ROOT / "configs" / "local.yaml"      # machine-specific paths (git-ignored)


class Config(dict):
    """dict with attribute access (cfg.teacher.lr) that stays JSON/YAML friendly."""

    def __getattr__(self, item):
        try:
            v = self[item]
        except KeyError as e:
            raise AttributeError(item) from e
        return Config(v) if isinstance(v, dict) and not isinstance(v, Config) else v

    def __setattr__(self, key, value):
        self[key] = value


def _deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _to_config(d):
    if isinstance(d, dict):
        return Config({k: _to_config(v) for k, v in d.items()})
    if isinstance(d, list):
        return [_to_config(v) for v in d]
    return d


def _apply_override(d: dict, dotted: str, raw: str):
    keys = dotted.split(".")
    cur = d
    for k in keys[:-1]:
        cur = cur.setdefault(k, {})
    cur[keys[-1]] = yaml.safe_load(raw)


def resolve_path(p: str) -> Path:
    """Absolute paths are used as given; relative paths are relative to the repository root."""
    path = Path(p)
    return path if path.is_absolute() else (PROJECT_ROOT / path)


def load_base() -> dict:
    """configs/base.yaml merged with configs/local.yaml when that file exists."""
    with open(PROJECT_ROOT / "configs" / "base.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if LOCAL_CONFIG.exists():
        with open(LOCAL_CONFIG, encoding="utf-8") as f:
            cfg = _deep_merge(cfg, yaml.safe_load(f) or {})
    return cfg


def load_config(profile: str | None = None, overrides: list[str] | None = None) -> Config:
    cfg = load_base()
    if profile:
        pfile = Path(profile)
        if not pfile.exists():
            pfile = PROJECT_ROOT / "configs" / "profiles" / f"{profile}.yaml"
        with open(pfile, encoding="utf-8") as f:
            cfg = _deep_merge(cfg, yaml.safe_load(f) or {})
        cfg["profile"] = pfile.stem
    else:
        cfg["profile"] = "base"
    for ov in overrides or []:
        key, _, val = ov.partition("=")
        _apply_override(cfg, key.strip(), val.strip())

    # run folder = <work_dir>/<profile>, unless paths.run_dir is given (e.g. a published replicate run)
    given = cfg["paths"].get("run_dir")
    work = resolve_path(given) if given else resolve_path(cfg["paths"]["work_dir"]) / cfg["profile"]
    cfg["paths"]["run_dir"] = str(work)
    os.environ.setdefault("HF_HOME", str(resolve_path(cfg["paths"]["hf_cache"])))
    return _to_config(cfg)


def load_snapshot(path: str, run_dir_path: str) -> Config:
    """Reload the exact configuration a run was started with (used by benchmark subprocesses)."""
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["paths"]["run_dir"] = run_dir_path
    hf = resolve_path(cfg["paths"]["hf_cache"])
    if not hf.exists():          # run made on another machine (e.g. Kaggle): use this machine's cache
        hf = resolve_path(load_base()["paths"]["hf_cache"])
    os.environ.setdefault("HF_HOME", str(hf))
    return _to_config(cfg)


def run_dir(cfg: Config, *parts: str) -> Path:
    p = Path(cfg["paths"]["run_dir"]).joinpath(*parts)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_snapshot(cfg: Config, path: Path):
    def plain(o):
        if isinstance(o, dict):
            return {k: plain(v) for k, v in o.items()}
        if isinstance(o, list):
            return [plain(v) for v in o]
        return o
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(plain(cfg), f, sort_keys=False)
