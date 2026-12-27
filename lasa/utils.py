"""Small shared helpers: logging, seeding, device, JSON I/O, environment capture."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import random
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

_LOG_FMT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


def get_logger(name: str = "lasa", level: str = "INFO", logfile: Path | None = None):
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(level)
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(logging.Formatter(_LOG_FMT, "%H:%M:%S"))
        logger.addHandler(h)
        logger.propagate = False   # no duplicate lines when a library configures the root logger
    if logfile is not None and not any(isinstance(h, logging.FileHandler) for h in logger.handlers):
        fh = logging.FileHandler(logfile, encoding="utf-8")
        fh.setFormatter(logging.Formatter(_LOG_FMT))
        logger.addHandler(fh)
    return logger


def set_seed(seed: int):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def setup_torch(cfg):
    import torch
    import psutil
    n = int(cfg["runtime"]["torch_threads"]) or (psutil.cpu_count(logical=False) or os.cpu_count())
    torch.set_num_threads(n)
    want = cfg["runtime"]["device"]
    if want == "auto":
        dev = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        dev = want
    return torch.device(dev)


def sync(device):
    """CUDA synchronisation so wall-clock timing covers asynchronous GPU work."""
    import torch
    if getattr(device, "type", str(device)) == "cuda":
        torch.cuda.synchronize()


def to_jsonable(o):
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return to_jsonable(o.tolist())
    if isinstance(o, Path):
        return str(o)
    return o


def save_json(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(to_jsonable(obj), f, indent=2)


def load_json(path: Path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def ids_hash(ids) -> str:
    """Deterministic identifier of a partition: SHA-256 over its sorted sample ids."""
    h = hashlib.sha256()
    for s in sorted(map(str, ids)):
        h.update(s.encode())
        h.update(b"\n")
    return h.hexdigest()[:16]


@contextmanager
def timed(logger, msg):
    t = time.perf_counter()
    logger.info(f"{msg} ...")
    yield
    logger.info(f"{msg} done in {time.perf_counter() - t:.1f}s")


def environment_info() -> dict:
    import psutil
    info = {
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_physical_cores": psutil.cpu_count(logical=False),
        "cpu_logical_cores": psutil.cpu_count(logical=True),
        "ram_gb": round(psutil.virtual_memory().total / 1e9, 2),
        "python": platform.python_version(),
    }
    try:
        if platform.system() == "Windows":
            import subprocess
            out = subprocess.run(
                ["powershell", "-NoProfile", "-Command",
                 "(Get-CimInstance Win32_Processor).Name; (Get-CimInstance Win32_VideoController).Name"],
                capture_output=True, text=True, timeout=20).stdout.strip().splitlines()
            if out:
                info["cpu_name"] = out[0].strip()
                info["display_adapters"] = [o.strip() for o in out[1:] if o.strip()]
        elif platform.system() == "Linux":
            with open("/proc/cpuinfo", encoding="utf-8") as f:
                names = [l.split(":", 1)[1].strip() for l in f if l.lower().startswith("model name")]
            if names:
                info["cpu_name"] = names[0]
    except Exception:
        pass
    pkgs = {}
    for mod in ["torch", "transformers", "numpy", "pandas", "sklearn", "scipy", "matplotlib",
                "psutil", "yaml", "openpyxl", "streamlit"]:
        try:
            m = __import__(mod)
            pkgs[mod] = getattr(m, "__version__", "?")
        except Exception:
            pkgs[mod] = "not installed"
    info["packages"] = pkgs
    try:
        import torch
        info["cuda_available"] = torch.cuda.is_available()
        info["cuda_version"] = torch.version.cuda
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            info["gpu"] = p.name
            info["gpu_memory_gb"] = round(p.total_memory / 1e9, 2)
    except Exception:
        pass
    return info
