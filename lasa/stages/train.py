"""Stage 2 - train: Tier 0, BERT-base teacher, KD student, no-KD student; per seed.

Every component writes its own cache file, so an interrupted run resumes where
it stopped (useful on Kaggle/Colab sessions with time limits).
Cache layout:  <run>/outputs/<dataset>/seed<k>_<component>.npz  (+ .json)
Checkpoints :  <run>/models/<dataset>/seed<k>/...  (only for configured seeds)
"""
from __future__ import annotations

import time

import joblib
import numpy as np
import torch

from ..config import run_dir
from ..models.tier0 import Tier0
from ..models.train import NoveltyDetector, fit, fit_temperature, predict, softmax_p1
from ..models.transformer import TabularTransformer
from ..utils import load_json, save_json, set_seed, timed
from .prepare import load_processed

EVAL_PARTS = ("val", "test", "holdout")


def _paths(cfg, ds, seed, comp):
    d = run_dir(cfg, "outputs", ds)
    return d / f"seed{seed}_{comp}.npz", d / f"seed{seed}_{comp}.json"


def _ckpt_dir(cfg, ds, seed):
    return run_dir(cfg, "models", ds, f"seed{seed}")


def _want_ckpt(cfg, seed):
    return seed in list(cfg["experiments"]["save_checkpoints_for_seeds"])


def _train_tier0(cfg, data, seed, logger, ds):
    t = time.perf_counter()
    m = Tier0(cfg["tier0"], seed).fit(data["X_train"], data["y_train"], data["X_val"], data["y_val"])
    fit_s = time.perf_counter() - t
    arrays = {}
    for p in EVAL_PARTS:
        s = m.score(data[f"X_{p}"])
        arrays[f"{p}_p_mal"] = s["p_mal"]
        arrays[f"{p}_allow"] = s["allow"]
        arrays[f"{p}_anomaly"] = s["anomaly"]
        arrays[f"{p}_violations"] = s["violations"]
    info = {"fit_seconds": fit_s, **m.describe()}
    if _want_ckpt(cfg, seed):
        joblib.dump(m, _ckpt_dir(cfg, ds, seed) / "tier0.joblib")
    logger.info(f"  tier0: t_benign={m.t_benign} val-resolved="
                f"{float(arrays['val_allow'].mean()):.3f} ({fit_s:.1f}s)")
    return arrays, info


def _train_transformer(cfg, data, seed, logger, ds, device, role, teacher_logits=None):
    mcfg = cfg["teacher"] if role == "teacher" else cfg["student"]
    set_seed(seed)
    model = TabularTransformer(data["X_train"].shape[1], mcfg, int(cfg["tokenizer"]["max_seq_len"]))
    t = time.perf_counter()
    res = fit(model, data, mcfg, device, seed, logger, f"{ds}/seed{seed}/{role}",
              teacher_logits=teacher_logits, kd=cfg["distillation"] if teacher_logits is not None else None)
    res["train_seconds"] = time.perf_counter() - t
    res["parameters"] = model.n_parameters()
    res["layout"] = model.layout
    is_student = role != "teacher"
    outs = {p: predict(model, data[f"X_{p}"], device, embeddings=is_student) for p in EVAL_PARTS}
    T = fit_temperature(outs["val"]["logits"], data["y_val"]) if cfg["calibration"]["temperature_scaling"] else 1.0
    res["temperature"] = T
    arrays = {}
    for p in EVAL_PARTS:
        arrays[f"{p}_p"] = softmax_p1(outs[p]["logits"], T)
    extra = {}
    if role == "teacher":
        extra["train_logits"] = predict(model, data["X_train"], device)["logits"]
    else:
        emb_tr = predict(model, data["X_train"], device, embeddings=True)["emb"]
        nov = NoveltyDetector().fit(emb_tr, data["y_train"], outs["val"]["emb"], cfg["novelty"]["shrinkage"])
        for p in EVAL_PARTS:
            arrays[f"{p}_novelty"] = nov.score(outs[p]["emb"])
        extra["novelty"] = nov
    if _want_ckpt(cfg, seed):
        d = _ckpt_dir(cfg, ds, seed)
        model.to("cpu").save(d / f"{role}.pt")
        aux = {"temperature": T}
        if "novelty" in extra:
            aux["novelty"] = extra["novelty"].state()
        joblib.dump(aux, d / f"{role}_aux.joblib")
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return arrays, res, extra


def _component(cfg, ds, seed, comp, logger, builder):
    npz, js = _paths(cfg, ds, seed, comp)
    if npz.exists() and js.exists():
        logger.info(f"  {comp}: cached")
        z = np.load(npz, allow_pickle=True)
        return {k: z[k] for k in z.files}, load_json(js)
    with timed(logger, f"  {ds}/seed{seed}/{comp}"):
        arrays, info = builder()
    np.savez_compressed(npz, **arrays)
    save_json(info, js)
    return arrays, info


def run(cfg, logger, device):
    for ds in cfg["datasets"]["enabled"]:
        data = load_processed(cfg, ds)
        logger.info(f"[train] {ds}: train={len(data['y_train'])} val={len(data['y_val'])} "
                    f"test={len(data['y_test'])} holdout={len(data['y_holdout'])} F={data['X_train'].shape[1]}")
        for seed in cfg["experiments"]["seeds"]:
            seed = int(seed)
            _component(cfg, ds, seed, "tier0", logger, lambda: _train_tier0(cfg, data, seed, logger, ds))

            teacher_logits = {}

            def build_teacher():
                a, info, extra = _train_transformer(cfg, data, seed, logger, ds, device, "teacher")
                a["train_logits"] = extra["train_logits"]
                return a, info
            tch, _ = _component(cfg, ds, seed, "teacher", logger, build_teacher)
            teacher_logits = tch["train_logits"]

            def build_student(kd: bool):
                def _b():
                    a, info, _ = _train_transformer(cfg, data, seed, logger, ds, device,
                                                    "student_kd" if kd else "student_ce",
                                                    teacher_logits=teacher_logits if kd else None)
                    return a, info
                return _b
            _component(cfg, ds, seed, "student_kd", logger, build_student(True))
            _component(cfg, ds, seed, "student_ce", logger, build_student(False))
            _fusion(cfg, ds, seed, data, logger)


def _fusion(cfg, ds, seed, data, logger):
    """Tier-2 fusion weight w (p2 = w*p_teacher + (1-w)*p_student) chosen on validation F1."""
    from sklearn.metrics import f1_score
    _, js = _paths(cfg, ds, seed, "fusion")
    if js.exists():
        return
    t = np.load(_paths(cfg, ds, seed, "teacher")[0])
    out = {}
    for stu in ("student_kd", "student_ce"):
        s = np.load(_paths(cfg, ds, seed, stu)[0])
        rows = []
        for w in cfg["tier2"]["fusion_weight_grid"]:
            p = w * t["val_p"] + (1 - w) * s["val_p"]
            rows.append({"w": float(w), "val_f1": float(f1_score(data["y_val"], p >= cfg["decision_threshold"]))})
        best = max(rows, key=lambda r: (r["val_f1"], r["w"]))
        out[stu] = {"selected_w": best["w"], "grid": rows}
    save_json(out, js)
    if _want_ckpt(cfg, seed):
        joblib.dump(out, _ckpt_dir(cfg, ds, seed) / "fusion.joblib")
    logger.info(f"  fusion weights: kd={out['student_kd']['selected_w']} ce={out['student_ce']['selected_w']}")
