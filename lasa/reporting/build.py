"""Stage 5 - report: tables (xlsx + csv), figures (png), Table of Materials,
reviewer-response HTML and a release archive ready for Zenodo."""
from __future__ import annotations

import zipfile
from pathlib import Path

import pandas as pd

from ..config import PROJECT_ROOT, resolve_path, run_dir
from ..utils import environment_info, load_json
from .docx_comments import extract
from .figures import Figures
from .report import Report
from .tables import Results


def materials_table(cfg, env) -> pd.DataFrame:
    rows = [{"Name": "Processor", "Category": "Hardware", "Manufacturer / source": "",
             "Model / version": env.get("cpu_name", env.get("processor")),
             "Identifier / URL": "", "Comments": f"{env['cpu_physical_cores']} cores / {env['cpu_logical_cores']} threads"},
            {"Name": "System memory", "Category": "Hardware", "Manufacturer / source": "", "Model / version": f"{env['ram_gb']} GB",
             "Identifier / URL": "", "Comments": ""},
            {"Name": "GPU", "Category": "Hardware", "Manufacturer / source": "",
             "Model / version": env.get("gpu", "none (CPU only)"), "Identifier / URL": "",
             "Comments": f"CUDA {env.get('cuda_version')}" if env.get("cuda_available") else ""},
            {"Name": "Operating system", "Category": "Software", "Manufacturer / source": "", "Model / version": env["os"],
             "Identifier / URL": "", "Comments": ""},
            {"Name": "Python", "Category": "Software", "Manufacturer / source": "Python Software Foundation",
             "Model / version": env["python"], "Identifier / URL": "https://www.python.org", "Comments": ""}]
    for m in cfg["materials"]["software"]:
        rows.append({"Name": m["name"], "Category": "Software library", "Manufacturer / source": m["source"],
                     "Model / version": env["packages"].get(m["module"], "?"), "Identifier / URL": m["url"],
                     "Comments": m.get("comment", "")})
    for m in cfg["materials"]["datasets"] + cfg["materials"]["models"]:
        rows.append({"Name": m["name"], "Category": m["category"], "Manufacturer / source": m["source"],
                     "Model / version": m["version"], "Identifier / URL": m["url"], "Comments": m.get("comment", "")})
    return pd.DataFrame(rows)


def build_tables(R, env, cfg) -> dict:
    T = {"Table_02_measured": R.table2_measured(), "Table_04": R.table4(), "Table_05": R.table5(),
         "Table_06": R.table6(), "Table_07": R.table7(), "Table_08": R.table8(), "Table_09": R.table9(),
         "Table_10": R.table10(), "Table_S1": R.table_s1(), "Table_S2": R.table_s2(),
         "Table_S3_test": R.table_s3("test"), "Table_S3_val": R.table_s3("val"), "Table_S5": R.table_s5(),
         "Table_S6_1": R.table_s6("static"), "Table_S6_2": R.table_s6("bert_base"), "Table_S6_3": R.table_s6("lasa"),
         "Table_S8": R.table_s8(), "Table_S9": R.table_s9(), "Table_S10": R.table_s10(), "Table_S11": R.table_s11(),
         "Table_S12": R.table_s12(), "Table_S13": R.table_s13(), "Table_S14": R.table_s14(env),
         "Holdout_families": R.table_holdout(), "Token_mapping": R.table_tokens(),
         "Tier0_threshold_selection": R.table_tier0(), "Confusion_LASA": R.table_confusion(),
         "Training_log": R.table_training(), "Table_of_Materials": materials_table(cfg, env)}
    return T


def write_tables(T, cfg):
    d = run_dir(cfg, "results", "tables")
    with pd.ExcelWriter(d / "ALL_TABLES.xlsx") as allw:
        for name, df in T.items():
            if df is None or len(df) == 0:
                continue
            df.to_excel(d / f"{name}.xlsx", index=False)
            df.to_csv(d / f"{name}.csv", index=False, encoding="utf-8-sig")
            df.to_excel(allw, sheet_name=name[:31], index=False)
    return d


def make_bundle(cfg, logger) -> dict:
    rd = run_dir(cfg)
    out = run_dir(cfg, "results", "release") / f"LASA-Firewall_release_{cfg['profile']}.zip"
    with_ck = bool(cfg["reporting"]["bundle_checkpoints"])
    contents = []
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        skip = set(cfg["reporting"]["bundle_exclude"])
        for p in sorted(PROJECT_ROOT.rglob("*")):
            rel = p.relative_to(PROJECT_ROOT)
            if p.is_file() and p.suffix != ".pyc" and not skip.intersection(rel.parts):
                z.write(p, Path("code") / rel)
        for p in sorted(rd.rglob("*")):
            if not p.is_file() or p == out or "release" in p.parts or "cache" in p.parts:
                continue
            rel = p.relative_to(rd)
            if rel.parts[0] == "models" and not with_ck:
                continue
            if rel.parts[0] == "processed" and p.suffix == ".npz":      # derived from public data, large
                continue
            z.write(p, Path("run") / rel)
    with zipfile.ZipFile(out) as z:
        tops = {}
        for i in z.infolist():
            key = "/".join(i.filename.split("/")[:3])
            tops[key] = tops.get(key, 0) + i.file_size
    contents = [(k, round(v / 1e6, 2)) for k, v in sorted(tops.items())]
    logger.info(f"[report] release archive {out} ({out.stat().st_size / 1e6:.1f} MB)")
    return {"path": out, "size_mb": out.stat().st_size / 1e6, "contents": contents, "with_checkpoints": with_ck}


def run(cfg, logger):
    env = load_json(run_dir(cfg) / "environment.json") if (run_dir(cfg) / "environment.json").exists() else environment_info()
    R = Results(cfg)
    T = build_tables(R, env, cfg)
    tdir = write_tables(T, cfg)
    logger.info(f"[report] {len(T)} tables -> {tdir}")
    figs = Figures(R, cfg).all(logger)
    logger.info(f"[report] {len(figs)} figures -> {run_dir(cfg, 'results', 'figures')}")
    bundle = make_bundle(cfg, logger)
    doc = resolve_path(cfg["paths"]["manuscript_docx"])
    comments = extract(doc) if doc.exists() else []
    logger.info(f"[report] {len(comments)} reviewer comments extracted from {doc.name}")
    path = run_dir(cfg, "results") / "reviewer_report.html"
    Report(cfg, R, figs, T, env, bundle).render(comments, path)
    logger.info(f"[report] reviewer report -> {path}")
    # the release archive is rebuilt so that it also contains the final report
    make_bundle(cfg, logger)
    return path
