"""Build kaggle/LASA_gpu2x.ipynb. Embeds the files that changed after the code dataset was uploaded."""
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
CHANGED = ["lasa/__init__.py", "lasa/utils.py", "lasa/reporting/report.py", "configs/profiles/gpu2x.yaml"]

SETUP = r'''# CELL 1 - find the inputs, copy the code, install packages
import glob, os, shutil, subprocess, sys
def find(pattern):
    hits = sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True), key=len)
    assert hits, f"NOT FOUND: {pattern} -> attach the missing dataset with + Add Input"
    return hits[0]
E = os.path.dirname(find("train_features_0.jsonl"))
M = find("Obfuscated-MalMem2022.csv")
C = os.path.dirname(find("Wednesday-workingHours.pcap_ISCX.csv"))
D = find("76941R1*.docx")
CODE = os.path.dirname(find("lasa_firewall/run.py"))
assert len(glob.glob(f"{E}/train_features_*.jsonl")) == 6 and os.path.exists(f"{E}/test_features.jsonl"), "EMBER files missing"
assert len(glob.glob(f"{C}/*.csv")) == 8, "CICIDS2017 should have 8 CSV files"
shutil.copytree(CODE, "/kaggle/working/lasa_firewall", dirs_exist_ok=True)
os.chdir("/kaggle/working/lasa_firewall")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers>=4.36,<5",
                "pyyaml", "openpyxl", "lxml", "psutil"], check=True)
import torch
assert torch.cuda.is_available(), "GPU is OFF -> Settings > Accelerator > GPU T4 x2"
ARGS = f'--set "paths.ember_dir={E}" --set "paths.malmem_csv={M}" --set "paths.cicids_dir={C}" --set "paths.manuscript_docx={D}"'
print("EMBER :", E, "\nMalMem:", M, "\nCICIDS:", C, "\nDocx  :", D, "\nGPU   :", torch.cuda.get_device_name(0), "\nready")'''

RUN = r'''# LAST-BUT-ONE CELL - the full run (about 8.5-9 hours)
!python run.py --profile gpu2x {ARGS}'''

ZIP = r'''# LAST CELL - pack everything into 2 zips
import os, shutil, zipfile
os.chdir("/kaggle/working")
src = "/kaggle/working/LASA_work/gpu2x"
done = os.path.exists(f"{src}/results/reviewer_report.html")
if done:
    shutil.make_archive("/kaggle/working/LASA_gpu2x_results", "zip", f"{src}/results")
shutil.make_archive("/kaggle/working/LASA_gpu2x_full", "zip", src)
ok = zipfile.ZipFile("/kaggle/working/LASA_gpu2x_full.zip").testzip() is None
if done and ok:   # leave only the zips, so the Output tab is easy to use
    for d in ("LASA_work", "hf_cache", "lasa_firewall"):
        shutil.rmtree(f"/kaggle/working/{d}", ignore_errors=True)
print("ALL DONE - zips ready" if done and ok else "RUN INCOMPLETE - read the log of the cell above")'''

def cell(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": src.splitlines(keepends=True)}
cells = [cell(SETUP)]
for f in CHANGED:
    cells.append(cell(f"%%writefile /kaggle/working/lasa_firewall/{f}\n" + (ROOT / f).read_text(encoding="utf-8")))
cells += [cell(RUN), cell(ZIP)]
nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 4, "metadata": {
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
    "language_info": {"name": "python"},
    "kaggle": {"accelerator": "nvidiaTeslaT4", "isGpuEnabled": True, "isInternetEnabled": True}}}
out = ROOT / "kaggle" / "LASA_gpu2x.ipynb"
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
print(out, len(cells), "cells")
