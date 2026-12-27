# LASA-Firewall

Code, configurations, trained checkpoints and experimental outputs for the manuscript
*"A Latency-Aware Self-Adaptive Lightweight Transformer Framework for Malware and Threat
Detection under Replayed Workloads"*.

Every table and figure of the revised manuscript was produced by this code. The run behind them
is published in [`experiments/gpu2x/`](experiments/gpu2x/). It includes logs, per-sample
outputs and predictions, controller logs and all tables and figures. An independent repeat of
the same configuration is in [`experiments/gpu2x_replicate/`](experiments/gpu2x_replicate/).
The trained checkpoints are attached to the GitHub release.

> **Archived copy (Zenodo):** DOI will be added here after the Zenodo record is published.

---

## Contents

1. [Where to find each reproducibility item](#1-where-to-find-each-reproducibility-item)
2. [Repository layout](#2-repository-layout)
3. [The method in brief](#3-the-method-in-brief)
4. [Published run and main results](#4-published-run-and-main-results)
5. [Installation](#5-installation)
6. [Reproducing the results](#6-reproducing-the-results)
7. [Datasets](#7-datasets)
8. [Trained checkpoints](#8-trained-checkpoints)
9. [Configuration](#9-configuration)
10. [Limitations](#10-limitations)

---

## 1. Where to find each reproducibility item

| Item | Location |
|---|---|
| Implementation code | [`lasa/`](lasa/), entry point [`run.py`](run.py) |
| Model configurations | [`configs/base.yaml`](configs/base.yaml), [`configs/profiles/`](configs/profiles/). The exact configuration of the published run is in [`experiments/gpu2x/config_snapshot.yaml`](experiments/gpu2x/config_snapshot.yaml). |
| Trained model checkpoints | GitHub release `v1.0`, files `checkpoints_gpu2x_<dataset>_seed0.zip` ([Section 8](#8-trained-checkpoints)) |
| Evaluation scripts | [`lasa/stages/evaluate.py`](lasa/stages/evaluate.py) (offline metrics), [`lasa/stages/benchmark.py`](lasa/stages/benchmark.py) and [`lasa/evaluation/workload.py`](lasa/evaluation/workload.py) (workload replay), [`lasa/evaluation/metrics.py`](lasa/evaluation/metrics.py) |
| Experimental outputs | [`experiments/gpu2x/`](experiments/gpu2x/): per-sample outputs of every model and seed, per-sample predictions, training log, summary JSON files. Independent repeat: [`experiments/gpu2x_replicate/`](experiments/gpu2x_replicate/) ([comparison](experiments/README.md)) |
| Controller logs | [`experiments/gpu2x/benchmark/*_controller_log.csv`](experiments/gpu2x/benchmark/): one timestamped row per control interval |
| Tables (Excel and CSV, one file per table) | [`experiments/gpu2x/results/tables/`](experiments/gpu2x/results/tables/) |
| Figures (300 dpi PNG, one file per figure) | [`experiments/gpu2x/results/figures/`](experiments/gpu2x/results/figures/) |
| Data partitions and held-out families | [`experiments/gpu2x/processed/`](experiments/gpu2x/processed/): sample ids of every partition, manifests with partition hashes |
| Run log and hardware | [`experiments/gpu2x/run.log`](experiments/gpu2x/run.log), [`experiments/gpu2x/environment.json`](experiments/gpu2x/environment.json) |

[`experiments/gpu2x/README.md`](experiments/gpu2x/README.md) describes every file of the run.
It also maps each manuscript table and figure to its source file.

---

## 2. Repository layout

```
LASA-Firewall/
├── run.py                     command-line entry point (all stages)
├── requirements.txt
├── configs/
│   ├── base.yaml              every setting; [paper] = from the manuscript, [impl] = implementation choice
│   ├── local.example.yaml     template for machine-specific paths
│   └── profiles/              data size / run length presets (smoke, laptop, gpu, gpu2x, paper)
├── lasa/
│   ├── data/                  dataset loaders, EMBER feature vectoriser, splits, preprocessing
│   ├── models/                Tier 0 (tier0.py), transformers (transformer.py), training and KD (train.py)
│   ├── pipeline/              decision rule (cascade.py), adaptive controller (controller.py), online pipeline (online.py)
│   ├── evaluation/            metrics (metrics.py), open-loop workload replay (workload.py)
│   ├── stages/                prepare -> train -> evaluate -> benchmark (one module per stage)
│   └── reporting/             tables, figures, report and release archive
├── dashboard/app.py           Streamlit dashboard (tables, figures, controller logs, live inspection)
├── kaggle/                    notebook used to run the published experiment on a Kaggle T4 GPU
└── experiments/
    ├── gpu2x/                 outputs of the published (main) run, see its README
    └── gpu2x_replicate/       independent repeat of the same configuration
```

---

## 3. The method in brief

```
 inspection unit ──► TIER 0  gradient-boosted trees + benign envelope + Mahalanobis anomaly
                       │        clearly benign ──► ALLOW
                       │ otherwise
                       ▼
                     TIER 1  4-layer distilled transformer (TinyBERT-4L init) + novelty score
                       │        confident and familiar ──► decision
                       │ confidence < τ  or  novelty > e
                       ▼
                     TIER 2  BERT-base teacher; probability fused with Tier 1 ──► decision

 ADAPTIVE CONTROLLER (every 1 s): EWMA of P95 latency vs. budget → adjusts τ and e
```

| Component | Implementation | Code |
|---|---|---|
| Tier 0 | scikit-learn HistGradientBoosting, per-feature benign envelope, Mahalanobis anomaly (Ledoit-Wolf, PCA). Allow threshold chosen on validation (false-allow ≤ 0.2 %). | [`lasa/models/tier0.py`](lasa/models/tier0.py) |
| Tier 1 | 4 layers, hidden 312, 12 heads, FFN 1200, initialised from `huawei-noah/TinyBERT_General_4L_312D`. Trained by knowledge distillation (β = 0.5, T = 4). Temperature-calibrated on validation. | [`lasa/models/transformer.py`](lasa/models/transformer.py), [`lasa/models/train.py`](lasa/models/train.py) |
| Novelty score | Class-conditional Mahalanobis distance of the Tier-1 [CLS] embedding, mapped to [0, 1] by the ECDF of validation distances | [`lasa/models/train.py`](lasa/models/train.py) |
| Tier 2 | BERT-base (`bert-base-uncased`), fine-tuned (the KD teacher). Final probability = w·p_teacher + (1 − w)·p_tier1, with w chosen on validation. | [`lasa/pipeline/online.py`](lasa/pipeline/online.py) |
| Decision rule | Escalate to Tier 2 iff max(p, 1 − p) < τ or novelty > e | [`lasa/pipeline/cascade.py`](lasa/pipeline/cascade.py) |
| Controller | EWMA (λ = 0.3), budget 20 ms, hysteresis 2 ms, steps Δτ = Δe = 0.02, τ ∈ [0.70, 0.90], e ∈ [0.60, 0.90], 1 s interval | [`lasa/pipeline/controller.py`](lasa/pipeline/controller.py) |
| Feature tokens | Features keep dataset order. Each token holds ⌈F/127⌉ features, so [CLS] + tokens ≤ 128. No truncation; the last token is zero-padded and masked. | [`lasa/models/transformer.py`](lasa/models/transformer.py) |
| Workload replay | Open-loop Poisson arrivals. Latency = completion − scheduled arrival, so queueing time is included. Each configuration runs in its own process, with CPU, memory and GPU sampled every 0.5 s. | [`lasa/evaluation/workload.py`](lasa/evaluation/workload.py) |

Ablations: *without KD* = the same student trained with cross-entropy only; *fixed inference
depth* = controller disabled, so τ and e stay at their initial values; *without Tier 0* and
*without Tier 2* remove that tier.

---

## 4. Published run and main results

| | |
|---|---|
| Profile | `gpu2x` ([`configs/profiles/gpu2x.yaml`](configs/profiles/gpu2x.yaml)) |
| Data | Class-balanced subsamples. Training sets: EMBER 56,000, CIC-MalMem-2022 14,000, CICIDS2017 56,000. Split 70 : 15 : 15 train : validation : test; three held-out families per dataset. |
| Seeds | 0, 1, 2, 3, 4. Each seed retrains Tier 0, the teacher and both students on the same partitions. |
| Hardware | Kaggle, NVIDIA Tesla T4, Intel Xeon @ 2.00 GHz (2 cores / 4 threads), 33.7 GB RAM |
| Software | Python 3.13, PyTorch 2.11 (CUDA 13.0), Transformers 4.57, scikit-learn 1.6 (full list: [`Table_of_Materials.csv`](experiments/gpu2x/results/tables/Table_of_Materials.csv)) |
| Run time | 493 min (8.2 h) for all stages: prepare 5, train 417, evaluate 0.2, benchmark 70.7, report 0.2 min ([`run.log`](experiments/gpu2x/run.log)) |
| Code version | The run used the code in this repository. Changes made since then affect only reporting text and path handling; training, evaluation and benchmark code are unchanged. The tables were regenerated from the run's saved outputs with the current code ([Section 6.1](#61-rebuild-every-table-and-figure-from-the-published-outputs-cpu-about-1-minute)). |

Detection on the pooled test partitions, mean ± SD over 5 seeds (from
[`Table_04.csv`](experiments/gpu2x/results/tables/Table_04.csv)):

| Configuration | F1 (%) | ROC-AUC | FPR (%) | Unseen-family TPR (%) | Tier-2 use (%) |
|---|---|---|---|---|---|
| Tier 0 only | 98.14 ± 0.07 | 0.9983 | 1.65 | 76.95 | 0 |
| Static lightweight transformer | 97.44 ± 0.10 | 0.9964 | 1.94 | 77.73 | 0 |
| BERT-base | 97.61 ± 0.23 | 0.9970 | 1.88 | 75.98 | 100 |
| **LASA-Firewall** | **97.73 ± 0.15** | **0.9975** | **1.67** | **75.59** | **19.0** |

Latency under the moderate workload (25 units/s), mean ± SD over 3 replays (from
[`Table_05.csv`](experiments/gpu2x/results/tables/Table_05.csv)):

| Configuration | Mean (ms) | P95 (ms) | P99 (ms) |
|---|---|---|---|
| Tier 0 only | 2.87 | 4.11 | 5.94 |
| Static lightweight transformer | 3.88 | 5.57 | 7.18 |
| BERT-base | 13.02 | 24.09 | 33.69 |
| **LASA-Firewall** | **10.40** | **24.94** | **35.64** |

All other results are in [`experiments/gpu2x/results/tables/`](experiments/gpu2x/results/tables/).
These include per-dataset results, workloads, resources, ablations, the τ and λ sweeps,
workload transitions, run-level values and confidence intervals. See
[Section 10](#10-limitations) for how to read them.

The replicate run gives the same conclusions, with differences of at most 0.07 points in F1
between the two runs for each configuration (LASA-Firewall 97.68 %, BERT-base 97.54 %); see
[`experiments/README.md`](experiments/README.md).

---

## 5. Installation

Python 3.10 or newer. A CUDA GPU is needed for training at the published scale; the
tables, figures and dashboard run on a CPU.

```bash
git clone https://github.com/balaji-133/LASA-Firewall.git
cd LASA-Firewall
pip install -r requirements.txt
```

For a CUDA build of PyTorch, follow https://pytorch.org/get-started/locally/ before
`pip install`. No API keys are needed. The two pretrained models are downloaded automatically
from the Hugging Face Hub on first use (about 0.5 GB).

---

## 6. Reproducing the results

There are three levels, from fastest to most complete.

### 6.1 Rebuild every table and figure from the published outputs (CPU, about 1 minute)

No datasets, GPU or training are needed.

```bash
python run.py --profile gpu2x --stage report --set paths.work_dir=experiments
```

This rewrites `experiments/gpu2x/results/tables/` and `results/figures/` from the saved metrics
(`results/detection.json`) and benchmark logs (`benchmark/`). Afterwards, `git status` lists only
the `.xlsx` files as modified, because Excel files store the time they were written. The CSV
tables and PNG figures come out byte-identical (`git diff --stat -- "*.csv" "*.png"` is empty).

To recompute all detection metrics as well, from the per-sample outputs of every model and
seed (`outputs/`), first extract `processed_gpu2x.zip` from the release into
`experiments/gpu2x/` (it holds the labels), then:

```bash
python run.py --profile gpu2x --stage evaluate --set paths.work_dir=experiments
python run.py --profile gpu2x --stage report   --set paths.work_dir=experiments
```

We checked both levels: the 29 regenerated tables are identical to the published ones. For the
replicate run, replace `--set paths.work_dir=experiments` with
`--set paths.run_dir=experiments/gpu2x_replicate`.

### 6.2 Browse the results in the dashboard

```bash
python -m streamlit run dashboard/app.py
```

Choose the run `experiments/gpu2x` in the sidebar. The tabs show tables, figures and controller
logs (τ, e, EWMA and P95 against time). The **Live inspection** tab passes a real test sample
through Tier 0 → 1 → 2 and shows the timing of each tier. It needs the checkpoints and the
processed data from the release ([Section 8](#8-trained-checkpoints)).

### 6.3 Full re-run from the raw datasets

1. Download the three datasets ([Section 7](#7-datasets)).
2. Copy `configs/local.example.yaml` to `configs/local.yaml` and set the dataset paths and
   an output folder with a few GB of free space.
3. Run all stages: prepare → train → evaluate → benchmark → report.

```bash
python run.py --profile smoke    # pipeline check on tiny data (about 15 min on a T4)
python run.py --profile gpu2x    # published configuration (8.2 h on a Kaggle T4)
```

A single stage can be run with `--stage prepare|train|evaluate|benchmark|report`. Any setting
can be changed without editing files, e.g. `--set teacher.epochs=3`. If a run is interrupted,
run the same command again: finished work is cached and skipped.

The published run used the notebook [`kaggle/LASA_gpu2x.ipynb`](kaggle/LASA_gpu2x.ipynb) on a
Kaggle T4 GPU (12 h session limit). The profile `gpu2x` writes to `/kaggle/working`. On another
machine, add `--set paths.work_dir=runs --set paths.hf_cache=runs/hf_cache`.

Outputs go to `<work_dir>/<profile>/`, with the same structure as `experiments/gpu2x/`.

Training uses GPU kernels whose results can differ slightly from run to run, so a re-run
reproduces the published numbers closely but not to every digit. Seeds and partitions are fixed.

---

## 7. Datasets

The datasets are not redistributed here; download them from their original sources.

| Dataset | Source | Files expected by the loader |
|---|---|---|
| EMBER 2018 (feature version 2) | https://github.com/elastic/ember | Folder with `train_features_0.jsonl` … `train_features_5.jsonl` and `test_features.jsonl` |
| CIC-MalMem-2022 | https://www.unb.ca/cic/datasets/malmem-2022.html | `Obfuscated-MalMem2022.csv` |
| CICIDS2017 | https://www.unb.ca/cic/datasets/ids-2017.html | Folder `MachineLearningCVE` with its 8 CSV files |

Set their locations in `configs/local.yaml` (`paths.ember_dir`, `paths.malmem_csv`,
`paths.cicids_dir`) or with `--set`. Held-out families are chosen automatically with split
seed 2024. The exact sample ids of every partition are in
[`experiments/gpu2x/processed/*_split_ids.csv.gz`](experiments/gpu2x/processed/).

---

## 8. Trained checkpoints

The checkpoints are too large for git (each BERT-base teacher is about 423 MB), so they are
attached to the GitHub release **v1.0** (Releases, on the right of the repository page).

| Release file | Contents |
|---|---|
| `checkpoints_gpu2x_ember_seed0.zip` | Tier 0, BERT-base teacher (Tier 2), KD student (Tier 1), no-KD student, fusion weight, calibration: EMBER, seed 0 |
| `checkpoints_gpu2x_malmem_seed0.zip` | the same for CIC-MalMem-2022 |
| `checkpoints_gpu2x_cicids_seed0.zip` | the same for CICIDS2017 |
| `processed_gpu2x.zip` | preprocessed feature matrices and labels of all partitions (needed for re-evaluation and the live inspection tab; identical for both runs) |
| `SHA256SUMS.txt` | checksums of the files above |

Extract them into `experiments/gpu2x/`. The zips already contain the `models/` and
`processed/` folders:

```bash
cd experiments/gpu2x
unzip ../../checkpoints_gpu2x_ember_seed0.zip    # -> models/ember/seed0/...
unzip ../../processed_gpu2x.zip                  # -> processed/*.npz
```

Checkpoints were saved for seed 0 only (`experiments.save_checkpoints_for_seeds: [0]` in
`configs/base.yaml`) and are published for the main run. The per-sample outputs of all five
seeds, which every reported metric is computed from, are in
[`experiments/gpu2x/outputs/`](experiments/gpu2x/outputs/).

---

## 9. Configuration

Settings are merged in this order (later wins):

1. [`configs/base.yaml`](configs/base.yaml): every hyperparameter. `[paper]` = value from the
   manuscript; `[impl]` = implementation choice the manuscript did not specify.
2. `configs/local.yaml`: optional, git-ignored, machine-specific paths.
3. [`configs/profiles/<name>.yaml`](configs/profiles/): data size and run length.
4. `--set key=value` on the command line.

| Profile | Purpose | Training size per class (EMBER / MalMem / CICIDS) |
|---|---|---|
| `smoke` | pipeline check | 300 / 300 / 300 total per class |
| `laptop` | CPU-only, small scale | 700 / 700 / 700 total per class |
| `gpu` | first GPU run | 20,000 / 5,000 / 20,000 total per class |
| `gpu2x` | **published run** | 40,000 / 10,000 / 40,000 total per class (70 % used for training) |
| `paper` | full manuscript sizes (Table S8) | 200,000 / 5,000 / 428,572 total per class; several GPU-days |

---

## 10. Limitations

These are taken directly from the published tables:

* **Tier 0 alone is the most accurate configuration** (F1 98.14 % vs. 97.73 % for LASA-Firewall)
  and the fastest on these tabular datasets. The cascade's advantage is over BERT-base alone:
  comparable F1 with 20 % lower mean latency, using BERT-base for 19 % of units.
* **P95 latency of LASA-Firewall is 3.5 % higher than BERT-base** under the moderate workload
  (24.94 vs. 24.09 ms), and above the 20 ms budget. The controller therefore reaches its
  limits (τ = 0.70, e = 0.90) early, and the recovery criterion was not met in any replay
  ([`Table_S5.csv`](experiments/gpu2x/results/tables/Table_S5.csv)). Compared with fixed
  inference depth, the controller lowers P95 by 18 % (24.94 vs. 30.52 ms).
* **Knowledge distillation did not change F1** in this run (97.73 % with and without KD,
  [`Table_09.csv`](experiments/gpu2x/results/tables/Table_09.csv)).
* **Unseen-family detection is limited on CICIDS2017** (TPR 45 %,
  [`Table_06.csv`](experiments/gpu2x/results/tables/Table_06.csv)).
* The F1 under workload (about 91.7 %, Table 7) is lower than the offline F1, because the
  replay stream includes the unseen-family holdout partition.
* The λ sweep uses one replay per value, so differences between λ values are within noise.
* The run uses class-balanced subsamples, not the full datasets, and latency depends on the
  hardware listed in Section 4.
