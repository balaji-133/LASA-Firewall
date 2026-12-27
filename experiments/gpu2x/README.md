# Main run `gpu2x`

The run behind every number, table and figure of the revised manuscript.
Profile [`configs/profiles/gpu2x.yaml`](../../configs/profiles/gpu2x.yaml), seeds 0–4, Kaggle
NVIDIA Tesla T4, 493 min in total. The replicate run [`../gpu2x_replicate/`](../gpu2x_replicate/)
has exactly the same structure.

## Files

| Path | Contents |
|---|---|
| `config_snapshot.yaml` | Complete configuration of this run (all hyperparameters, as executed) |
| `environment.json` | Hardware and software versions recorded at run time |
| `run.log` | Full timestamped log: every epoch of every model, every benchmark job |
| `processed/<dataset>_manifest.json` | Held-out families, family counts, partition sizes, partition hashes (SHA-256), preprocessing summary |
| `processed/<dataset>_split_ids.csv.gz` | Sample id, partition (train / val / test / holdout), label and family of **every** sample used |
| `processed/<dataset>_preprocessor.joblib` | Fitted preprocessing, fitted on training data only (categorical frequency encoding, median imputation, dropped constant features, log1p of heavy-tailed features, standardisation) |
| `outputs/<dataset>/seed<k>_<model>.npz` | Per-sample outputs of each model and seed on the val / test / holdout partitions (probabilities; novelty scores for students) |
| `outputs/<dataset>/seed<k>_<model>.json` | Training history per epoch, best epoch, best validation loss, train time, parameter count, calibration temperature |
| `outputs/<dataset>/seed<k>_fusion.json` | Tier-2 fusion weight selected on validation |
| `results/predictions/<dataset>_seed<k>_lasa.csv.gz` | Per-sample predictions of LASA-Firewall: id, family, label, each tier's score, Tier-0 allow, novelty, resolving tier, final score and decision |
| `results/detection.json` | All offline metrics (per seed, per dataset, micro and macro aggregates, τ sweep, selected thresholds) |
| `results/benchmark.json` | Summaries of all workload replays (settings, reference configurations, workloads, saturation, transitions, λ sweep) |
| `benchmark/<job>_units.csv.gz` | One row per inspection unit: arrival, start and end times, service and end-to-end latency, resolving tier, τ and e at that moment, per-tier times |
| `benchmark/<job>_controller_log.csv` | **Controller log**: one timestamped row per 1 s control interval (observed P95, EWMA, budget, τ, e, action, queue length, Tier-2 fraction) |
| `benchmark/<job>_resources.csv` | Process CPU %, system CPU %, memory (RSS) and GPU utilisation sampled every 0.5 s |
| `benchmark/<job>_summary.json`, `<job>_job.json` | Summary statistics and exact settings of each replay |
| `results/tables/` | Every table as `.xlsx` and `.csv` (`ALL_TABLES.xlsx` = all in one workbook) |
| `results/figures/` | Every figure as a 300 dpi PNG |

Benchmark job names: `ref_<configuration>_r<k>` (reference comparison and ablations, 3 replays
each), `wl_<workload>_r<k>` (workload conditions), `sat_<configuration>_r<k>` (saturation
throughput), `trans_r<k>` (workload transitions), `lam_<λ>_r0` (EWMA sensitivity).

Not in git (large or derivable): trained checkpoints (`models/`) and preprocessed feature
matrices (`processed/*.npz`). Both are in the GitHub release; see the main
[README](../../README.md#8-trained-checkpoints).

## Manuscript tables and figures

| Manuscript item | File in `results/tables/` or `results/figures/` |
|---|---|
| Table 2: implemented tiers and measured stage times | `Table_02_measured` |
| Table 4: detection performance of the four configurations | `Table_04` |
| Table 5: latency | `Table_05` |
| Table 6: per-dataset results with micro and macro aggregates | `Table_06` |
| Table 7: workload conditions | `Table_07` |
| Table 8: resource use and saturation throughput | `Table_08` |
| Table 9: ablations | `Table_09` |
| Table 10: five-run summary | `Table_10` |
| Table S1: F1/P95 efficiency ratio | `Table_S1` |
| Table S2: EWMA λ sensitivity | `Table_S2` |
| Table S3: τ sweep (validation = selection, test = reporting) | `Table_S3_val`, `Table_S3_test` |
| Table S5: workload transitions (adaptation and recovery) | `Table_S5` |
| Tables S6.1–S6.3: run-level values | `Table_S6_1`, `Table_S6_2`, `Table_S6_3` |
| Table S8: partitions, class counts, partition ids | `Table_S8` |
| Table S9: model and training settings | `Table_S9` |
| Table S10: every run of every configuration | `Table_S10` |
| Table S11: workload generation (configured vs. executed) | `Table_S11` |
| Table S12: controller parameters | `Table_S12` |
| Table S13: 95 % confidence intervals | `Table_S13` |
| Table S14: operational configuration | `Table_S14` |
| Held-out families and sample counts | `Holdout_families` |
| Feature-token mapping | `Token_mapping` |
| Tier-0 threshold selection | `Tier0_threshold_selection` |
| Confusion matrices of LASA-Firewall | `Confusion_LASA` |
| Training log (epochs, best epoch, validation loss) | `Training_log` |
| Table of Materials | `Table_of_Materials` |
| Figure 2: detection performance | `Figure_02_detection.png` |
| Figure 3: latency | `Figure_03_latency.png` |
| Figure 4: detection vs. latency (A: F1; B: P95 / P99 latency and F1/P95 ratio on a separate axis) | `Figure_04_tradeoff.png` |
| Figure 5: per-dataset results | `Figure_05_datasets.png` |
| Figure 6: workload conditions | `Figure_06_workloads.png` |
| Figure 7: resource use | `Figure_07_resources.png` |
| Figure 8: EWMA λ sensitivity | `Figure_08_lambda.png` |
| Figure 9: τ sensitivity | `Figure_09_tau.png` |
| Figures 10–11: ablations (P95, F1) | `Figure_10_ablation_p95.png`, `Figure_11_ablation_f1.png` |
| Figure 12: workload transitions | `Figure_12_transitions.png` |
| Figure 13: run-level results | `Figure_13_runs.png` |
| Figures S3–S4: throughput / F1 and latency under workloads (same data as Table 7) | `Figure_S3_throughput_f1.png`, `Figure_S4_latency_workloads.png` |
| Figure S5: controller timeline (from `benchmark/trans_r0_controller_log.csv`) | `Figure_S5_controller_timeline.png` |
| Figure S6: ROC curves | `Figure_S6_roc.png` |

Figure 1 (architecture diagram) and Tables 1 and 3 are descriptive and are not generated by
the code.

## Regenerating the tables and figures

From the repository root:

```bash
# tables and figures from the saved outputs (no data or GPU needed)
python run.py --profile gpu2x --stage report --set paths.work_dir=experiments

# additionally recompute all detection metrics from the per-sample outputs
# (first extract processed_gpu2x.zip from the release into this folder)
python run.py --profile gpu2x --stage evaluate --set paths.work_dir=experiments
```

For the replicate, use `--set paths.run_dir=experiments/gpu2x_replicate` instead of
`--set paths.work_dir=experiments`.
