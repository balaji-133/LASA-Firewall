# Published experimental runs

| Folder | Role | Finished (UTC) | Duration |
|---|---|---|---|
| [`gpu2x/`](gpu2x/) | **Main run.** Source of every number, table and figure in the revised manuscript. Trained checkpoints are in the GitHub release. | 2026-12-27 04:16 | 493 min |
| [`gpu2x_replicate/`](gpu2x_replicate/) | Independent repeat of the same configuration, published to show run-to-run variation. Not used in the manuscript. | 2026-12-27 10:10 | 513 min |

Both runs used the same code, the profile [`gpu2x`](../configs/profiles/gpu2x.yaml), the same
hardware (Kaggle, NVIDIA Tesla T4) and seeds 0–4. Their data partitions are identical: same sample ids,
and the processed feature matrices match byte for byte. They differ only because GPU training
is not bit-for-bit deterministic. Tier 0 runs on the CPU, so its detection results are identical in both.

## Main run vs. replicate

Mean over 5 seeds (detection) or 3 replays (latency, moderate workload of 25 units/s).
Format: main / replicate.

| Configuration | F1 (%) | FPR (%) | Unseen-family TPR (%) | Mean latency (ms) | P95 latency (ms) |
|---|---|---|---|---|---|
| Tier 0 only | 98.14 / 98.14 | 1.65 / 1.65 | 76.95 / 76.95 | 2.87 / 3.11 | 4.11 / 4.52 |
| Static lightweight transformer | 97.44 / 97.45 | 1.94 / 1.98 | 77.73 / 78.05 | 3.88 / 3.76 | 5.57 / 5.41 |
| BERT-base | 97.61 / 97.54 | 1.88 / 1.87 | 75.98 / 75.40 | 13.02 / 12.85 | 24.09 / 23.41 |
| LASA-Firewall | 97.73 / 97.68 | 1.67 / 1.73 | 75.59 / 75.48 | 10.40 / 10.82 | 24.94 / 25.28 |

Ablations, F1 (%) / P95 (ms), main → replicate:

| Configuration | Main | Replicate |
|---|---|---|
| LASA-Firewall | 97.73 / 24.94 | 97.68 / 25.28 |
| Without Tier 0 | 97.70 / 22.75 | 97.65 / 22.47 |
| Fixed inference depth | 97.73 / 30.52 | 97.68 / 29.73 |
| Without knowledge distillation | 97.73 / 24.69 | 97.77 / 26.11 |
| Without Tier 2 | 97.50 / 9.48 | 97.50 / 10.01 |

Sources: `results/tables/Table_04.csv`, `Table_05.csv` and `Table_09.csv` in each folder.

The conclusions are the same in both runs:
* Tier 0 alone has the highest F1.
* LASA-Firewall's F1 is within about 0.1 points of BERT-base, with lower mean latency and a similar P95.
* The controller lowers P95 relative to fixed inference depth.
* Knowledge distillation does not change F1 measurably. In the replicate, the no-KD student is
  slightly higher.

## Folder structure (identical for both runs)

[`gpu2x/README.md`](gpu2x/README.md) describes every file and maps each manuscript table and
figure to its source.
