# Replicate run `gpu2x_replicate`

An independent repeat of the main run [`../gpu2x/`](../gpu2x/): same code, same profile
`gpu2x`, same partitions, same hardware (Kaggle, NVIDIA Tesla T4), seeds 0–4, 513 min.
It is published to show run-to-run variation. **The manuscript uses the main run, not this
one.** The two runs are compared in [`../README.md`](../README.md).

The folder structure and file formats are the same as in the main run; see
[`../gpu2x/README.md`](../gpu2x/README.md). Trained checkpoints are published for the main run
only.

Regenerate the tables and figures from the repository root:

```bash
python run.py --profile gpu2x --stage report --set paths.run_dir=experiments/gpu2x_replicate
```
