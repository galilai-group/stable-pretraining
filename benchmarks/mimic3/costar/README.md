# COSTAR on MIMIC-III

This benchmark compares random encoder initialization with `spt.COSTAR`
pretraining on the five published MIMIC-III synthetic cohorts for seeds 17,
43, 44, 91, and 95.
Both arms use all source-training labels and the same 10% target-training subset.

## Counterfactual RMSE

| Target-domain evaluation | Without SSL | With `spt.COSTAR` pretraining | Relative RMSE change |
|---|---:|---:|---:|
| Zero-shot | 0.52725 ± 0.09028 | 0.52539 ± 0.09448 | −0.352% |
| After target fine-tuning | 0.52744 ± 0.09194 | 0.52582 ± 0.09370 | −0.308% |

The epoch caps were 200 for SSL and 100 for each supervised stage, with
patience 20 at every stage. SSL ran for 45, 37, 200, 35, and 44 epochs in seed
order. Source training reached 100 epochs for both arms, and target
fine-tuning stopped after 31–50 epochs.

RMSE values are means ± sample standard deviations across the five seeds.
For each run, the metric averages the first six horizon RMSEs in standardized
outcome units. Each horizon uses
`sqrt((SSE_y1 + SSE_y2) / valid_origin_count)`. Horizon 1 uses the one-step
intervention cases, and horizons 2–11 use the sequential cases. Evaluation
saves the per-outcome squared-error totals and valid-origin counts for all
eleven horizons.

The cohorts can share underlying clinical patients across simulation seeds.

## Prepare, train, and evaluate

Install the repository with `python -m pip install -e .`. The preparation
command accepts the published archive or an extracted directory that preserves
its layout. Allow about 40 GB of temporary disk space to decode the largest
cohort, plus space for the exported arrays.
[Download the pre-generated cohorts](https://zenodo.org/record/8412226/files/all_needed_data.tar.gz).

```bash
python -m benchmarks.mimic3.costar.prepare \
  --archive /path/to/all_needed_data.tar.gz --output /path/to/prepared
python -m benchmarks.mimic3.costar.train \
  --data-catalog /path/to/prepared/catalog.json --run-dir /path/to/run --device cuda \
  --ssl-epochs 200 --supervised-epochs 100 --patience 20
python -m benchmarks.mimic3.costar.evaluate evaluate \
  --data-catalog /path/to/prepared/catalog.json --run-dir /path/to/run --device cuda
python -m benchmarks.mimic3.costar.evaluate summarize \
  --evaluation /path/to/run/evaluation/evaluation.json
```

| Stage | Batch or chunk size |
|---|---:|
| SSL training | 64 patients |
| Source and target supervised training | 32 patients |
| SSL and supervised validation | 128 patients |
| Counterfactual history encoding | 128 patients |
| Counterfactual scoring | 1,024 intervention cases |

All stages run through `spt.Manager` on a single device in float32, using Adam
with a learning rate of 0.001 and zero weight decay. Training retains incomplete
batches. The SSL stage monitors contrastive loss on the source validation split
and transfers the final `spt.COSTAR` online encoder.
During source training and target fine-tuning, both arms validate every epoch
on the same factual validation split for that domain. Zero-shot evaluation and
target fine-tuning use each arm's source checkpoint with the lowest
patient-weighted validation loss. Target evaluation uses each arm's checkpoint
with the lowest target validation loss.

Both supervised arms use the same history pooling and prediction head
architecture. Reuse the output directory and arguments to resume an
interrupted run.

The pre-generated cohort histories contain cached covariates at `X_(j+1)`,
previous treatments `A_(j-1)`, and observed outcomes `Y_j`. Evaluation scores
the source and target checkpoints for each arm using the same data catalog as
training.
