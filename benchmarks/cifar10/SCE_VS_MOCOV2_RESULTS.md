# SCE vs. MoCo v2: CIFAR-10 frozen-feature benchmark

This benchmark evaluates the implementation of **Similarity Contrastive Estimation (SCE)** against the repository's existing **MoCo v2** method, using the same backbone, data, training budget, and frozen-feature evaluation. An untrained backbone is included to indicate whether SSL training improves representations.

## Results

| Model | Frozen weighted 5-NN top-1 accuracy | Improvement over untrained |
| --- | ---: | ---: |
| Untrained ResNet18 | 34.49% | — |
| SCE | **53.62%** | **+19.13 percentage points** |
| MoCo v2 | **55.68%** | **+21.19 percentage points** |

SCE trails the repository's MoCo v2 implementation by **2.06 percentage points** under this configuration, while outperforming the untrained backbone substantially. These are results from **one seed (42)** and should not be interpreted as a statistically significant ranking or as published-paper reproduction numbers.

## Experimental setup

| Setting | Value |
| --- | --- |
| Dataset | CIFAR-10; first 25,000 training images for self-supervised training and feature bank; all 10,000 test images for evaluation |
| Backbone | CIFAR-10-adapted ResNet18 (low-resolution stem), randomly initialized |
| Projection head | 512 → 2048 → 128 (configuration `--projector-hidden 2048 --projector-dim 128`) |
| Models | `stable_pretraining.methods.sce.SCE`; repository `stable_pretraining.methods.mocov2.MoCov2` |
| Training | 50 epochs; 195 full batches per epoch; **9,750 optimizer steps per method** |
| Batch | **128 global** (one NVIDIA Tesla T4 GPU; per-device batch 128) |
| Optimizer | SGD; initial learning rate 0.03; momentum 0.9; weight decay 0.0001; cosine learning-rate schedule per epoch |
| Queue capacity | 8,192 embeddings |
| Student temperature | 0.2 for both methods |
| SCE target temperature / hard-target mixing weight | 0.05 / 0.5 |
| Momentum teacher EMA | 0.999 |
| Training precision | Automatic mixed precision (CUDA fp16) |
| Random seed | 42 |
| Evaluation | Frozen **momentum-teacher backbone** features; weighted cosine kNN (`k=5`, temperature 0.07); deterministic evaluation transforms |

### Augmentations

Both methods receive two **independently sampled views from the same** augmentation family: `RandomResizedCrop(32, scale=(0.2, 1.0))`, `RandomHorizontalFlip(0.5)`, `RandomApply(ColorJitter(0.4, 0.4, 0.2, 0.1), p=0.8)`, `RandomGrayscale(p=0.2)`, followed by tensor conversion and CIFAR-10 normalization. Evaluation uses tensor conversion and normalization without random augmentations.

This is a **matched controlled comparison** rather than a paper-faithful reproduction of SCE's asymmetric student/teacher augmentations. The training subset is selected by dataset order (the first 25,000 images), not by class-stratified sampling.

### Reproduction

Install this repository and its dependencies, then run from the repository root:

```bash
python benchmarks/cifar10/sce_vs_mocov2.py \
  --method both \
  --data-dir ./data/cifar10 \
  --epochs 50 \
  --batch-size 128 \
  --queue-length 8192 \
  --train-limit 25000 \
  --eval-bank-limit 25000 \
  --eval-test-limit 10000 \
  --seed 42 \
  --output-dir ./runs/sce_vs_mocov2_25k_50ep
```

The script saves the resolved configuration, per-epoch loss logs, final kNN results, and training checkpoints in the output directory. The result values above were transcribed from the successful Colab run; associated run artifacts were saved in Google Drive at `sce_25k_corrected/` and are not included in this repository.

## Interpretation and limitations

- SCE achieves **53.62%** frozen 5-NN accuracy versus **34.49%** for the identically initialized untrained baseline, demonstrating substantial improvement in representation usefulness under this evaluation.
- The existing MoCo v2 implementation reaches **55.68%**. The two methods optimize different objectives, so their raw training-loss values are **not directly comparable**.
- When these results were measured, the repository's MoCo v2 implementation queued current-batch keys *before* its loss, whereas SCE reads the previous queue and inserts current keys *after* its loss. MoCo v2 now does the same as SCE, so its result here is from the old order.
- Only one random seed, half the CIFAR-10 training split, and frozen kNN evaluation were used. No confidence intervals, linear-probe evaluation, full-dataset training, or hyperparameter search are claimed.
- Actual data order and augmentation draws are deterministically seeded by the script, but exact bitwise reproducibility across software/hardware environments is not guaranteed.

See [`sce_vs_mocov2.py`](./sce_vs_mocov2.py) for executable configuration and evaluation code.
