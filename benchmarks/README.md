# Stable-Pretraining Benchmarks

This directory contains benchmark scripts for various self-supervised learning methods.

## Data Storage Configuration

By default, datasets are stored in `~/.cache/stable-pretraining/data/`. This location can be customized in two ways:

### Option 1: Environment Variable (Recommended)

Set the `STABLE_PRETRAINING_DATA_DIR` environment variable to specify a custom data directory:

```bash
# Set for current session
export STABLE_PRETRAINING_DATA_DIR=/path/to/your/data

# Or set permanently in your shell configuration (~/.bashrc, ~/.zshrc, etc.)
echo 'export STABLE_PRETRAINING_DATA_DIR=/path/to/your/data' >> ~/.bashrc
```

### Option 2: Default Location

If no environment variable is set, data will be stored in:
- `~/.cache/stable-pretraining/data/` (Linux/Mac)
- `C:\Users\<username>\.cache\stable-pretraining\data\` (Windows)

Each dataset will be stored in its own subdirectory (e.g., `cifar10/`, `imagenet/`, etc.).

## Running Benchmarks

### CIFAR-10 Benchmarks

```bash
# SimCLR
python benchmarks/cifar10/simclr-resnet18.py

# Alignment and Uniformity (same training setup as SimCLR)
python benchmarks/cifar10/align-uniform-resnet18.py

# BYOL
python benchmarks/cifar10/byol-resnet18.py

# MEC (mec-compare-resnet18.py runs the MEC vs BYOL vs SimSiam comparison)
python benchmarks/cifar10/mec-resnet18.py

# VICReg
python benchmarks/cifar10/vicreg-resnet18.py

# Barlow Twins
python benchmarks/cifar10/barlow-resnet18.py

# CPLearn
python benchmarks/cifar10/cplearn-resnet18.py

# NNCLR
python benchmarks/cifar10/nnclr-resnet18.py

# FroSSL (downloads CIFAR-10 when needed)
python benchmarks/cifar10/frossl-resnet18.py --download

# LFR (single unaugmented view; --cycles sets the budget)
python benchmarks/cifar10/lfr-resnet18.py --cycles 50

# MMCR (--method simclr trains the matched baseline; see stable_pretraining/methods/mmcr/guide.rst)
python benchmarks/cifar10/mmcr-resnet18.py --download --save-backbones

# Frozen ridge probe on the MMCR encoder snapshots
python benchmarks/cifar10/frozen_probe.py \
    --snapshot initial=mmcr-cifar10/initial-backbone.pt \
    --snapshot final=mmcr-cifar10/final-backbone.pt

# EquiMod
python benchmarks/cifar10/equimod-resnet18.py

# TWIST
python benchmarks/cifar10/twist-resnet18.py

# TWIST on Imagenette (ViT-S/16)
MAX_EPOCHS=200 python benchmarks/imagenet10/twist-vit-small.py

# ReSA, then its paper-protocol linear and 5-NN evaluation
python benchmarks/cifar10/resa-resnet18.py
python benchmarks/cifar10/resa-resnet18-eval.py --ckpt path/to/last.ckpt

# RotNet
python benchmarks/cifar10/rotnet-nin.py
```

### CorInfoMax CIFAR-10 benchmark

[`cifar10/corinfomax-resnet18.py`](cifar10/corinfomax-resnet18.py) runs
pretraining, frozen linear fitting, and evaluation as separate phases through
`spt.Manager`. It uses a CIFAR-resolution ResNet-18 and a 2048–2048–64 projector.
The single-device recipe uses batch size **512** for **1,000 pretraining
epochs** and batch size **256** for **100 frozen linear-fitting epochs**.
Both batch sizes count original images; pretraining makes two views per image.
The pretraining batch size is also the global batch size, with no accumulation.

Run from the repository root, replacing the checkpoint placeholders with paths
printed by the preceding phase:

```bash
python benchmarks/cifar10/corinfomax-resnet18.py pretrain \
    --data-dir ./data/cifar10 --output-dir ./runs/corinfomax \
    --epochs 1000 --batch-size 512 --download
python benchmarks/cifar10/corinfomax-resnet18.py linear \
    --data-dir ./data/cifar10 --output-dir ./runs/corinfomax \
    --epochs 100 --batch-size 256 --checkpoint /absolute/path/to/pretrain.ckpt
python benchmarks/cifar10/corinfomax-resnet18.py evaluate \
    --data-dir ./data/cifar10 --output-dir ./runs/corinfomax \
    --batch-size 256 --checkpoint /absolute/path/to/linear.ckpt
```

To resume either training phase, use `--resume /absolute/path/to/phase.ckpt`
with the original phase, seed, batch size, epochs, and warmup settings. Loading
full training state requires a trusted local checkpoint.

The recorded run reports **92.75% final test top-1** and **99.84% final test
top-5** after linear fitting. Its best observed test top-1 was **92.85%**
(epoch 83; **99.86%** top-5), confirmed by a separate evaluation of that
checkpoint. These are frozen linear evaluations on the 10,000-image CIFAR-10
test split. The best test score is descriptive; report the final epoch as the
primary result rather than selecting a checkpoint by test accuracy. The
recorded pretraining log has 97 batches per epoch, consistent with the recipe's
batch size 512 and `drop_last=True`; linear-fitting logs explicitly show 256.
A rerun after the float32 numerical-guard change gave **92.76% / 99.83%**
final test top-1 / top-5 (best observed top-1 92.90%).

### Local DIM CIFAR-10 benchmark

[`cifar10/local-dim-dcgan.py`](cifar10/local-dim-dcgan.py) pretrains the
DCGAN-style encoder of Hjelm et al. (ICLR 2019) with `spt.LocalDIM`, then
evaluates the frozen `conv`, `fc` and `Y` features with the paper's Table 1
protocol. The reported runs use batch size **64** on **1 GPU** (global batch
64) for **1000 epochs**, with Adam(lr=1e-4, betas=(0.5, 0.999)).

```bash
# DIM(L), prior weight 0.1
python benchmarks/cifar10/local-dim-dcgan.py --out-dir runs/local-dim/gamma0.1

# Local objective only
python benchmarks/cifar10/local-dim-dcgan.py --prior-weight 0 --out-dir runs/local-dim/gamma0
```

### CIFAR-10 and CIFAR-100 ADNCE benchmarks

Run `python benchmarks/adnce_cifar10.py --help` for options. The
[ADNCE guide](../stable_pretraining/methods/adnce/guide.md) provides paired ADNCE and SimCLR
commands for both datasets.

### CIFAR-100 Benchmarks

[Rectified LpJEPA / ResNet-18](cifar100/README.md) includes the training command,
paper comparison, and three-seed results. This benchmark uses `--data-dir`
(default `./data`) for dataset storage.

```bash
# ReSA (the CIFAR-10 recipe with --dataset cifar100)
python benchmarks/cifar100/resa-resnet18.py
python benchmarks/cifar10/resa-resnet18-eval.py --ckpt path/to/last.ckpt --dataset cifar100
```

### ShapeNet55 Point-JEPA

One command pretrains for 500 epochs on the official ShapeNet55 train split and evaluates the trained encoder on ModelNet40. The downloader caches the archive, extracted point clouds, and split manifest under `shapenet55/` in the benchmark data directory. DataLoader workers read individual clouds from disk. SPT subsamples and augments each batch after device transfer.

```bash
UV_CACHE_DIR=/tmp/uv-cache uv run python benchmarks/shapenet55/point-jepa.py \
  --devices 1 --batch-size 64 --accumulate-steps 8
```

The example uses a global batch size of 64 (64 per GPU × 1 GPU) and an effective optimizer batch size of 512 (64 × 8 accumulation steps). Each epoch uses complete accumulation windows. BatchNorm and augmentation operate per microbatch, so changing the batch size or device count can affect the result even at the same optimizer batch size. To resume, keep these settings and add `--resume /absolute/path/to/checkpoints/last.ckpt`.

At the end of training, a callback evaluates the encoder on one device. SPT's `HFDataset` caches the pinned `jxie/modelnet40-2048` train and test splits under `modelnet40/`. The callback fits a linear SVM on frozen, max- and mean-pooled student features from train and logs overall accuracy on test as `eval/modelnet40_linear_svm_accuracy`. The paper reports 93.7 ± 0.2% over ten runs. [Point-JEPA paper](https://arxiv.org/html/2404.16432v6#S4.SS2)

To evaluate a saved checkpoint again, pass its path to `--evaluate`.

```bash
UV_CACHE_DIR=/tmp/uv-cache uv run python benchmarks/shapenet55/point-jepa.py \
  --evaluate /absolute/path/to/checkpoints/last.ckpt
```

For a reduced-model CPU check, run `UV_CACHE_DIR=/tmp/uv-cache uv run python benchmarks/shapenet55/point-jepa.py --smoke --accelerator cpu`. This runs two optimizer steps and evaluates on small ModelNet40 subsets.

### LeWorldModel (OGBench Cube)

This benchmark evaluates action-conditioned latent prediction
on the OGBench Cube Single Expert dataset using the native
Stable-Pretraining LeWM implementation.

#### Dataset

Download `cube_single_expert.tar.zst` from:
https://huggingface.co/datasets/quentinll/lewm-cube

Extract the dataset:

```bash
tar --use-compress-program=zstd -xf cube_single_expert.tar.zst
```

Install the additional dataset dependencies:

```bash
uv pip install h5py hdf5plugin
```

#### Running the benchmark

```bash
python benchmarks/ogbench_cube/lewm-vit-tiny.py \
    --data /path/to/cube_single_expert.h5 \
    --steps 20000 \
    --batch-size 16
```

#### Training configuration

- Training episodes: 900
- Held-out validation episodes: 100
- Training samples: 163,800
- Validation samples: 18,200
- Training steps: 2,000
- Batch size: 16
- History size: 3
- Prediction horizon: 1
- Frame skip: 5
- Embedding dimension: 192
- SIGReg weight: 0.09
- Optimizer: AdamW
- Learning rate: 5e-5
- Seed: 42

#### Results

| Metric | 2,000 steps | 20,000 steps |
|---|---:|---:|
| Prediction MSE | 0.040693 | 0.012487 |
| Persistence MSE | 0.396340 | 0.729714 |
| Shuffled action MSE | 0.639295 | 0.952279 |
| Embedding STD | 0.671959 | 0.891663 |
| Improvement over persistence | 89.73% | 98.29% |
| Effective rank | Not measured | 11.90 / 192 |

After 20,000 training steps, LeWM achieves a 98.29% reduction in held-out latent prediction error compared with the persistence baseline. Shuffling actions increases prediction error by approximately 76 times, providing evidence of action-conditioned learning.

#### Limitations

The benchmark uses a single seed and a reduced batch size of 16. Planning success was not evaluated. The low effective rank suggests possible partial dimensional collapse, despite strong predictive performance.

### Handwritten Digits: Sub-JEPA

```bash
python benchmarks/digits/subjepa.py --epochs 20 --seed 42 --output /tmp/subjepa-digits-42
```

This CPU diagnostic trains on action-controlled translations of sklearn's digits
dataset. See [the validation report](digits/subjepa_validation.md) for the full
protocol and reported results. It does not reproduce paper-scale planning tasks.

### Pendulum (LeHami)

CPU-scale world-model check on rendered pendulum videos; no download needed.
Global batch size 32 (single process). Setup, commands and results are in
[`pendulum/RESULTS.md`](pendulum/RESULTS.md).

```bash
python benchmarks/pendulum/lehami_pendulum.py --model lehami --out runs/lehami
```

### Distracted World Model: ControllabilityGramRegLoss vs. VCReg / SIGReg

CPU-scale 5-seed comparison of `ControllabilityGramRegLoss` (both latent-only
and pre-projector anchored), `VCRegLoss`, and `SlicedEppsPulley` (`SIGReg`) on
a 4-D coupled actuated plant embedded in `64-D` and `192-D` observations with
`15x` slow `AR(1)` + Noisy-TV clutter; no download needed. Protocol and 5-seed
tables are in [`world_model/README.md`](world_model/README.md).

```bash
python benchmarks/world_model/controllability_gramreg_vs_vcreg_sigreg.py \
    --obs-dims 64 192 --seeds 42 43 44 45 46 \
    --output outputs/gramreg-vs-vcreg-sigreg
```

## Notes

- The data directory will be created automatically if it doesn't exist
- Downloaded datasets are cached and won't be re-downloaded unless deleted
- Make sure you have sufficient disk space in your chosen data directory
