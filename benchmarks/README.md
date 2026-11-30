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

# BYOL
python benchmarks/cifar10/byol-resnet18.py

# VICReg
python benchmarks/cifar10/vicreg-resnet18.py

# Barlow Twins
python benchmarks/cifar10/barlow-resnet18.py

# NNCLR
python benchmarks/cifar10/nnclr-resnet18.py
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

## Notes

- The data directory will be created automatically if it doesn't exist
- Downloaded datasets are cached and won't be re-downloaded unless deleted
- Make sure you have sufficient disk space in your chosen data directory
