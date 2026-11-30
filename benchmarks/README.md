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
These existing results have not been rerun after the numerical guard change.

## Notes

- The data directory will be created automatically if it doesn't exist
- Downloaded datasets are cached and won't be re-downloaded unless deleted
- Make sure you have sufficient disk space in your chosen data directory
