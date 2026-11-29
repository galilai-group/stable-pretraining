#!/bin/bash
#SBATCH --partition=gpus
#SBATCH --gres=gpu:1
#SBATCH --time=3:00:00
#SBATCH --job-name=diet-cifar100

set -euo pipefail

cd /home/spweiss/stable-pretraining
source .venv/bin/activate

python - <<'PY'
import torch

if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
    raise SystemExit("No CUDA GPU is visible inside this Slurm allocation.")
print(f"CUDA available: {torch.cuda.get_device_name(0)}")
PY

MAX_EPOCHS="${MAX_EPOCHS:-50}" \
NUM_GPUS=1 \
GLOBAL_BATCH_SIZE=256 \
python benchmarks/cifar100/diet-resnet18.py
