"""DenseCL on CIFAR-10 with online linear-probe and k-NN evaluation."""

import sys
from pathlib import Path
from typing import Optional

import lightning.pytorch as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchmetrics

from torch.utils.data import DataLoader
from torchvision import datasets
from lightning.pytorch.loggers import CSVLogger

import stable_pretraining as spt
from stable_pretraining.data import transforms as T
from stable_pretraining.methods.densecl import DenseCL

sys.path.append(str(Path(__file__).parent.parent))
from utils import get_data_dir


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

EPOCHS = 100
BATCH_SIZE_PER_GPU = 128

NUM_WORKERS_TRAIN = 0
NUM_WORKERS_VAL = 0

FEATURE_DIM = 512
PROJECTION_DIM = 128

TEMPERATURE = 0.2
DENSE_LOSS_WEIGHT = 0.5
MOMENTUM = 0.999
QUEUE_SIZE = 4096

LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4

KNN_QUEUE_LENGTH = 20_000
KNN_K = 10

NUM_SPLITS = 8


# ---------------------------------------------------------------------------
# SplitBatchNorm
# ---------------------------------------------------------------------------


class SplitBatchNorm2d(nn.BatchNorm2d):
    """Batch normalization with separate statistics for multiple splits."""

    def __init__(self, num_features, num_splits=8, **kwargs):
        super().__init__(num_features, **kwargs)
        self.num_splits = num_splits

    def forward(self, x):
        if not self.training or not self.track_running_stats:
            return super().forward(x)

        N, C, H, W = x.shape
        S = self.num_splits

        if N % S != 0:
            raise ValueError(f"Batch size {N} must be divisible by num_splits={S}")

        # Reshape so each split gets its own set of C channels.
        x = x.reshape(N // S, S, C, H, W)
        x = x.transpose(0, 1).reshape(N // S, S * C, H, W)

        weight = self.weight.repeat(S) if self.affine else None
        bias = self.bias.repeat(S) if self.affine else None

        running_mean = self.running_mean.repeat(S)
        running_var = self.running_var.repeat(S)

        if self.num_batches_tracked is not None:
            self.num_batches_tracked.add_(1)

        x = F.batch_norm(
            x,
            running_mean,
            running_var,
            weight,
            bias,
            True,
            self.momentum,
            self.eps,
        )

        # Average the split-specific running statistics.
        self.running_mean.copy_(running_mean.reshape(S, C).mean(dim=0))
        self.running_var.copy_(running_var.reshape(S, C).mean(dim=0))

        # Restore the original N,C,H,W layout.
        x = x.reshape(S, N // S, C, H, W)
        x = x.transpose(0, 1).reshape(N, C, H, W)

        return x


def convert_split_batchnorm(module, num_splits=8):
    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm2d):
            split_bn = SplitBatchNorm2d(
                child.num_features,
                num_splits=num_splits,
                eps=child.eps,
                momentum=child.momentum,
                affine=child.affine,
                track_running_stats=child.track_running_stats,
            )

            split_bn.load_state_dict(child.state_dict())
            setattr(module, name, split_bn)
        else:
            convert_split_batchnorm(child, num_splits)

    return module


# ---------------------------------------------------------------------------
# CIFAR-10 data
# ---------------------------------------------------------------------------


def make_densecl_cifar10(
    root: str = str(get_data_dir("cifar10")),
    batch_size: int = BATCH_SIZE_PER_GPU,
    num_workers_train: int = NUM_WORKERS_TRAIN,
    num_workers_val: int = NUM_WORKERS_VAL,
    download: bool = True,
    pin_memory: Optional[bool] = None,
):
    """Create CIFAR-10 DataLoaders with two training views and one validation view."""
    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2470, 0.2435, 0.2616)

    augment1 = T.Compose(
        T.RGB(),
        T.RandomResizedCrop((32, 32), scale=(0.2, 1.0)),
        T.RandomHorizontalFlip(p=0.5),
        T.ColorJitter(
            brightness=0.4,
            contrast=0.4,
            saturation=0.4,
            hue=0.1,
            p=0.8,
        ),
        T.RandomGrayscale(p=0.2),
        T.ToImage(mean=mean, std=std),
    )

    augment2 = T.Compose(
        T.RGB(),
        T.RandomResizedCrop((32, 32), scale=(0.2, 1.0)),
        T.RandomHorizontalFlip(p=0.5),
        T.ColorJitter(
            brightness=0.4,
            contrast=0.4,
            saturation=0.4,
            hue=0.1,
            p=0.8,
        ),
        T.RandomGrayscale(p=0.2),
        T.ToImage(mean=mean, std=std),
    )

    train_transform = T.MultiViewTransform([augment1, augment2])

    train_torch_dataset = datasets.CIFAR10(
        root=str(Path(root).expanduser()),
        train=True,
        download=download,
    )

    val_torch_dataset = datasets.CIFAR10(
        root=str(Path(root).expanduser()),
        train=False,
        download=download,
    )

    train_dataset = spt.data.FromTorchDataset(
        train_torch_dataset,
        names=["image", "label"],
        transform=train_transform,
    )

    val_dataset = spt.data.FromTorchDataset(
        val_torch_dataset,
        names=["image", "label"],
        transform=T.Compose(
            T.RGB(),
            T.ToImage(mean=mean, std=std),
        ),
    )

    if pin_memory is None:
        pin_memory = torch.cuda.is_available()

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers_train,
        drop_last=True,
        pin_memory=pin_memory,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers_val,
        pin_memory=pin_memory,
    )

    return train_loader, val_loader


train_dataloader, val_dataloader = make_densecl_cifar10()

data = spt.data.DataModule(
    train=train_dataloader,
    val=val_dataloader,
)


# ---------------------------------------------------------------------------
# ResNet-18 backbone with SplitBatchNorm
# ---------------------------------------------------------------------------

resnet = spt.backbone.from_torchvision(
    "resnet18",
    low_resolution=True,
)

backbone = convert_split_batchnorm(
    nn.Sequential(*list(resnet.children())[:-2]),
    num_splits=NUM_SPLITS,
)

# Verify the spatial feature map shape.
backbone.eval()

with torch.no_grad():
    dummy = backbone(torch.zeros(8, 3, 32, 32))

assert dummy.ndim == 4 and dummy.shape[1] == FEATURE_DIM, dummy.shape

backbone.train()


# ---------------------------------------------------------------------------
# DenseCL
# ---------------------------------------------------------------------------

module = DenseCL(
    encoder_name=backbone,
    projector_dims=(FEATURE_DIM, PROJECTION_DIM),
    temperature=TEMPERATURE,
    dense_loss_weight=DENSE_LOSS_WEIGHT,
    momentum=MOMENTUM,
    queue_length=QUEUE_SIZE,
)
# No scheduler given: spt.Module uses cosine annealing over the run.
module.optim = {
    "optimizer": {"type": "AdamW", "lr": LEARNING_RATE, "weight_decay": WEIGHT_DECAY}
}


# ---------------------------------------------------------------------------
# Online linear probe
# ---------------------------------------------------------------------------

linear_probe = spt.callbacks.OnlineProbe(
    module,
    name="linear_probe",
    input="embedding",
    target="label",
    probe=nn.Linear(FEATURE_DIM, 10),
    loss=nn.CrossEntropyLoss(),
    metrics={
        "top1": torchmetrics.classification.MulticlassAccuracy(10),
    },
)


# ---------------------------------------------------------------------------
# Online k-NN
# ---------------------------------------------------------------------------

knn_probe = spt.callbacks.OnlineKNN(
    name="knn_probe",
    input="embedding",
    target="label",
    queue_length=KNN_QUEUE_LENGTH,
    input_dim=FEATURE_DIM,
    num_classes=10,
    k=KNN_K,
    metrics={
        "top1": torchmetrics.classification.MulticlassAccuracy(10),
    },
)


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logger = CSVLogger(
    save_dir="logs",
    name="densecl_cifar10",
)


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

trainer = pl.Trainer(
    max_epochs=EPOCHS,
    accelerator="gpu",
    devices=1,
    callbacks=[
        linear_probe,
        knn_probe,
    ],
    fast_dev_run=False,
    precision="bf16-mixed",
    logger=logger,
)


# ---------------------------------------------------------------------------
# Benchmark configuration summary
# ---------------------------------------------------------------------------

global_batch_size = (
    BATCH_SIZE_PER_GPU
    * trainer.num_nodes
    * trainer.num_devices
    * trainer.accumulate_grad_batches
)

steps_per_epoch = len(train_dataloader)
total_training_steps = steps_per_epoch * EPOCHS

print(
    "\nDenseCL CIFAR-10 benchmark\n"
    f"  Epochs:                {EPOCHS}\n"
    f"  Steps per epoch:       {steps_per_epoch}\n"
    f"  Total training steps:  {total_training_steps}\n"
    f"  Per-GPU batch size:    {BATCH_SIZE_PER_GPU}\n"
    f"  Number of GPUs:        {trainer.num_nodes * trainer.num_devices}\n"
    f"  Gradient accumulation: {trainer.accumulate_grad_batches}\n"
    f"  Global batch size:     {global_batch_size}\n"
    f"  BatchNorm splits:      {NUM_SPLITS}\n"
    f"  Feature dimension:     {FEATURE_DIM}\n"
    f"  Projection dimension:  {PROJECTION_DIM}\n"
    f"  Temperature:           {TEMPERATURE}\n"
    f"  Dense loss weight:     {DENSE_LOSS_WEIGHT}\n"
    f"  Momentum:              {MOMENTUM}\n"
    f"  Learning rate:         {LEARNING_RATE}\n"
    f"  Weight decay:          {WEIGHT_DECAY}\n"
    f"  k-NN queue length:     {KNN_QUEUE_LENGTH}\n"
    f"  k-NN k:                {KNN_K}\n"
    f"  Queue size:            {QUEUE_SIZE}\n"
    f"  Precision:             bf16-mixed\n"
)

assert global_batch_size == 128
assert total_training_steps == 39_000


# ---------------------------------------------------------------------------
# Run benchmark
# ---------------------------------------------------------------------------

manager = spt.Manager(
    trainer=trainer,
    module=module,
    data=data,
    ckpt_path=None,
    weights_only=False,
)

manager()
