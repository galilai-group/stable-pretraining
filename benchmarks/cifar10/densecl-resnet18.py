"""DenseCL on CIFAR-10 with online linear-probe and k-NN evaluation."""

import sys
from pathlib import Path

import lightning as pl
import torch
import torchmetrics
import torchvision

from lightning.pytorch.callbacks import LearningRateMonitor
from lightning.pytorch.loggers import WandbLogger
from torch import nn

import stable_pretraining as spt
from stable_pretraining.data import transforms
from stable_pretraining.methods.densecl import DenseCL


# Make the repository root importable.
sys.path.append(str(Path(__file__).resolve().parents[1]))
from utils import get_data_dir


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

SEED = 0

EPOCHS = 2
# BATCH_SIZE_PER_GPU = 256
BATCH_SIZE_PER_GPU = 32

NUM_WORKERS_TRAIN = 8
NUM_WORKERS_VAL = 10

FEATURE_DIM = 512
PROJECTION_DIM = 128

TEMPERATURE = 0.2
DENSE_LOSS_WEIGHT = 0.5
MOMENTUM = 0.999
# QUEUE_SIZE = 65536
QUEUE_SIZE = 4096

LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4

KNN_QUEUE_LENGTH = 20_000
KNN_K = 10

pl.seed_everything(SEED, workers=True)


# ---------------------------------------------------------------------------
# Data augmentation
# ---------------------------------------------------------------------------

densecl_transform = transforms.MultiViewTransform(
    [
        transforms.Compose(
            transforms.RGB(),
            transforms.RandomResizedCrop((32, 32)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(
                brightness=0.4,
                contrast=0.4,
                saturation=0.2,
                hue=0.1,
                p=0.8,
            ),
            transforms.RandomGrayscale(p=0.2),
            transforms.ToImage(**spt.data.static.CIFAR10),
        ),
        transforms.Compose(
            transforms.RGB(),
            transforms.RandomResizedCrop((32, 32)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(
                brightness=0.4,
                contrast=0.4,
                saturation=0.2,
                hue=0.1,
                p=0.8,
            ),
            transforms.RandomGrayscale(p=0.2),
            transforms.ToImage(**spt.data.static.CIFAR10),
        ),
    ]
)

val_transform = transforms.Compose(
    transforms.RGB(),
    transforms.Resize((32, 32)),
    transforms.ToImage(**spt.data.static.CIFAR10),
)


# ---------------------------------------------------------------------------
# CIFAR-10 datasets
# ---------------------------------------------------------------------------

data_dir = get_data_dir("cifar10")

cifar_train = torchvision.datasets.CIFAR10(
    root=str(data_dir),
    train=True,
    download=True,
)

cifar_val = torchvision.datasets.CIFAR10(
    root=str(data_dir),
    train=False,
    download=True,
)

train_dataset = spt.data.FromTorchDataset(
    cifar_train,
    names=["image", "label"],
    transform=densecl_transform,
)

val_dataset = spt.data.FromTorchDataset(
    cifar_val,
    names=["image", "label"],
    transform=val_transform,
)


# ---------------------------------------------------------------------------
# DataLoaders
# ---------------------------------------------------------------------------

train_dataloader = torch.utils.data.DataLoader(
    dataset=train_dataset,
    batch_size=BATCH_SIZE_PER_GPU,
    num_workers=NUM_WORKERS_TRAIN,
    drop_last=True,
    shuffle=True,
    pin_memory=True,
)

val_dataloader = torch.utils.data.DataLoader(
    dataset=val_dataset,
    batch_size=BATCH_SIZE_PER_GPU,
    num_workers=NUM_WORKERS_VAL,
    shuffle=False,
    pin_memory=True,
)

data = spt.data.DataModule(
    train=train_dataloader,
    val=val_dataloader,
)


# ---------------------------------------------------------------------------
# ResNet-18 backbone
#
# DenseCL needs spatial feature maps, not globally pooled features.
# For 32x32 CIFAR-10 inputs, this backbone produces [B, 512, 4, 4].
# ---------------------------------------------------------------------------

resnet = torchvision.models.resnet18(weights=None)

resnet.conv1 = nn.Conv2d(
    3,
    64,
    kernel_size=3,
    stride=1,
    padding=1,
    bias=False,
)

resnet.maxpool = nn.Identity()

backbone = nn.Sequential(
    resnet.conv1,
    resnet.bn1,
    resnet.relu,
    resnet.maxpool,
    resnet.layer1,
    resnet.layer2,
    resnet.layer3,
    resnet.layer4,
)


# ---------------------------------------------------------------------------
# DenseCL
#
# DenseCL is stateful, so use the method class rather than composing
# forward.densecl through spt.Module.
# ---------------------------------------------------------------------------

module = DenseCL(
    backbone=backbone,
    feature_dim=FEATURE_DIM,
    projection_dim=PROJECTION_DIM,
    temperature=TEMPERATURE,
    dense_loss_weight=DENSE_LOSS_WEIGHT,
    learning_rate=LEARNING_RATE,
    momentum=MOMENTUM,
    weight_decay=WEIGHT_DECAY,
    queue_size=QUEUE_SIZE,
)


# DenseCL currently needs the callback module registry used by the
# stable-pretraining online-evaluation callback integration.
# This initializes the registry before Trainer configures the callbacks.
# if not hasattr(module, "callbacks_modules"):
#     module.callbacks_modules = nn.ModuleDict()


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
        "top5": torchmetrics.classification.MulticlassAccuracy(
            10,
            top_k=5,
        ),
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
    metrics={
        "accuracy": torchmetrics.classification.MulticlassAccuracy(10),
    },
    input_dim=FEATURE_DIM,
    k=KNN_K,
)


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

wandb_logger = WandbLogger(
    entity="stable-ssl",
    project="cifar10-densecl",
    name="densecl-resnet18",
    log_model=False,
)

lr_monitor = LearningRateMonitor(
    logging_interval="step",
)


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

trainer = pl.Trainer(
    max_epochs=EPOCHS,
    fast_dev_run=3,
    num_sanity_val_steps=0,
    callbacks=[
        linear_probe,
        knn_probe,
        lr_monitor,
    ],
    precision="16-mixed",
    logger=wandb_logger,
    enable_checkpointing=False,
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

keys_per_step = 2 * global_batch_size
assert QUEUE_SIZE % keys_per_step == 0, (
    f"queue_size={QUEUE_SIZE} must be divisible by 2 * global batch size "
    f"({keys_per_step})"
)

print(
    "\nDenseCL CIFAR-10 benchmark\n"
    f"  Seed:                 {SEED}\n"
    f"  Epochs:               {EPOCHS}\n"
    f"  Per-GPU batch size:   {BATCH_SIZE_PER_GPU}\n"
    f"  Number of GPUs:       {trainer.num_nodes * trainer.num_devices}\n"
    f"  Gradient accumulation: {trainer.accumulate_grad_batches}\n"
    f"  Global batch size:    {global_batch_size}\n"
    f"  Feature dimension:    {FEATURE_DIM}\n"
    f"  Projection dimension: {PROJECTION_DIM}\n"
    f"  Temperature:          {TEMPERATURE}\n"
    f"  Dense loss weight:    {DENSE_LOSS_WEIGHT}\n"
    f"  Momentum:             {MOMENTUM}\n"
    f"  Learning rate:        {LEARNING_RATE}\n"
    f"  Weight decay:         {WEIGHT_DECAY}\n"
    f"  k-NN queue length:    {KNN_QUEUE_LENGTH}\n"
    f"  k-NN k:               {KNN_K}\n"
    f"  Queue size:           {QUEUE_SIZE}\n"
)

manager = spt.Manager(
    trainer=trainer,
    module=module,
    data=data,
)

manager()
