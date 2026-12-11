import torch
import torch.nn as nn
import torchmetrics
import lightning.pytorch as pl
import stable_pretraining as spt
import torch.nn.functional as F

from pathlib import Path
from typing import Optional

from torch.utils.data import DataLoader
from torchvision import datasets
from stable_pretraining.data import transforms as T
from stable_pretraining.methods.densecl import DenseCL
from stable_pretraining.manager import Manager
from lightning.pytorch.loggers import CSVLogger

SMOKE_TEST = False  # True = one tiny CPU pass to check wiring. Will set to False when running true training.
FEATURE_DIM = 512  # ResNet-18 output channels (2048 for ResNet-50)


class SplitBatchNorm2d(nn.BatchNorm2d):
    def __init__(self, num_features, num_splits=8, **kwargs):
        super().__init__(num_features, **kwargs)
        self.num_splits = num_splits

    def forward(self, x):
        if not self.training or not self.track_running_stats:
            return super().forward(x)

        N, C, H, W = x.shape

        if N % self.num_splits != 0:
            raise ValueError(
                f"Batch size {N} must be divisible by num_splits={self.num_splits}"
            )

        x = x.reshape(-1, self.num_splits, C, H, W)
        x = x.transpose(0, 1).reshape(-1, C, H, W)

        if self.affine:
            weight = self.weight.repeat(self.num_splits)
            bias = self.bias.repeat(self.num_splits)
        else:
            weight = None
            bias = None

        running_mean = self.running_mean.repeat(self.num_splits)
        running_var = self.running_var.repeat(self.num_splits)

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

        self.running_mean.copy_(running_mean.reshape(self.num_splits, C).mean(dim=0))
        self.running_var.copy_(running_var.reshape(self.num_splits, C).mean(dim=0))

        x = x.reshape(self.num_splits, -1, C, H, W)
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


def make_densecl_cifar10(
    root: str = "./data",
    batch_size: int = 128,
    num_workers: int = 0,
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
        num_workers=num_workers,
        drop_last=True,
        pin_memory=pin_memory,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    return train_loader, val_loader


train_dataloader, val_dataloader = make_densecl_cifar10()

datamodule = spt.data.DataModule(train=train_dataloader, val=val_dataloader)

resnet = spt.backbone.from_torchvision("resnet18", low_resolution=True)
backbone = convert_split_batchnorm(
    nn.Sequential(*list(resnet.children())[:-2]), num_splits=8
)

backbone.eval()

with torch.no_grad():
    dummy = backbone(torch.zeros(8, 3, 32, 32))
assert dummy.ndim == 4 and dummy.shape[1] == FEATURE_DIM, (
    dummy.shape
)  # expect (2, 512, 4, 4)
backbone.train()

module = DenseCL(
    backbone=backbone,
    feature_dim=FEATURE_DIM,
    projection_dim=128,
    temperature=0.2,
    dense_loss_weight=0.5,
    learning_rate=1e-3,
    momentum=0.999,
    weight_decay=1e-4,
    queue_size=4096,
)

linear_probe = spt.callbacks.OnlineProbe(
    module,
    name="linear_probe",
    input="embedding",
    target="label",
    probe=nn.Linear(FEATURE_DIM, 10),
    loss=torch.nn.CrossEntropyLoss(),
    metrics={
        "top1": torchmetrics.classification.MulticlassAccuracy(10),
    },
)

knn_probe = spt.callbacks.OnlineKNN(
    name="knn_probe",
    input="embedding",
    target="label",
    queue_length=20000,
    input_dim=FEATURE_DIM,  # 512 for ResNet-18
    num_classes=10,
    k=10,
    metrics={
        "top1": torchmetrics.classification.MulticlassAccuracy(10),
    },
)

logger = CSVLogger(
    save_dir="logs",
    name="densecl_cifar10",
)

trainer = pl.Trainer(
    max_epochs=100,
    accelerator="gpu",
    devices=1,
    callbacks=[linear_probe, knn_probe],
    fast_dev_run=False,
    precision="bf16-mixed",
    logger=logger,
)

ckpt_path = None

manager = Manager(
    trainer=trainer,
    module=module,
    data=datamodule,
    ckpt_path=ckpt_path,
    weights_only=False,
)

print("Manager object:", type(manager))
print("Is manager object callable:", callable(manager))

print("SMOKE_TEST:", SMOKE_TEST)
print("trainer.fast_dev_run:", trainer.fast_dev_run)
print("trainer.max_steps:", trainer.max_steps)
print("trainer.max_epochs:", trainer.max_epochs)
print("trainer.limit_train_batches:", trainer.limit_train_batches)

manager()

# manager()
