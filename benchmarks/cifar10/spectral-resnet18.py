"""Spectral contrastive learning on CIFAR-10, with a SimCLR control.

Follows the CIFAR-10 recipe of the authors' code for HaoChen et al., "Provable
Guarantees for Self-Supervised Deep Learning with Spectral Contrastive Loss"
(NeurIPS 2021): CIFAR-style ResNet-18, a BatchNorm MLP projector
(512 -> 2048 -> 1000), SGD with momentum 0.9 and weight decay 5e-4, batch size
512, a learning rate of ``0.03 * 512 / 256`` with 10 warmup epochs and a cosine
decay to zero, and the SimSiam augmentations. The paper trains for 800 epochs.

Settings are read from environment variables: ``MAX_EPOCHS`` (default 200),
``MU`` (spectral loss radius squared, default 1), ``SEED`` (default 0) and
``LOSS`` (``spectral`` or ``simclr``). ``LOSS=simclr`` uses the SimCLR NT-Xent
loss at temperature 0.5 with the same backbone and projector, including the
trainable bias of the final BatchNorm. Both objectives use the same seed
before initializing the model and online probe. This is a matched-architecture
loss comparison, not a reproduction of the standard SimCLR projector.

``SpectralCL`` is passed to ``spt.Manager`` as the training module itself: it
consumes the ``MultiViewTransform`` batch dicts through its own forward.
"""

import os
import sys
from pathlib import Path
from typing import Optional

import lightning as pl
import torch
import torch.nn as nn
import torchmetrics
import torchvision

import stable_pretraining as spt
from stable_pretraining.data import transforms


def build_model(
    loss_name: str, mu: float = 1.0, optim: Optional[dict] = None
) -> spt.SpectralCL:
    """Build the same architecture for the spectral and NT-Xent objectives.

    Args:
        loss_name: ``"spectral"`` or ``"simclr"``.
        mu: Spectral loss radius squared; unused by the NT-Xent objective.
        optim: Optimizer configuration in the format of
            :class:`~stable_pretraining.Module`, set as ``model.optim``.

    Returns:
        The CIFAR-style ResNet-18 and shared BatchNorm projector, with the
        selected loss. Call ``pl.seed_everything`` before construction to
        reproduce initialization.

    Raises:
        ValueError: If ``loss_name`` is not a supported objective.
    """
    if loss_name not in {"spectral", "simclr"}:
        raise ValueError(f"LOSS must be 'spectral' or 'simclr', got {loss_name!r}")

    backbone = spt.backbone.from_torchvision("resnet18", low_resolution=True)
    backbone.fc = nn.Identity()
    model = spt.SpectralCL(encoder_name=backbone, projector_dims=(2048, 1000), mu=mu)
    if optim is not None:
        model.optim = optim
    if loss_name == "simclr":
        # Replacing only the criterion keeps final-BN bias trainable in both runs.
        model.spectral_loss = spt.losses.NTXEntLoss(temperature=0.5)
    return model


def _view_transform():
    return transforms.Compose(
        transforms.RGB(),
        transforms.RandomResizedCrop((32, 32), scale=(0.2, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(
            brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1, p=0.8
        ),
        transforms.RandomGrayscale(p=0.2),
        transforms.ToImage(**spt.data.static.CIFAR10),
    )


def main() -> None:
    seed = int(os.environ.get("SEED", 0))
    pl.seed_everything(seed, workers=True)

    sys.path.append(str(Path(__file__).parent.parent))
    from utils import get_data_dir

    # No per-epoch requeue checkpoint: this benchmark saves no checkpoints.
    spt.set(requeue_checkpoint=False)

    batch_size = 512
    num_workers = int(os.environ.get("NUM_WORKERS", 8))
    max_epochs = int(os.environ.get("MAX_EPOCHS", 200))
    warmup_epochs = 10
    mu = float(os.environ.get("MU", 1.0))
    loss_name = os.environ.get("LOSS", "spectral")
    base_lr = 0.03

    train_transform = transforms.MultiViewTransform(
        {"view_0": _view_transform(), "view_1": _view_transform()}
    )
    val_transform = transforms.Compose(
        transforms.RGB(),
        transforms.Resize((32, 32)),
        transforms.ToImage(**spt.data.static.CIFAR10),
    )

    data_dir = get_data_dir("cifar10")
    cifar_train = torchvision.datasets.CIFAR10(
        root=str(data_dir), train=True, download=True
    )
    cifar_val = torchvision.datasets.CIFAR10(
        root=str(data_dir), train=False, download=True
    )

    data = spt.data.DataModule(
        train=torch.utils.data.DataLoader(
            dataset=spt.data.FromTorchDataset(
                cifar_train, names=["image", "label"], transform=train_transform
            ),
            batch_size=batch_size,
            num_workers=num_workers,
            drop_last=True,
            persistent_workers=num_workers > 0,
            shuffle=True,
        ),
        val=torch.utils.data.DataLoader(
            dataset=spt.data.FromTorchDataset(
                cifar_val, names=["image", "label"], transform=val_transform
            ),
            batch_size=256,
            num_workers=num_workers,
        ),
    )

    model = build_model(
        loss_name,
        mu,
        optim={
            "optimizer": {
                "type": "SGD",
                "lr": base_lr * batch_size / 256,
                "momentum": 0.9,
                "weight_decay": 5e-4,
            },
            "scheduler": {
                "type": "LinearWarmupCosineAnnealing",
                "peak_step": warmup_epochs / max_epochs,
                "start_factor": 0.01,
                "end_lr": 0.0,
                "total_steps": len(data.train) * max_epochs,
            },
            "interval": "step",
        },
    )

    trainer = pl.Trainer(
        max_epochs=max_epochs,
        num_sanity_val_steps=0,
        callbacks=[
            spt.callbacks.OnlineProbe(
                model,
                name="linear_probe",
                input="embedding",
                target="label",
                probe=nn.Linear(model.embed_dim, 10),
                loss=nn.CrossEntropyLoss(),
                metrics={
                    "top1": torchmetrics.classification.MulticlassAccuracy(10),
                    "top5": torchmetrics.classification.MulticlassAccuracy(10, top_k=5),
                },
            ),
            spt.callbacks.OnlineKNN(
                name="knn_probe",
                input="embedding",
                target="label",
                queue_length=20000,
                metrics={
                    "accuracy": torchmetrics.classification.MulticlassAccuracy(10)
                },
                input_dim=model.embed_dim,
                k=10,
            ),
            pl.pytorch.callbacks.LearningRateMonitor(logging_interval="step"),
        ],
        logger=False,
        precision="16-mixed",
        enable_checkpointing=False,
    )

    manager = spt.Manager(trainer=trainer, module=model, data=data, seed=seed)
    manager()


if __name__ == "__main__":
    main()
