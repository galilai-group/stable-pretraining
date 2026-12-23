"""Tiny PIRL instance and batches for the method contract tests."""

import torch
import torch.nn as nn

from stable_pretraining.methods import PIRL

B = 4


def _backbone() -> nn.Module:
    return nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1),
        nn.BatchNorm2d(8),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
    )


def build() -> PIRL:
    torch.manual_seed(0)
    return PIRL(
        encoder_name=_backbone(), projector_dim=8, queue_length=8, jigsaw_grid=2
    )


def _images(seed: int) -> torch.Tensor:
    return torch.randn(B, 3, 16, 16, generator=torch.Generator().manual_seed(seed))


def make_batch(stage: str) -> dict:
    return {"image": _images(1 if stage == "fit" else 2), "label": torch.arange(B)}


def tensor_inputs():
    # ``model(v1, v2)`` trains (the jigsaw is built from v1); ``model(x)`` embeds.
    return (_images(1), _images(2)), {}
