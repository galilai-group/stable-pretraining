"""Tiny RotNet instance and batches for the method contract tests."""

import torch
import torch.nn as nn

from stable_pretraining.methods import RotNet

B = 4


def build() -> RotNet:
    torch.manual_seed(0)
    encoder = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.BatchNorm2d(8), nn.ReLU())
    return RotNet(encoder_name=encoder)


def _images(seed: int) -> torch.Tensor:
    return torch.randn(B, 3, 16, 16, generator=torch.Generator().manual_seed(seed))


def make_batch(stage: str) -> dict:
    if stage == "fit":
        return {"image": _images(1), "label": torch.arange(B)}
    return {"image": _images(3), "label": torch.arange(B)}


def tensor_inputs():
    return (_images(1),), {}
