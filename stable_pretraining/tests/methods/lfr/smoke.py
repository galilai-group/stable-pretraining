"""Tiny LFR instance and batches for the method contract tests."""

import torch
import torch.nn as nn

from stable_pretraining.methods import LFR

B = 4


def _encoder() -> nn.Module:
    return nn.Sequential(
        nn.Conv2d(3, 4, 3, stride=2, padding=1),
        nn.BatchNorm2d(4),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(4, 8),
    )


def build() -> LFR:
    torch.manual_seed(0)
    return LFR(
        encoder_name=_encoder(),
        num_projectors=2,
        target_dim=6,
        predictor_hidden_dim=8,
        predictor_epochs=1,
        low_resolution=True,
    )


def _images(seed: int) -> torch.Tensor:
    return torch.randn(B, 3, 32, 32, generator=torch.Generator().manual_seed(seed))


def make_batch(stage: str) -> dict:
    if stage == "fit":
        return {"image": _images(1), "label": torch.arange(B)}
    return {"image": _images(3), "label": torch.arange(B)}


def tensor_inputs():
    return (_images(1),), {}
