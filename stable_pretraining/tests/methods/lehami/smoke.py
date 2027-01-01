"""Tiny LeHami instance and batches for the method contract tests."""

import torch
import torch.nn as nn

from stable_pretraining.methods import LeHami

B = 4


def _backbone() -> nn.Module:
    return nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1),
        nn.BatchNorm2d(8),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
    )


def _randn(seed: int, *shape) -> torch.Tensor:
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed))


def build() -> LeHami:
    torch.manual_seed(0)
    return LeHami(
        _backbone(),
        projector_dims=(16, 4),
        action_dim=1,
        flow_hidden_dim=8,
        n_slices=16,
    )


def make_batch(stage: str) -> dict:
    if stage == "fit":
        return {"video": _randn(1, B, 7, 3, 16, 16), "action": _randn(2, B, 6, 1)}
    return {"video": _randn(3, B, 3, 16, 16), "label": torch.arange(B)}


def tensor_inputs():
    return (_randn(1, B, 7, 3, 16, 16), _randn(2, B, 6, 1)), {}
