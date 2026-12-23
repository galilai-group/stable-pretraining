"""Tiny Sub-JEPA instance and batches for the method contract tests."""

import torch
import torch.nn as nn

from stable_pretraining.methods import SubJEPA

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


def build() -> SubJEPA:
    torch.manual_seed(0)
    return SubJEPA(
        _backbone(),
        projector_dims=(16, 8),
        action_dim=2,
        num_subspaces=2,
        num_projections=8,
        predictor_depth=1,
        num_heads=2,
    )


def make_batch(stage: str) -> dict:
    if stage == "fit":
        return {"image": _randn(1, B, 3, 3, 16, 16), "action": _randn(2, B, 2, 2)}
    return {"image": _randn(3, B, 3, 16, 16), "label": torch.arange(B)}


def tensor_inputs():
    return (_randn(1, B, 3, 3, 16, 16), _randn(2, B, 2, 2)), {}
