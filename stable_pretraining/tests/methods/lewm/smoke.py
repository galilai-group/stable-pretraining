"""Tiny LeWM instance and batches for the method contract tests."""

import torch
import torch.nn as nn

from stable_pretraining.methods import LeWM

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


def build() -> LeWM:
    torch.manual_seed(0)
    return LeWM(
        _backbone(),
        action_dim=2,
        projector_dims=(16, 8),
        predictor_depth=1,
        predictor_heads=2,
        predictor_dim_head=4,
        predictor_mlp_dim=16,
        sigreg_num_proj=16,
    )


def make_batch(stage: str) -> dict:
    # Clips of history_size + num_preds = 4 frames; validation also scores clips.
    seed = 1 if stage == "fit" else 3
    return {
        "pixels": _randn(seed, B, 4, 3, 16, 16),
        "action": _randn(seed + 1, B, 4, 2),
    }


def tensor_inputs():
    return (_randn(1, B, 4, 3, 16, 16), _randn(2, B, 4, 2)), {}
