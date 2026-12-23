"""Tiny DenseCL instance and batches for the method contract tests."""

import torch
import torch.nn as nn

from stable_pretraining.methods import DenseCL

B = 4


def _backbone() -> nn.Module:
    # DenseCL needs spatial feature maps [B, C, H, W].
    return nn.Sequential(
        nn.Conv2d(3, 8, 3, stride=2, padding=1),
        nn.BatchNorm2d(8),
        nn.ReLU(),
    )


def build() -> DenseCL:
    torch.manual_seed(0)
    return DenseCL(encoder_name=_backbone(), projector_dims=(16, 8), queue_length=16)


def _images(seed: int) -> torch.Tensor:
    return torch.randn(B, 3, 16, 16, generator=torch.Generator().manual_seed(seed))


def make_batch(stage: str) -> dict:
    label = torch.arange(B)
    if stage == "fit":
        return {
            "views": [
                {"image": _images(1), "label": label},
                {"image": _images(2), "label": label},
            ]
        }
    return {"image": _images(3), "label": label}


def tensor_inputs():
    return (_images(1), _images(2)), {}
