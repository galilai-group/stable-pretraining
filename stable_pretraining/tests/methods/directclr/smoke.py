"""Tiny DirectCLR instance and batches for the method contract tests."""

import torch
import torch.nn as nn

from stable_pretraining.methods import DirectCLR

B = 4


def _backbone() -> nn.Module:
    return nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1),
        nn.BatchNorm2d(8),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
    )


def build() -> DirectCLR:
    torch.manual_seed(0)
    return DirectCLR(encoder_name=_backbone(), subspace_dim=4, low_resolution=True)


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
