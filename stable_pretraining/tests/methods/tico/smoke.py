"""Tiny TiCO instance and batches for the method contract tests."""

import torch
import torch.nn as nn

from stable_pretraining.methods import TiCO

B = 4


def _backbone() -> nn.Module:
    return nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1),
        nn.BatchNorm2d(8),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
    )


def build() -> TiCO:
    torch.manual_seed(0)
    model = TiCO(encoder_name=_backbone(), projector_dims=(16, 8))
    # A non-zero running covariance, so the covariance term is exercised.
    model.C.copy_(torch.eye(8) * 0.1)
    return model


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
