"""Tiny SwAV instance and batches for the method contract tests."""

import torch
import torch.nn as nn

from stable_pretraining.methods import SwAV

B = 4


def _backbone() -> nn.Module:
    return nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1),
        nn.BatchNorm2d(8),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
    )


def build() -> SwAV:
    torch.manual_seed(0)
    return SwAV(encoder_name=_backbone(), projector_dims=(16, 8), n_prototypes=8)


def _images(seed: int, size: int = 16) -> torch.Tensor:
    return torch.randn(B, 3, size, size, generator=torch.Generator().manual_seed(seed))


def make_batch(stage: str) -> dict:
    label = torch.arange(B)
    if stage == "fit":
        return {
            "views": {
                "global_0": {"image": _images(1), "label": label},
                "global_1": {"image": _images(2), "label": label},
                "local_0": {"image": _images(3, 8), "label": label},
                "local_1": {"image": _images(4, 8), "label": label},
            }
        }
    return {"image": _images(5), "label": label}


def tensor_inputs():
    return (), {
        "global_views": [_images(1), _images(2)],
        "local_views": [_images(3, 8), _images(4, 8)],
    }
