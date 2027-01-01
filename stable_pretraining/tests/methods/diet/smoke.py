"""Tiny DIET instance and batches for the method contract tests."""

import torch
import torch.nn as nn

from stable_pretraining.methods import DIET

B = 4


def build() -> DIET:
    torch.manual_seed(0)
    encoder = nn.Sequential(nn.Conv2d(3, 8, 3), nn.AdaptiveAvgPool2d(1), nn.Flatten())
    return DIET(encoder_name=encoder, num_samples=10)


def _images(seed: int) -> torch.Tensor:
    return torch.randn(B, 3, 16, 16, generator=torch.Generator().manual_seed(seed))


def make_batch(stage: str) -> dict:
    if stage == "fit":
        return {"image": _images(1), "sample_idx": torch.tensor([7, 0, 3, 9])}
    return {"image": _images(3), "label": torch.arange(B)}


def tensor_inputs():
    return (_images(1), torch.tensor([7, 0, 3, 9])), {}
