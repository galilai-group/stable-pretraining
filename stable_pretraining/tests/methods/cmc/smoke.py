"""Tiny CMC instance and batches for the method contract tests."""

import torch
import torch.nn as nn

from stable_pretraining.methods import CMC

B = 4


def _encoder(in_chans: int) -> nn.Module:
    return nn.Sequential(
        nn.Conv2d(in_chans, 8, 3, padding=1),
        nn.BatchNorm2d(8),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
    )


def build() -> CMC:
    torch.manual_seed(0)
    return CMC(
        encoder_name=(_encoder(1), _encoder(2)), projector_dims=(8,), queue_length=8
    )


def _views(seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    lab = torch.randn(B, 3, 16, 16, generator=torch.Generator().manual_seed(seed))
    return lab[:, :1], lab[:, 1:]


def make_batch(stage: str) -> dict:
    # CMC always takes the two Lab views (RGBToLabViews), also for evaluation.
    label = torch.arange(B)
    l_view, ab_view = _views(1 if stage == "fit" else 3)
    return {
        "views": [
            {"image": l_view, "label": label},
            {"image": ab_view, "label": label},
        ]
    }


def tensor_inputs():
    return _views(1), {}


def single_tensor_input():
    # ``model(lab)`` splits one Lab image into the two views and only embeds.
    lab = torch.randn(B, 3, 16, 16, generator=torch.Generator().manual_seed(2))
    return (lab,), {}
