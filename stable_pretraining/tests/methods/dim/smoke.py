"""Tiny LocalDIM instance and batches for the method contract tests."""

from collections import OrderedDict

import torch
import torch.nn as nn

from stable_pretraining.methods import LocalDIM

B = 4


def _encoder() -> nn.Module:
    return nn.Sequential(
        OrderedDict(
            layer1=nn.Sequential(nn.Conv2d(3, 6, 3, padding=1), nn.ReLU()),
            layer2=nn.Sequential(
                nn.Conv2d(6, 8, 3, stride=2, padding=1),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
            ),
        )
    )


def build() -> LocalDIM:
    torch.manual_seed(0)
    return LocalDIM(
        encoder_name=_encoder(),
        local_layer="layer1",
        critic_dim=8,
        prior_weight=0.1,
        prior_hidden_dims=(8,),
        local_channels=6,
        global_dim=8,
    )


def _images(seed: int) -> torch.Tensor:
    return torch.randn(B, 3, 8, 8, generator=torch.Generator().manual_seed(seed))


def make_batch(stage: str) -> dict:
    return {"image": _images(1 if stage == "fit" else 2), "label": torch.arange(B)}


def tensor_inputs():
    return (_images(1),), {}
