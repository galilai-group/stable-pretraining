"""Tiny IWM instance and batches for the method contract tests."""

import timm
import torch
import torch.nn as nn

from stable_pretraining.methods import IWM

B = 4


def _vit() -> nn.Module:
    return timm.create_model(
        "vit_tiny_patch16_224", img_size=32, patch_size=8, depth=1, num_classes=0
    )


def _randn(seed: int, *shape) -> torch.Tensor:
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed))


def build() -> IWM:
    torch.manual_seed(0)
    return IWM(_vit(), predictor_embed_dim=32, predictor_depth=1, num_targets=2)


def make_batch(stage: str) -> dict:
    label = torch.arange(B)
    if stage == "fit":
        return {
            "source": {"image": _randn(1, B, 3, 32, 32), "label": label},
            "target": {"image": _randn(2, B, 3, 32, 32), "label": label},
            "action": _randn(3, B, 7),
        }
    return {"image": _randn(4, B, 3, 32, 32), "label": label}


def tensor_inputs():
    return (_randn(1, B, 3, 32, 32), _randn(2, B, 3, 32, 32), _randn(3, B, 7)), {}
