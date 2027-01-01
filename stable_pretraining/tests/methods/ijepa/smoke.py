"""Tiny I-JEPA instance and batches for the method contract tests."""

import timm
import torch
import torch.nn as nn

from stable_pretraining.methods import IJEPA

B = 4


def _vit() -> nn.Module:
    return timm.create_model(
        "vit_tiny_patch16_224", img_size=32, patch_size=8, depth=1, num_classes=0
    )


def _randn(seed: int, *shape) -> torch.Tensor:
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed))


def build() -> IJEPA:
    torch.manual_seed(0)
    return IJEPA(_vit(), predictor_embed_dim=32, predictor_depth=1, num_targets=2)


def make_batch(stage: str) -> dict:
    label = torch.arange(B)
    return {"image": _randn(1 if stage == "fit" else 3, B, 3, 32, 32), "label": label}


def tensor_inputs():
    return (_randn(1, B, 3, 32, 32),), {}
