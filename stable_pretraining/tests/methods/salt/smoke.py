"""Tiny SALT instance and batches for the method contract tests."""

import torch

from stable_pretraining.methods import SALT

B = 2  # SALT takes timm names only: vit_tiny_patch16_224 needs 224x224 inputs


def _randn(seed: int, *shape) -> torch.Tensor:
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed))


def build() -> SALT:
    torch.manual_seed(0)
    return SALT(
        "vit_tiny_patch16_224",
        predictor_embed_dim=32,
        predictor_depth=1,
        predictor_num_heads=2,
    )


def make_batch(stage: str) -> dict:
    label = torch.arange(B)
    return {"image": _randn(1 if stage == "fit" else 3, B, 3, 224, 224), "label": label}


def tensor_inputs():
    return (_randn(1, B, 3, 224, 224),), {}
