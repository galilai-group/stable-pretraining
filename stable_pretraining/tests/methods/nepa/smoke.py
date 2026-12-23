"""Tiny NEPA instance and batches for the method contract tests."""

import torch

from stable_pretraining.methods import NEPA

B = 2
IMAGE_SIZE = 32
PATCH_SIZE = 8


def build() -> NEPA:
    torch.manual_seed(0)
    return NEPA(
        img_size=IMAGE_SIZE,
        patch_size=PATCH_SIZE,
        embed_dim=32,
        depth=2,
        num_heads=2,
    )


def _images(seed: int) -> torch.Tensor:
    return torch.randn(
        B, 3, IMAGE_SIZE, IMAGE_SIZE, generator=torch.Generator().manual_seed(seed)
    )


def make_batch(stage: str) -> dict:
    label = torch.arange(B)
    if stage == "fit":
        return {"image": _images(1), "label": label}
    return {"image": _images(3), "label": label}


def tensor_inputs():
    return (_images(1),), {}
