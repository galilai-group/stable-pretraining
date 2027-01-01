"""Tiny CAPI instance and batches for the method contract tests."""

import torch

from stable_pretraining.methods import CAPI

B = 2


def build() -> CAPI:
    torch.manual_seed(0)
    return CAPI(
        embed_dim=32,
        depth=1,
        num_heads=4,
        predictor_depth=1,
        patch_size=8,
        n_registers=4,
        num_clusters=8,
        drop_path_rate=0,
        total_steps=8,
        warmup_steps=1,
    )


def _images(seed: int) -> torch.Tensor:
    return torch.randn(B, 3, 32, 32, generator=torch.Generator().manual_seed(seed))


def make_batch(stage: str) -> dict:
    if stage == "fit":
        return {"image": _images(1)}
    return {"image": _images(3), "label": torch.arange(B)}


def tensor_inputs():
    return (_images(1),), {}
