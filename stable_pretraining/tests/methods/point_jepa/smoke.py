"""Tiny Point-JEPA instance and batches for the method contract tests."""

import torch

from stable_pretraining.methods import PointJEPA

B = 2


def build() -> PointJEPA:
    torch.manual_seed(0)
    return PointJEPA(
        num_groups=8,
        group_size=8,
        embed_dim=48,
        encoder_depth=1,
        encoder_heads=3,
        predictor_dim=24,
        predictor_depth=1,
        predictor_heads=3,
    )


def _points(seed: int) -> torch.Tensor:
    return torch.randn(B, 64, 3, generator=torch.Generator().manual_seed(seed))


def make_batch(stage: str) -> dict:
    if stage == "fit":
        return {"points": _points(1), "label": torch.arange(B)}
    return {"points": _points(3), "label": torch.arange(B)}


def tensor_inputs():
    return (_points(1),), {}
