"""Tiny TS2Vec instance and batches for the method contract tests."""

import torch

from stable_pretraining.methods import TS2Vec

B = 4


def build() -> TS2Vec:
    torch.manual_seed(0)
    return TS2Vec(input_dims=2, output_dims=8, hidden_dims=4, depth=1)


def _series(seed: int, length: int = 24) -> torch.Tensor:
    return torch.randn(B, length, 2, generator=torch.Generator().manual_seed(seed))


def make_batch(stage: str) -> dict:
    if stage == "fit":
        return {"series": _series(1), "label": torch.arange(B)}
    return {"series": _series(3), "label": torch.arange(B)}


def single_tensor_input():
    return (_series(1),), {}


def tensor_inputs():
    series = _series(1)
    return (series[:, :16], series[:, 6:]), {"overlap": 10}
