"""Tiny LeJEPA instance and batches for the method contract tests."""

import torch
import torch.nn as nn

from stable_pretraining.methods import LeJEPA

B = 4


def _randn(seed: int, *shape) -> torch.Tensor:
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed))


def build() -> LeJEPA:
    torch.manual_seed(0)
    return LeJEPA(
        "vit_tiny_patch16_224", projector=nn.Linear(192, 16), n_slices=16, n_points=5
    )


def make_batch(stage: str) -> dict:
    label = torch.arange(B)
    if stage == "fit":
        return {
            "views": {
                "global_0": {"image": _randn(1, B, 3, 32, 32), "label": label},
                "global_1": {"image": _randn(2, B, 3, 32, 32), "label": label},
                "local_0": {"image": _randn(3, B, 3, 16, 16), "label": label},
            }
        }
    return {"image": _randn(4, B, 3, 32, 32), "label": label}


def tensor_inputs():
    return (), {
        "global_views": [_randn(1, B, 3, 32, 32), _randn(2, B, 3, 32, 32)],
        "local_views": [_randn(3, B, 3, 16, 16)],
    }
