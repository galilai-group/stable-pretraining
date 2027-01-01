"""Tiny EquiMod instance and batches for the method contract tests."""

import torch
import torch.nn as nn

from stable_pretraining.methods import EquiMod

B = 4


def _backbone() -> nn.Module:
    return nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1),
        nn.BatchNorm2d(8),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
    )


def build() -> EquiMod:
    torch.manual_seed(0)
    return EquiMod(
        encoder_name=_backbone(),
        projector_dims=(16, 8),
        equi_projector_dims=(16, 8),
        param_projector_dims=(4,),
    )


def _generator(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _images(seed: int) -> torch.Tensor:
    return torch.randn(B, 3, 16, 16, generator=_generator(seed))


def _records(seed: int) -> dict:
    """Parameter records as the library's transforms write them into a view."""
    g = _generator(seed)
    jitter = torch.cat(
        [
            torch.rand(B, 4, generator=g),
            torch.stack([torch.randperm(4, generator=g) for _ in range(B)]).float(),
        ],
        dim=1,
    )
    jitter[0] = 0  # one skipped colour jitter
    return {
        "RandomResizedCrop": torch.randint(0, 16, (B, 4), generator=g),
        "RandomHorizontalFlip": torch.randint(0, 2, (B,), generator=g),
        "ColorJitter": jitter,
        "RandomGrayscale": torch.randint(0, 2, (B,), generator=g),
    }


def make_batch(stage: str) -> dict:
    label = torch.arange(B)
    if stage == "fit":
        return {
            "views": [
                {"image": _images(1), "label": label},
                {"image": _images(2), "label": label, **_records(4)},
                {"image": _images(3), "label": label, **_records(5)},
            ]
        }
    return {"image": _images(6), "label": label}


def tensor_inputs():
    original, view1, view2 = _images(1), _images(2), _images(3)
    params1 = torch.randn(B, 15, generator=_generator(4))
    params2 = torch.randn(B, 15, generator=_generator(5))
    return (view1, view2), {
        "original": original,
        "params1": params1,
        "params2": params2,
    }
