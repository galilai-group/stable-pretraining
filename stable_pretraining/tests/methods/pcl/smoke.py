"""Tiny PCL instance and batches for the method contract tests."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from stable_pretraining.methods import PCL

B = 4
N = 8  # dataset size seen by the clustering


def _backbone() -> nn.Module:
    return nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1),
        nn.BatchNorm2d(8),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
    )


def build() -> PCL:
    torch.manual_seed(0)
    model = PCL(encoder_name=_backbone(), projector_dims=(16, 8), queue_length=16)
    # Exercise both terms: a non-empty key queue (instance InfoNCE) and a
    # clustering of the N dataset indices (ProtoNCE).
    model.queue.append(F.normalize(torch.randn(8, 8), dim=-1))
    model.set_clustering(
        torch.arange(N),
        F.normalize(torch.randn(N, 8), dim=-1),
        torch.rand(N) + 0.1,
    )
    return model


def _images(seed: int) -> torch.Tensor:
    return torch.randn(B, 3, 16, 16, generator=torch.Generator().manual_seed(seed))


def make_batch(stage: str) -> dict:
    if stage == "fit":
        return {"view1": _images(1), "view2": _images(2), "indices": torch.arange(B)}
    return {"image": _images(3), "label": torch.arange(B)}


def tensor_inputs():
    return (_images(1), _images(2)), {"indices": torch.arange(B)}
