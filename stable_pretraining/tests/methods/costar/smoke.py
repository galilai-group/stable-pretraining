"""Tiny COSTAR instance and batches for the method contract tests."""

import torch

from stable_pretraining.methods import COSTAR

B, T = 3, 4
X, A, Y, V = 2, 1, 1, 2


def build() -> COSTAR:
    torch.manual_seed(0)
    return COSTAR(
        covariate_dim=X,
        treatment_dim=A,
        outcome_dim=Y,
        static_dim=V,
        d_model=6,
        num_heads=2,
        predictor_hidden_dim=8,
    )


def _generator(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _batch(seed: int) -> dict:
    g = _generator(seed)
    lengths = torch.tensor([T, T - 1, 2])
    mask = torch.arange(T)[None, :] < lengths[:, None]
    history = torch.randn(B, T, X + A + Y, generator=g) * mask[..., None]
    return {
        "dynamic_history": history,
        "static_features": torch.randn(B, V, generator=g),
        "valid_mask": mask,
    }


def make_batch(stage: str) -> dict:
    return _batch(1 if stage == "fit" else 2)


def tensor_inputs():
    batch = _batch(1)
    g = _generator(3)
    mask = batch["valid_mask"][..., None]
    history = batch["dynamic_history"]
    view1 = (history + 0.1 * torch.randn(history.shape, generator=g)) * mask
    view2 = (history + 0.1 * torch.randn(history.shape, generator=g)) * mask
    return (view1, view2), {
        "static_features": batch["static_features"],
        "valid_mask": batch["valid_mask"],
    }
