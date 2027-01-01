"""Tiny RC-aux instance and batches for the method contract tests."""

import torch
import torch.nn as nn

from stable_pretraining.methods import RCaux

B = 4


def _randn(seed: int, *shape) -> torch.Tensor:
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed))


class _TinyWorldModel(nn.Module):
    """Linear encoder + action-conditioned residual rollout."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Linear(4, 8)
        self.dynamics = nn.Linear(8 + 2, 8)

    def forward(self, batch: dict) -> dict:
        z = self.encoder(batch["observation"])
        out = {"embedding": z}
        if self.training:
            state, preds = z[:, 0], []
            for t in range(batch["action"].shape[1]):
                state = state + self.dynamics(
                    torch.cat((state, batch["action"][:, t]), -1)
                )
                preds.append(state)
            out["prediction"] = torch.stack(preds, dim=1)
        return out


def build() -> RCaux:
    torch.manual_seed(0)
    return RCaux(
        _TinyWorldModel(), embedding_dim=8, max_horizon=3, hidden_dim=16, horizon_dim=4
    )


def make_batch(stage: str) -> dict:
    seed = 1 if stage == "fit" else 3
    return {
        "observation": _randn(seed, B, 4, 4),
        "action": _randn(seed + 1, B, 3, 2),
        "label": torch.arange(B),
    }
