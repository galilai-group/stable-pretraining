"""Tiny LeVLJEPA instance and batches for the method contract tests."""

from types import SimpleNamespace

import torch
import torch.nn as nn

from stable_pretraining.methods import LeVLJEPA

B = 4


class _Text(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(16, 5)

    def forward(self, input_ids, attention_mask):
        return SimpleNamespace(last_hidden_state=self.embedding(input_ids))


def build() -> LeVLJEPA:
    torch.manual_seed(0)
    return LeVLJEPA(
        vision_encoder=nn.Linear(4, 6),
        text_encoder=_Text(),
        vision_dim=6,
        text_dim=5,
        embedding_dim=8,
        pre_projection_dims=(),
        predictor_dims=(),
        num_projections=16,
    )


def _images(seed: int) -> torch.Tensor:
    return torch.randn(B, 4, generator=torch.Generator().manual_seed(seed))


def _text():
    input_ids = torch.tensor([[1, 2, 3, 0], [0, 1, 2, 3], [1, 0, 0, 0], [2, 3, 4, 5]])
    attention_mask = torch.tensor(
        [[1, 1, 1, 0], [0, 1, 1, 1], [1, 0, 0, 0], [1, 1, 1, 1]]
    )
    return input_ids, attention_mask


def make_batch(stage: str) -> dict:
    if stage == "fit":
        input_ids, attention_mask = _text()
        return {
            "image": _images(1),
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
    return {"image": _images(3), "label": torch.arange(B)}


def tensor_inputs():
    return (_images(1), *_text()), {}
