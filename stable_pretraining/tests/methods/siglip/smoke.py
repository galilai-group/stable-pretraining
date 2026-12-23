"""Tiny SigLIP instance and batches for the method contract tests."""

import torch
import torch.nn as nn

from stable_pretraining.methods import SigLIP

B, VOCAB, SEQ, IMG = 4, 50, 8, 16


class _Text(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.EmbeddingBag(VOCAB, 16)

    def forward(self, input_ids, attention_mask=None):
        return self.emb(input_ids)


def build() -> SigLIP:
    torch.manual_seed(0)
    vision = nn.Sequential(nn.Flatten(), nn.Linear(3 * IMG * IMG, 16))
    return SigLIP(vision_encoder=vision, text_encoder=_Text())


def _images(seed: int) -> torch.Tensor:
    return torch.randn(B, 3, IMG, IMG, generator=torch.Generator().manual_seed(seed))


def _tokens(seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, VOCAB, (B, SEQ), generator=g)


def make_batch(stage: str) -> dict:
    if stage == "fit":
        return {"image": _images(1), "tokenized_prompt": _tokens(2)}
    return {"image": _images(3), "label": torch.arange(B)}


def tensor_inputs():
    return (), {"images": _images(1), "input_ids": _tokens(2)}
