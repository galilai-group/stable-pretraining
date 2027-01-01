"""Tiny FLIP instance and batches for the method contract tests."""

import torch
import torch.nn as nn
from timm.models.vision_transformer import VisionTransformer

from stable_pretraining.methods import FLIP

B = 4


class _Text(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(32, 16)

    def forward(self, input_ids, attention_mask=None):
        return self.embedding(input_ids).mean(1)


def build() -> FLIP:
    torch.manual_seed(0)
    encoder = VisionTransformer(
        img_size=32, patch_size=8, embed_dim=24, depth=1, num_heads=3, num_classes=0
    )
    return FLIP(
        encoder_name=encoder, text_encoder=_Text(), text_dim=16, projector_dim=8
    )


def _images(seed: int) -> torch.Tensor:
    return torch.randn(B, 3, 32, 32, generator=torch.Generator().manual_seed(seed))


def _tokens(seed: int) -> torch.Tensor:
    return torch.randint(0, 32, (B, 6), generator=torch.Generator().manual_seed(seed))


def make_batch(stage: str) -> dict:
    if stage == "fit":
        return {"image": _images(1), "input_ids": _tokens(2)}
    return {"image": _images(3), "label": torch.arange(B)}


def tensor_inputs():
    return (_images(1), _tokens(2)), {}
