"""Tiny CrossMAE instance and batches for the method contract tests."""

import timm
import torch

from stable_pretraining.methods import CrossMAE

B = 2
IMAGE_SIZE = 32
PATCH_SIZE = 8


def _encoder():
    return timm.create_model(
        "vit_tiny_patch16_224",
        img_size=IMAGE_SIZE,
        patch_size=PATCH_SIZE,
        embed_dim=32,
        depth=2,
        num_heads=2,
        num_classes=0,
    )


def build() -> CrossMAE:
    torch.manual_seed(0)
    return CrossMAE(
        encoder_name=_encoder(),
        decoder_embed_dim=16,
        decoder_depth=2,
        decoder_num_heads=2,
        mask_ratio=0.75,
        kept_mask_ratio=0.5,
        image_size=IMAGE_SIZE,
    )


def _images(seed: int) -> torch.Tensor:
    return torch.randn(
        B, 3, IMAGE_SIZE, IMAGE_SIZE, generator=torch.Generator().manual_seed(seed)
    )


def make_batch(stage: str) -> dict:
    label = torch.arange(B)
    if stage == "fit":
        return {"image": _images(1), "label": label}
    return {"image": _images(3), "label": label}


def tensor_inputs():
    return (_images(1),), {}
