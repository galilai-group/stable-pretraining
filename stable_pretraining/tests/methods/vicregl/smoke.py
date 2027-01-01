"""Tiny VICRegL instance and batches for the method contract tests."""

import torch
from timm.models.vision_transformer import VisionTransformer

from stable_pretraining.methods import VICRegL

B = 4


def _encoder() -> VisionTransformer:
    return VisionTransformer(
        img_size=16,
        patch_size=8,
        embed_dim=16,
        depth=1,
        num_heads=2,
        num_classes=0,
    )


def build() -> VICRegL:
    torch.manual_seed(0)
    return VICRegL(encoder_name=_encoder(), projector_dim=8, image_size=16)


def _images(seed: int) -> torch.Tensor:
    return torch.randn(B, 3, 16, 16, generator=torch.Generator().manual_seed(seed))


def make_batch(stage: str) -> dict:
    label = torch.arange(B)
    if stage == "fit":
        return {
            "views": [
                {"image": _images(1), "label": label},
                {"image": _images(2), "label": label},
            ]
        }
    return {"image": _images(3), "label": label}


def tensor_inputs():
    return (_images(1), _images(2)), {}
