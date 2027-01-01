"""Tiny PMSN instance and batches for the method contract tests."""

import torch
from timm.models.vision_transformer import VisionTransformer

from stable_pretraining.methods import PMSN

B = 4


def _vit() -> VisionTransformer:
    return VisionTransformer(
        img_size=32, patch_size=8, embed_dim=24, depth=1, num_heads=3, num_classes=0
    )


def build() -> PMSN:
    torch.manual_seed(0)
    return PMSN(
        encoder_name=_vit(),
        projector_hidden_dim=16,
        projector_bottleneck_dim=8,
        n_prototypes=16,
        image_size=32,
    )


def _images(seed: int) -> torch.Tensor:
    return torch.randn(B, 3, 32, 32, generator=torch.Generator().manual_seed(seed))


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
