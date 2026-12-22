"""Tiny SimDINOv2 instance and batches for the method contract tests."""

import torch
from timm.models.vision_transformer import VisionTransformer

from stable_pretraining.methods import SimDINOv2

B = 4


def _vit() -> VisionTransformer:
    return VisionTransformer(
        img_size=32,
        patch_size=8,
        embed_dim=24,
        depth=1,
        num_heads=3,
        num_classes=0,
        dynamic_img_size=True,
    )


def build() -> SimDINOv2:
    torch.manual_seed(0)
    return SimDINOv2(
        encoder_name=_vit(),
        projector_dims=(16, 8),
        image_size=32,
    )


def _images(seed: int, size: int = 32) -> torch.Tensor:
    return torch.randn(B, 3, size, size, generator=torch.Generator().manual_seed(seed))


def make_batch(stage: str) -> dict:
    label = torch.arange(B)
    if stage == "fit":
        return {
            "views": {
                "global_0": {"image": _images(1), "label": label},
                "global_1": {"image": _images(2), "label": label},
                "local_0": {"image": _images(3, 16), "label": label},
                "local_1": {"image": _images(4, 16), "label": label},
            }
        }
    return {"image": _images(5), "label": label}


def tensor_inputs():
    return (), {
        "global_views": [_images(1), _images(2)],
        "local_views": [_images(3, 16), _images(4, 16)],
    }
