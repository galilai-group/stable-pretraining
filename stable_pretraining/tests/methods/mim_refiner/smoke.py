"""Tiny MIMRefiner instance and batches for the method contract tests.

Batches are packed with the class's own tensor packer (inherited from iBOT).
"""

import timm
import torch

from stable_pretraining.methods import MIMRefiner

B = 2
IMAGE_SIZE = 32


def _encoder():
    return timm.create_model(
        "vit_tiny_patch16_224",
        img_size=IMAGE_SIZE,
        patch_size=8,
        embed_dim=32,
        depth=2,
        num_heads=2,
        num_classes=0,
    )


def build() -> MIMRefiner:
    torch.manual_seed(0)
    return MIMRefiner(
        pretrained_encoder=_encoder(),
        freeze_lower_blocks=1,
        projector_hidden_dim=16,
        projector_bottleneck_dim=8,
        n_cls_prototypes=8,
        n_patch_prototypes=8,
        image_size=IMAGE_SIZE,
    )


def _images(seed: int) -> torch.Tensor:
    return torch.randn(
        B, 3, IMAGE_SIZE, IMAGE_SIZE, generator=torch.Generator().manual_seed(seed)
    )


def make_batch(stage: str) -> dict:
    if stage == "fit":
        return MIMRefiner.inputs(global_views=[_images(1), _images(2)])
    return MIMRefiner.inputs(images=_images(3))


def tensor_inputs():
    return (), {"global_views": [_images(1), _images(2)]}
