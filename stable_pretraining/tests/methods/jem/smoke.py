"""Tiny JEM instance and batches for the method contract tests."""

import timm
import torch

from stable_pretraining.methods import JEM

B = 2


def build() -> JEM:
    torch.manual_seed(0)
    encoder = timm.models.VisionTransformer(
        img_size=32,
        patch_size=8,
        embed_dim=32,
        depth=3,
        num_heads=2,
        class_token=False,
        reg_tokens=1,
        global_pool="avg",
        num_classes=0,
        dynamic_img_size=True,
    )
    return JEM(
        encoder_name=encoder,
        projector_dims=(32, 32, 8),
        num_categories=16,
        structure_dim=16,
    )


def _images(seed: int, size: int = 32) -> torch.Tensor:
    return torch.randn(B, 3, size, size, generator=torch.Generator().manual_seed(seed))


def make_batch(stage: str) -> dict:
    if stage == "fit":
        label = torch.arange(B)
        return {
            "teacher": {
                "image": _images(1),
                "offset": torch.zeros(B, 2, dtype=torch.long),
                "label": label,
            },
            "global": {
                "image": _images(2),
                "offset": torch.tensor([[0, 1], [1, 0]]),
            },
            "local_0": {
                "image": _images(4, size=16),
                "offset": torch.tensor([[1, 1], [2, 0]]),
            },
        }
    return {"image": _images(3), "label": torch.arange(B)}


def tensor_inputs():
    return (_images(1), _images(2)), {}
