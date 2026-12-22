"""DINO: Emerging Properties in Self-Supervised Vision Transformers.

Caron et al., ICCV 2021. https://arxiv.org/abs/2104.14294

Example::

    import stable_pretraining as spt

    model = spt.methods.DINO(
        "vit_small_patch16_224", encoder_kwargs={"dynamic_img_size": True}
    )
"""

from .forward import dino
from .method import DINO, DINOOutput, _build_dino_projector, _to_cls  # noqa: F401

__all__ = ["DINO", "DINOOutput", "dino"]
