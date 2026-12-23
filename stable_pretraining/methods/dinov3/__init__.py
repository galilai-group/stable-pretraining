"""DINOv3.

Siméoni et al., arXiv 2025. https://arxiv.org/abs/2508.10104

Example::

    import stable_pretraining as spt

    model = spt.methods.DINOv3("vit_small_patch16_224", n_register_tokens=4)
"""

from .forward import _koleo_loss, _split_cls_patches, dinov3  # noqa: F401
from .method import DINOv3, DINOv3Output, _ibot_head  # noqa: F401

__all__ = ["DINOv3", "DINOv3Output", "dinov3"]
