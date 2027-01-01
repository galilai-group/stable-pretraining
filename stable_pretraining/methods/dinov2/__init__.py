"""DINOv2: Learning Robust Visual Features without Supervision.

Oquab et al., TMLR 2024. https://arxiv.org/abs/2304.07193

Example::

    import stable_pretraining as spt

    model = spt.methods.DINOv2("vit_small_patch16_224")
"""

from .forward import _split_cls_patches, dinov2, dinov2_hf  # noqa: F401  (legacy private path)
from .method import DINOv2, DINOv2Output, _ibot_head  # noqa: F401

__all__ = ["DINOv2", "DINOv2Output", "dinov2", "dinov2_hf"]
