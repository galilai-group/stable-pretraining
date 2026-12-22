"""SimDINOv2: Simplifying DINO via Coding Rate Regularization.

Wu et al., arXiv 2025. https://arxiv.org/abs/2502.10385

Example::

    import stable_pretraining as spt

    model = spt.methods.SimDINOv2("vit_small_patch16_224")
"""

from .forward import (  # noqa: F401  (legacy private paths)
    _encode,
    _has_cls_token,
    _simdinov2_forward,
    _simdinov2_patch_masks,
    _split_cls_patches,
    simdinov2,
)
from .loss import SimDINOv2Loss
from .method import SimDINOv2, SimDINOv2Output, _cosine_projector  # noqa: F401

__all__ = ["SimDINOv2", "SimDINOv2Loss", "SimDINOv2Output", "simdinov2"]
