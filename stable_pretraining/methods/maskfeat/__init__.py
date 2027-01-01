"""MaskFeat: Masked Feature Prediction for Self-Supervised Visual Pre-Training.

Wei et al., CVPR 2022. https://arxiv.org/abs/2112.09133

Example::

    import stable_pretraining as spt

    model = spt.methods.MaskFeat(encoder_name="vit_small_patch16_224", mask_ratio=0.4)
"""

from .forward import maskfeat
from .forward import pi  # noqa: F401  (legacy path: the old module imported math.pi)
from .method import MaskFeat, MaskFeatOutput

__all__ = ["MaskFeat", "MaskFeatOutput", "maskfeat"]
