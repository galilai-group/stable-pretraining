"""CMAE: Contrastive Masked Autoencoders are Stronger Vision Learners.

Huang et al., TPAMI 2023. https://arxiv.org/abs/2207.13532

Example::

    import stable_pretraining as spt

    model = spt.methods.CMAE(encoder_name="vit_small_patch16_224", mask_ratio=0.75)
"""

from .forward import cmae
from .method import CMAE, CMAEOutput

__all__ = ["CMAE", "CMAEOutput", "cmae"]
