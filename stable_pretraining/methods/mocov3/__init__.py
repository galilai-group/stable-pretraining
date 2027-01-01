"""MoCo v3: An Empirical Study of Training Self-Supervised Vision Transformers.

Chen, Xie, He, ICCV 2021. https://arxiv.org/abs/2104.02057

Example::

    import stable_pretraining as spt

    model = spt.methods.MoCov3(encoder_name="vit_small_patch16_224")
"""

from .forward import mocov3
from .method import MoCov3, MoCov3Output

__all__ = ["MoCov3", "MoCov3Output", "mocov3"]
