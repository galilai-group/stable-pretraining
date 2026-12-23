"""VICRegL: Self-Supervised Learning of Local Visual Features.

Bardes, Ponce, LeCun, NeurIPS 2022. https://arxiv.org/abs/2210.01571

Example::

    import stable_pretraining as spt

    model = spt.methods.VICRegL(encoder_name="vit_small_patch16_224")
"""

from .forward import vicregl
from .method import VICRegL, VICRegLOutput

__all__ = ["VICRegL", "VICRegLOutput", "vicregl"]
