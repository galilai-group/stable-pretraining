"""IWM: Learning and Leveraging World Models in Visual Representation Learning.

Garrido, Assran, Ballas, Bardes, Najman & LeCun, 2024. https://arxiv.org/abs/2403.00504

Example::

    import stable_pretraining as spt

    model = spt.methods.IWM("vit_small_patch16_224")
"""

from .forward import iwm
from .method import IWM, IWMOutput

__all__ = ["IWM", "IWMOutput", "iwm"]
