"""VISReg: Variance-Invariance-Sketching Regularization for JEPA training.

Wu, Balestriero & Levine, 2026. https://arxiv.org/abs/2606.02572

Example::

    import stable_pretraining as spt

    model = spt.methods.VISReg("vit_small_patch16_224")
"""

from .forward import visreg
from .loss import VISRegLoss
from .method import VISReg, VISRegOutput

__all__ = ["VISReg", "VISRegLoss", "VISRegOutput", "visreg"]
