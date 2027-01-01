"""VICReg: Variance-Invariance-Covariance Regularization for Self-Supervised Learning.

Bardes, Ponce, LeCun, ICLR 2022. https://arxiv.org/abs/2105.04906

Example::

    import stable_pretraining as spt

    model = spt.methods.VICReg(encoder_name="resnet18", low_resolution=True)
"""

from .forward import vicreg
from .method import VICReg, VICRegOutput, _build_vicreg_projector  # noqa: F401

__all__ = ["VICReg", "VICRegOutput", "vicreg"]
