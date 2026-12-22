"""VIbCReg: Variance-Invariance-better-Covariance Regularization.

Lee & Aune, arXiv 2021. https://arxiv.org/abs/2109.00783

Example::

    import stable_pretraining as spt

    model = spt.methods.VIbCReg(encoder_name="resnet18", low_resolution=True)
"""

from .forward import vibcreg
from .loss import VIbCRegLoss
from .method import VIbCReg, VIbCRegOutput

__all__ = ["VIbCReg", "VIbCRegOutput", "VIbCRegLoss", "vibcreg"]
