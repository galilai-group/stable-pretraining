"""Poly-View Contrastive Learning.

Shidani et al., ICLR 2024. https://arxiv.org/abs/2403.05490

Example::

    import stable_pretraining as spt

    model = spt.methods.PolyView(encoder_name="resnet18", loss="geometric")
"""

from .forward import poly_view
from .loss import PVCLoss, SufficientStatisticsLoss
from .method import PolyView, PolyViewOutput

__all__ = [
    "PVCLoss",
    "PolyView",
    "PolyViewOutput",
    "SufficientStatisticsLoss",
    "poly_view",
]
