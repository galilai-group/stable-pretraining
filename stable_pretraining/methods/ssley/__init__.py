"""SSL-EY: Unconstrained Stochastic CCA for self-supervised learning.

Chapman, Wells & Aguila, ICLR 2024. https://arxiv.org/abs/2310.01012

Example::

    import stable_pretraining as spt

    model = spt.methods.SSLEY(encoder_name="resnet18", low_resolution=True)
"""

from .forward import ssley
from .loss import SSLEYLoss
from .method import SSLEY, SSLEYOutput

__all__ = ["SSLEY", "SSLEYOutput", "SSLEYLoss", "ssley"]
