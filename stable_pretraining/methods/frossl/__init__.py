"""FroSSL: Frobenius Norm Minimization for Efficient Multiview Self-Supervised Learning.

Skean et al., ECCV 2024. https://arxiv.org/abs/2310.02903

Example::

    import stable_pretraining as spt

    model = spt.methods.FroSSL("resnet18", low_resolution=True)
"""

from .forward import frossl
from .loss import FroSSLLoss
from .method import FroSSL, FroSSLOutput

__all__ = ["FroSSL", "FroSSLOutput", "FroSSLLoss", "frossl"]
