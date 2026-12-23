"""ReSSL: Relational Self-Supervised Learning with Weak Augmentation.

Zheng et al., NeurIPS 2021. https://arxiv.org/abs/2107.09282

Example::

    import stable_pretraining as spt

    model = spt.methods.ReSSL(encoder_name="resnet18", low_resolution=True)
"""

from .forward import ressl
from .loss import ReSSLLoss
from .method import ReSSL, ReSSLOutput

__all__ = ["ReSSL", "ReSSLLoss", "ReSSLOutput", "ressl"]
