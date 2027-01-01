"""SCE: Similarity Contrastive Estimation for Self-Supervised Soft Contrastive Learning.

Denize et al., WACV 2023. https://arxiv.org/abs/2111.14585

Example::

    import stable_pretraining as spt

    model = spt.methods.SCE(encoder_name="resnet18", low_resolution=True)
"""

from .forward import sce
from .loss import SCELoss
from .method import SCE, SCEOutput

__all__ = ["SCE", "SCELoss", "SCEOutput", "sce"]
