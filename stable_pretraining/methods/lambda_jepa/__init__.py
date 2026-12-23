"""λ-JEPA: Spectral Anti-Collapse Regularization for Self-Supervised Learning.

Demirel et al., arXiv 2026. https://arxiv.org/abs/2609.35288

Example::

    import stable_pretraining as spt

    model = spt.methods.LambdaJEPA("vit_small_patch16_224")
"""

from .forward import lambda_jepa
from .loss import SACRegLoss
from .method import LambdaJEPA, LambdaJEPAOutput

__all__ = ["LambdaJEPA", "LambdaJEPAOutput", "SACRegLoss", "lambda_jepa"]
