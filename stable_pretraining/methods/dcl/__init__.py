"""DCL: Decoupled Contrastive Learning.

Yeh et al., ECCV 2022. https://arxiv.org/abs/2110.06848

Example::

    import stable_pretraining as spt

    model = spt.methods.DCL(encoder_name="resnet18", low_resolution=True)
"""

from .forward import dcl
from .loss import DCLLoss
from .method import DCL, DCLOutput

__all__ = ["DCL", "DCLLoss", "DCLOutput", "dcl"]
