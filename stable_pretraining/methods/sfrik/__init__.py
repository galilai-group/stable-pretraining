"""SFRIK: Self-supervised learning with rotation-invariant kernels.

Zheng et al., ICLR 2023. https://arxiv.org/abs/2208.00789

Example::

    import stable_pretraining as spt

    model = spt.methods.SFRIK(encoder_name="resnet18", low_resolution=True)
"""

from .forward import sfrik
from .loss import SFRIKLoss
from .method import SFRIK, SFRIKOutput

__all__ = ["SFRIK", "SFRIKOutput", "SFRIKLoss", "sfrik"]
