"""SimCo: Dual Temperature Helps Contrastive Learning Without Many Negative Samples.

Zhang et al., CVPR 2022. https://arxiv.org/abs/2203.17248

Example::

    import stable_pretraining as spt

    model = spt.methods.SimCo(encoder_name="resnet18", low_resolution=True)
"""

from .forward import simco
from .loss import SimCoLoss
from .method import SimCo, SimCoOutput

__all__ = ["SimCo", "SimCoLoss", "SimCoOutput", "simco"]
