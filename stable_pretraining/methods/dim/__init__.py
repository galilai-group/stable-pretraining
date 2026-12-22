"""Local Deep InfoMax (DIM) with the Jensen-Shannon estimator.

Hjelm et al., "Learning deep representations by mutual information estimation
and maximization", ICLR 2019. https://arxiv.org/abs/1808.06670

Example::

    import stable_pretraining as spt

    model = spt.methods.LocalDIM("resnet18", local_layer="layer3", low_resolution=True)
"""

from .forward import local_dim
from .loss import DIMPriorLoss, LocalDIMLoss
from .method import LocalDIM, LocalDIMOutput

__all__ = ["DIMPriorLoss", "LocalDIM", "LocalDIMLoss", "LocalDIMOutput", "local_dim"]
