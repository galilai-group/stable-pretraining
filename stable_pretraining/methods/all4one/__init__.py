"""All4One: Symbiotic Neighbour Contrastive Learning via Self-Attention and Redundancy Reduction.

Estepa et al., ICCV 2023. https://arxiv.org/abs/2303.09417

Example::

    import stable_pretraining as spt

    model = spt.methods.All4One(encoder_name="resnet18", low_resolution=True)
"""

from .forward import all4one
from .loss import All4OneLoss
from .method import All4One, All4OneOutput

__all__ = ["All4One", "All4OneLoss", "All4OneOutput", "all4one"]
