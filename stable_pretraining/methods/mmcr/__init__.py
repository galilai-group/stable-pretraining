"""MMCR: Maximum Manifold Capacity Representations.

Yerxa et al., NeurIPS 2023. https://arxiv.org/abs/2303.03307

Example::

    import stable_pretraining as spt

    model = spt.methods.MMCR(encoder_name="resnet18", low_resolution=True)
"""

from .forward import mmcr
from .loss import MMCRLoss
from .method import MMCR, MMCROutput

__all__ = ["MMCR", "MMCROutput", "MMCRLoss", "mmcr"]
