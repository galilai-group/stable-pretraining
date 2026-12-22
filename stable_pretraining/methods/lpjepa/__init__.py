"""Rectified LpJEPA: Joint-Embedding Predictive Architectures with Sparse and Maximum-Entropy Representations.

Kuang et al., arXiv 2026. https://arxiv.org/abs/2602.01456

Example::

    import stable_pretraining as spt

    model = spt.methods.LpJEPA("resnet18", low_resolution=True)
"""

from .forward import lpjepa
from .loss import RDMReg, SlicedWassersteinDistance
from .method import LpJEPA, LpJEPAOutput

__all__ = [
    "LpJEPA",
    "LpJEPAOutput",
    "RDMReg",
    "SlicedWassersteinDistance",
    "lpjepa",
]
