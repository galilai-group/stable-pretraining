"""ReSA: Clustering Properties of Self-Supervised Learning.

Weng et al., ICML 2025. https://arxiv.org/abs/2501.18452

Example::

    import stable_pretraining as spt

    model = spt.methods.ReSA(encoder_name="resnet18", low_resolution=True)
"""

from .forward import resa
from .loss import ReSALoss
from .method import ReSA, ReSAOutput, _build_resa_projector  # noqa: F401

__all__ = ["ReSA", "ReSALoss", "ReSAOutput", "resa"]
