"""Point-JEPA: joint-embedding predictive learning on point clouds.

Saito, Kudeshia and Poovvancheri. "Point-JEPA: A Joint Embedding Predictive
Architecture for Self-Supervised Learning on Point Cloud." 2024. https://arxiv.org/abs/2404.16432

Example::

    import stable_pretraining as spt

    model = spt.methods.PointJEPA()
    out = model(torch.randn(4, 1024, 3))  # XYZ point clouds [B, N, 3]
    out.loss.backward()
"""

from .forward import point_jepa
from .method import PointJEPA, PointJEPAOutput

__all__ = ["PointJEPA", "PointJEPAOutput", "point_jepa"]
