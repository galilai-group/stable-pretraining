"""NEPA: Next-Embedding Prediction Makes Strong Vision Learners.

Xu et al., 2025. https://arxiv.org/abs/2512.16922

Example::

    import stable_pretraining as spt

    model = spt.methods.NEPA(img_size=224, patch_size=14)
"""

from .forward import nepa
from .method import NEPA, NEPAOutput
from .method import nepa_base_patch14, nepa_large_patch14  # noqa: F401

__all__ = ["NEPA", "NEPAOutput", "nepa"]
