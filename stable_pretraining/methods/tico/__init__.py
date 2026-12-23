"""TiCO: Transformation Invariance and Covariance Contrast.

Zhu et al., "TiCo: Transformation Invariance and Covariance Contrast for
Self-Supervised Visual Representation Learning", arXiv 2022.
https://arxiv.org/abs/2206.10698

Example::

    import stable_pretraining as spt

    model = spt.methods.TiCO(encoder_name="resnet18", low_resolution=True)
"""

from .forward import tico
from .method import TiCO, TiCOOutput

__all__ = ["TiCO", "TiCOOutput", "tico"]
