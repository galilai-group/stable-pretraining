"""MoCo v2: Improved Baselines with Momentum Contrastive Learning.

Chen, Fan, Girshick, He, arXiv 2020. https://arxiv.org/abs/2003.04297

Example::

    import stable_pretraining as spt

    model = spt.methods.MoCov2(encoder_name="resnet18", low_resolution=True)
"""

from .forward import mocov2
from .method import MoCov2, MoCov2Output

from stable_pretraining.methods._common import _projector  # noqa: F401  (legacy private path)

__all__ = ["MoCov2", "MoCov2Output", "mocov2"]
