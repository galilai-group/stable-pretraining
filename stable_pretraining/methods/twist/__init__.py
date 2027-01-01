"""TWIST: Self-Supervised Learning by Estimating Twin Class Distributions.

Wang et al., arXiv 2021. https://arxiv.org/abs/2110.07402

Example::

    import stable_pretraining as spt

    model = spt.methods.TWIST(encoder_name="resnet50", low_resolution=True)
"""

from .forward import twist
from .loss import TWISTLoss
from .method import TWIST, TWISTOutput
from .method import _build_twist_projector  # noqa: F401  (legacy path)

__all__ = ["TWIST", "TWISTOutput", "TWISTLoss", "twist"]
