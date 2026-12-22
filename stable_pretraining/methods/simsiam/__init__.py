"""SimSiam: Exploring Simple Siamese Representation Learning.

Chen & He, CVPR 2021. https://arxiv.org/abs/2011.10566

Example::

    import stable_pretraining as spt

    model = spt.methods.SimSiam(encoder_name="resnet18", low_resolution=True)
"""

from .forward import _neg_cos_sim  # noqa: F401  (legacy path)
from .forward import simsiam
from .method import SimSiam, SimSiamOutput

__all__ = ["SimSiam", "SimSiamOutput", "simsiam"]
