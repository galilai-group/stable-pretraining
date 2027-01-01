"""EquiMod: an equivariance module to improve self-supervised learning.

Devillers & Lefort, ICLR 2023. https://arxiv.org/abs/2211.01244

Example::

    import stable_pretraining as spt

    model = spt.methods.EquiMod(encoder_name="resnet18", low_resolution=True)
"""

from .forward import equimod
from .method import EquiMod, EquiModOutput
from .modules import EquivarianceModule

__all__ = ["EquiMod", "EquiModOutput", "EquivarianceModule", "equimod"]
