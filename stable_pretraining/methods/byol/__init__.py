"""BYOL: Bootstrap Your Own Latent.

Grill et al., NeurIPS 2020. https://arxiv.org/abs/2006.07733

Example::

    import stable_pretraining as spt

    model = spt.methods.BYOL(encoder_name="resnet18", low_resolution=True)
"""

from stable_pretraining.methods._common import _byol_mlp  # noqa: F401  (legacy path)

from .forward import byol
from .method import BYOL, BYOLOutput

__all__ = ["BYOL", "BYOLOutput", "byol"]
