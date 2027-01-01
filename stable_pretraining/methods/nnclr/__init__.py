"""NNCLR: Nearest-Neighbor Contrastive Learning of Visual Representations.

Dwibedi et al., ICCV 2021. https://arxiv.org/abs/2104.14548

Example::

    import stable_pretraining as spt

    model = spt.methods.NNCLR(encoder_name="resnet18", low_resolution=True)
"""

from .forward import nnclr
from .method import NNCLR, NNCLROutput

__all__ = ["NNCLR", "NNCLROutput", "nnclr"]
