"""SimMIM: A Simple Framework for Masked Image Modeling.

Xie et al., CVPR 2022. https://arxiv.org/abs/2111.09886

Example::

    import stable_pretraining as spt

    model = spt.methods.SimMIM(encoder_name="vit_small_patch16_224", mask_ratio=0.6)
"""

from .forward import simmim
from .method import SimMIM, SimMIMOutput

__all__ = ["SimMIM", "SimMIMOutput", "simmim"]
