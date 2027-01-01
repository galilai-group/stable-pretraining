"""MAE: Masked Autoencoders Are Scalable Vision Learners.

He et al., CVPR 2022. https://arxiv.org/abs/2111.06377

Example::

    import stable_pretraining as spt

    model = spt.methods.MAE("vit_base_patch16_224", mask_ratio=0.75)
"""

from .forward import mae
from .method import MAE, MAEOutput

__all__ = ["MAE", "MAEOutput", "mae"]
