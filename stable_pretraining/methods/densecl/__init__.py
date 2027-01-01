"""DenseCL: Dense Contrastive Learning for Self-Supervised Visual Pre-Training.

Wang, Zhang, Shen, Kong, Li, CVPR 2021. https://arxiv.org/abs/2011.09157

Example::

    import stable_pretraining as spt

    model = spt.methods.DenseCL(encoder_name="resnet18", low_resolution=True)
"""

from .forward import densecl
from .loss import DenseCLLoss
from .method import DenseCL, DenseCLOutput

__all__ = ["DenseCL", "DenseCLLoss", "DenseCLOutput", "densecl"]
