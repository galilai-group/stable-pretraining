"""RINCE: Robust Contrastive Learning against Noisy Views.

Chuang et al., CVPR 2022. https://arxiv.org/abs/2201.04309
"""

from .loss import RINCELoss
from .method import RINCE

__all__ = ["RINCE", "RINCELoss"]
