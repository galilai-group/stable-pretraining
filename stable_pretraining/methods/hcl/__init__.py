"""HCL: Contrastive Learning with Hard Negative Samples.

Robinson et al., ICLR 2021. https://arxiv.org/abs/2010.04592

Example::

    import stable_pretraining as spt

    model = spt.methods.HCL(encoder_name="resnet18", low_resolution=True)
"""

from .loss import HCLLoss
from .method import HCL, HCLOutput

__all__ = ["HCL", "HCLLoss", "HCLOutput"]
