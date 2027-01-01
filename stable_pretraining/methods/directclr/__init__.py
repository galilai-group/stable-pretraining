"""DirectCLR: contrastive learning on a fixed encoder subspace.

Jing et al., "Understanding Dimensional Collapse in Contrastive Self-supervised
Learning", ICLR 2022. https://arxiv.org/abs/2110.09348

Example::

    import stable_pretraining as spt

    model = spt.methods.DirectCLR(encoder_name="resnet50", subspace_dim=360)
"""

from .forward import directclr
from .method import DirectCLR, DirectCLROutput

__all__ = ["DirectCLR", "DirectCLROutput", "directclr"]
