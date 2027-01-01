"""CMC: Contrastive Multiview Coding.

Tian et al., ECCV 2020. https://arxiv.org/abs/1906.05849

Example::

    import stable_pretraining as spt

    model = spt.methods.CMC(encoder_name="resnet18", low_resolution=True)
"""

from .forward import cmc
from .method import CMC, CMCOutput

__all__ = ["CMC", "CMCOutput", "cmc"]
