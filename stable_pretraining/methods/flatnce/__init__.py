"""FlatNCE: breaking the log-K curse on contrastive learners.

Chen et al., arXiv 2021. https://arxiv.org/abs/2107.01152

Example::

    import stable_pretraining as spt

    model = spt.methods.FlatNCE(encoder_name="resnet18", low_resolution=True)
"""

from .forward import flatnce
from .loss import FlatNCELoss
from .method import FlatNCE, FlatNCEOutput

__all__ = ["FlatNCE", "FlatNCELoss", "FlatNCEOutput", "flatnce"]
