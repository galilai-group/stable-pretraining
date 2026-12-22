"""ADNCE: contrastive learning with Gaussian-reweighted negatives (Adjusted InfoNCE).

Wu et al., NeurIPS 2023. https://arxiv.org/abs/2310.11048

Example::

    import stable_pretraining as spt

    model = spt.methods.ADNCE(encoder_name="resnet50", low_resolution=True)
"""

from .forward import adnce
from .loss import ADNCELoss
from .method import ADNCE, ADNCEOutput

__all__ = ["ADNCE", "ADNCELoss", "ADNCEOutput", "adnce"]
