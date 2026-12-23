"""CorInfoMax: Self-Supervised Learning with an Information Maximization Criterion.

Ozsoy et al., NeurIPS 2022. https://arxiv.org/abs/2209.07999

Example::

    import stable_pretraining as spt

    model = spt.methods.CorInfoMax(encoder_name="resnet50", projector_dims=(2048, 128))
"""

from .forward import corinfomax
from .loss import CorInfoMaxLoss
from .method import CorInfoMax, CorInfoMaxOutput

__all__ = ["CorInfoMax", "CorInfoMaxOutput", "CorInfoMaxLoss", "corinfomax"]
