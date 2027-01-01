"""DirectPred: BYOL with a directly set linear predictor.

Tian, Chen, Ganguli, ICML 2021. https://arxiv.org/abs/2102.06810

Example::

    import stable_pretraining as spt

    model = spt.methods.DirectPred(
        encoder_name="resnet18", projector_dims=(512, 128), low_resolution=True
    )
"""

from .forward import directpred
from .method import DirectPred

__all__ = ["DirectPred", "directpred"]
