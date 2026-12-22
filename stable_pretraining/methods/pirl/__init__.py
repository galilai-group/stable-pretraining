"""PIRL: Pretext-Invariant Representation Learning.

Misra & van der Maaten, "Self-Supervised Learning of Pretext-Invariant
Representations", CVPR 2020. https://arxiv.org/abs/1912.01991

Example::

    import stable_pretraining as spt

    model = spt.methods.PIRL(encoder_name="resnet18", low_resolution=True)
"""

from .forward import pirl
from .method import PIRL, PIRLOutput

from .forward import _shuffle_patches  # noqa: F401  (legacy private path)

__all__ = ["PIRL", "PIRLOutput", "pirl"]
