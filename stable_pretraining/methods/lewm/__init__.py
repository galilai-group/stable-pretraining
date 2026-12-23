"""LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels.

Maes, Le Lidec, Scieur, LeCun & Balestriero, 2026. https://arxiv.org/abs/2603.19312

Example::

    import stable_pretraining as spt

    model = spt.methods.LeWM("vit_tiny_patch16_224", action_dim=25)
"""

from .forward import lewm
from .method import LeWM, LeWMOutput

__all__ = ["LeWM", "LeWMOutput", "lewm"]
