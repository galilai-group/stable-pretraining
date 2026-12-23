"""Sub-JEPA: Subspace Gaussian Regularization for Stable End-to-End World Models.

Zhao et al., 2026. https://arxiv.org/abs/2605.09241

Example::

    import stable_pretraining as spt

    model = spt.methods.SubJEPA("vit_tiny_patch16_224", action_dim=2)
"""

from .forward import subjepa
from .loss import SubJEPALoss
from .method import SubJEPA, SubJEPAOutput, SubJEPAPredictor  # noqa: F401

__all__ = ["SubJEPA", "SubJEPALoss", "SubJEPAOutput", "subjepa"]
