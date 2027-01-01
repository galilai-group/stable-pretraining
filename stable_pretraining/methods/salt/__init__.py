"""SALT: Rethinking JEPA: Compute-Efficient Video SSL with Frozen Teachers.

Li et al., 2025. https://arxiv.org/abs/2509.24317

Example::

    import stable_pretraining as spt

    model = spt.methods.SALT("vit_tiny_patch16_224")
"""

from .forward import salt
from .method import SALT, SALTOutput

__all__ = ["SALT", "SALTOutput", "salt"]
