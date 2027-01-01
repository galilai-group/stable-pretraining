"""I-JEPA: Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture.

Assran et al., CVPR 2023. https://arxiv.org/abs/2301.08243

Example::

    import stable_pretraining as spt

    model = spt.methods.IJEPA("vit_base_patch16_224")
"""

from .forward import ijepa
from .method import IJEPA, IJEPAOutput

__all__ = ["IJEPA", "IJEPAOutput", "ijepa"]
