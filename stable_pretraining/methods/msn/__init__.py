"""MSN: Masked Siamese Networks for Label-Efficient Learning.

Assran et al., ECCV 2022. https://arxiv.org/abs/2204.07141

Example::

    import stable_pretraining as spt

    model = spt.methods.MSN("vit_small_patch16_224")
"""

from .forward import _to_cls, msn  # noqa: F401  (legacy private path)
from .method import MSN, MSNOutput, _msn_head  # noqa: F401

__all__ = ["MSN", "MSNOutput", "msn"]
