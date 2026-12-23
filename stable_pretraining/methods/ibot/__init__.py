"""iBOT: Image BERT Pre-Training with Online Tokenizer.

Zhou et al., ICLR 2022. https://arxiv.org/abs/2111.07832

Example::

    import stable_pretraining as spt

    model = spt.methods.iBOT("vit_small_patch16_224")
"""

from .forward import _split_cls_patches, ibot  # noqa: F401  (legacy private path)
from .method import _ibot_head, iBOT, iBOTOutput  # noqa: F401

__all__ = ["iBOT", "iBOTOutput", "ibot"]
