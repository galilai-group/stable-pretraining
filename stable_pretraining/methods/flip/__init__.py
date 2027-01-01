"""FLIP: Scaling Language-Image Pre-training via Masking.

Li et al., CVPR 2023. https://arxiv.org/abs/2212.00794

Example::

    import stable_pretraining as spt

    model = spt.methods.FLIP(text_encoder=text_encoder, text_dim=512, mask_ratio=0.5)
    out = model(images, input_ids)
    out.loss.backward()
"""

from .forward import flip
from .method import FLIP, FLIPOutput

__all__ = ["FLIP", "FLIPOutput", "flip"]
