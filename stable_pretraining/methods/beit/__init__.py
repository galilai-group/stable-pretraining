"""BEiT: BERT Pre-Training of Image Transformers.

Bao et al., ICLR 2022. https://arxiv.org/abs/2106.08254

Example::

    import stable_pretraining as spt

    model = spt.methods.BEiT(encoder_name="vit_small_patch16_224", tokenizer=tokenizer)
"""

from .forward import beit
from .method import BEiT, BEiTOutput
from .method import patch_kmeans_tokenizer  # noqa: F401  (legacy path)

__all__ = ["BEiT", "BEiTOutput", "beit"]
