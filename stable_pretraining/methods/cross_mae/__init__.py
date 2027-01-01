"""CrossMAE: Rethinking Patch Dependence for Masked Autoencoders.

Fu et al., TMLR 2025. https://arxiv.org/abs/2401.14391

Example::

    import stable_pretraining as spt

    model = spt.methods.CrossMAE(encoder_name="vit_small_patch16_224", mask_ratio=0.75)
"""

from .forward import cross_mae
from .method import CrossMAE, CrossMAEOutput
from .modules import CrossMAEDecoder  # noqa: F401  (legacy path)

__all__ = ["CrossMAE", "CrossMAEOutput", "cross_mae"]
