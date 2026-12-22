"""SimCLR: A Simple Framework for Contrastive Learning of Visual Representations.

Chen et al., ICML 2020. https://arxiv.org/abs/2002.05709

Example::

    import stable_pretraining as spt

    model = spt.methods.SimCLR(encoder_name="resnet50", low_resolution=True)
"""

from stable_pretraining.methods._common import _build_projector  # noqa: F401  (legacy path)

from .forward import simclr
from .method import SimCLR, SimCLROutput

__all__ = ["SimCLR", "SimCLROutput", "simclr"]
