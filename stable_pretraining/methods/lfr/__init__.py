"""LFR: Self-supervised Representation Learning From Random Data Projectors.

Sui et al., ICLR 2024. https://arxiv.org/abs/2310.07756

Example::

    import stable_pretraining as spt

    model = spt.methods.LFR(encoder_name="resnet18", low_resolution=True)
    out = model(torch.randn(8, 3, 32, 32))
    out.loss.backward()
"""

from .forward import lfr
from .loss import BatchwiseBarlowTwinsLoss
from .method import (  # noqa: F401  (public helpers, importable from here)
    LFR,
    LFROutput,
    beta_init_,
    predictor_mlp,
    random_image_projector,
    select_diverse_projectors,
    weight_dropout_,
)

from .method import _frozen  # noqa: F401  (legacy private path)

__all__ = ["BatchwiseBarlowTwinsLoss", "LFR", "LFROutput", "lfr"]
