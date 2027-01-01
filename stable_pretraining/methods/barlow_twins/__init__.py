"""Barlow Twins: Self-Supervised Learning via Redundancy Reduction.

Zbontar et al., ICML 2021. https://arxiv.org/abs/2103.03230

Example::

    import stable_pretraining as spt

    model = spt.methods.BarlowTwins(encoder_name="resnet50", low_resolution=True)
"""

from .forward import barlow_twins
from .method import BarlowTwins, BarlowTwinsOutput
from .method import _build_barlow_projector  # noqa: F401  (legacy path)

__all__ = ["BarlowTwins", "BarlowTwinsOutput", "barlow_twins"]
