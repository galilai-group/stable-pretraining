"""W-MSE: Whitening for Self-Supervised Representation Learning.

Ermolov et al., ICML 2021. https://arxiv.org/abs/2007.06346

Example::

    import stable_pretraining as spt

    model = spt.methods.WMSE(encoder_name="resnet18", low_resolution=True)
"""

from .forward import _cholesky_whiten, _eigen_whiten  # noqa: F401  (legacy path)
from .forward import wmse
from .method import WMSE, WMSEOutput

__all__ = ["WMSE", "WMSEOutput", "wmse"]
