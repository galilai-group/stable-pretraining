"""MEC: Self-Supervised Learning via Maximum Entropy Coding.

Liu et al., NeurIPS 2022. https://arxiv.org/abs/2210.11464

Example::

    import stable_pretraining as spt

    model = spt.methods.MEC(
        encoder_name="resnet18", low_resolution=True, symmetric=True
    )
"""

from .forward import _mec_lambda_inv_scale  # noqa: F401  (legacy path)
from .forward import mec
from .loss import MECLoss
from .method import MEC, MECOutput

__all__ = ["MEC", "MECLoss", "MECOutput", "mec"]
