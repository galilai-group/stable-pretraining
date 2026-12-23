"""TiCO: Transformation Invariance and Covariance Contrast.

Joint-embedding SSL with two terms:
- **Invariance**: cosine similarity between paired views (maximised).
- **Covariance contrast**: penalise the off-diagonal of an EMA-tracked
  covariance of the projected features (decorrelation).

The EMA covariance acts as a soft memory bank; it stabilises the second
term against batch-size variation.

References:
    Zhu et al. "TiCo: Transformation Invariance and Covariance Contrast
    for Self-Supervised Visual Representation Learning." arXiv 2022.
    https://arxiv.org/abs/2206.10698
"""

from typing import Sequence, Union

import torch
import torch.nn as nn

from stable_pretraining.backbone import from_timm
from stable_pretraining.methods._base import Method, MethodOutput

from .forward import tico
from .meta import META

__all__ = ["TiCO", "TiCOOutput"]

#: Kept for backward compatibility: calling the model on tensors returns a
#: :class:`~stable_pretraining.methods.MethodOutput`.
TiCOOutput = MethodOutput


def _projector(in_dim: int, hidden_dim: int, out_dim: int) -> nn.Module:
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim, bias=False),
        nn.BatchNorm1d(hidden_dim),
        nn.ReLU(inplace=True),
        nn.Linear(hidden_dim, hidden_dim, bias=False),
        nn.BatchNorm1d(hidden_dim),
        nn.ReLU(inplace=True),
        nn.Linear(hidden_dim, out_dim),
    )


class TiCO(Method):
    """TiCO joint-embedding SSL :cite:`zhu2022tico`.

    :param encoder_name: timm model or pre-built ``nn.Module``.
    :param projector_dims: ``(hidden, output)`` (default ``(2048, 256)``).
    :param beta: EMA momentum for the covariance (default ``0.9``; paper).
    :param rho: Weight on the covariance-contrast term (default ``20.0``;
        paper used a sweep around 16-20).
    :param low_resolution: Adapt first conv for low-res input.
    :param pretrained: Load pretrained timm weights.

    Example::

        model = TiCO(encoder_name="resnet18", low_resolution=True)
        out = model(v1, v2)  # train mode: runs forward.tico with stage "fit"
        out.loss.backward()

        model.eval()
        features = model(v1).embedding  # eval: out.loss is None
    """

    forward_fn = tico
    meta = META

    def __init__(
        self,
        encoder_name: Union[str, nn.Module] = "vit_small_patch16_224",
        projector_dims: Sequence[int] = (2048, 256),
        beta: float = 0.9,
        rho: float = 20.0,
        low_resolution: bool = False,
        pretrained: bool = False,
    ):
        super().__init__()
        if isinstance(encoder_name, str):
            self.backbone = from_timm(
                encoder_name,
                num_classes=0,
                low_resolution=low_resolution,
                pretrained=pretrained,
            )
        else:
            self.backbone = encoder_name

        with torch.no_grad():
            embed_dim = self.backbone(torch.zeros(1, 3, 224, 224)).shape[-1]
        self.embed_dim = embed_dim
        self.beta = beta
        self.rho = rho

        proj_hidden, proj_out = projector_dims
        self.projector = _projector(embed_dim, proj_hidden, proj_out)
        # EMA covariance buffer (D x D)
        self.register_buffer("C", torch.zeros(proj_out, proj_out))
