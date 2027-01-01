"""W-MSE: Whitening Mean-Squared Error.

Joint-embedding SSL where projections are batch-whitened (Cholesky) and
the loss is the MSE between the whitened projections of the two views.
Whitening removes second-order redundancy without negatives or stop-gradient.

References:
    Ermolov et al. "Whitening for Self-Supervised Representation Learning."
    ICML 2021. https://arxiv.org/abs/2007.06346
"""

from typing import Sequence, Union

import torch
import torch.nn as nn

from stable_pretraining.backbone import from_timm
from stable_pretraining.methods._base import Method, MethodOutput

from .forward import wmse
from .meta import META

__all__ = ["WMSE", "WMSEOutput"]

#: Kept for backward compatibility: calling the model on tensors returns a
#: :class:`~stable_pretraining.methods.MethodOutput`.
WMSEOutput = MethodOutput


def _projector(in_dim: int, hidden_dim: int, out_dim: int) -> nn.Module:
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.BatchNorm1d(hidden_dim),
        nn.ReLU(inplace=True),
        nn.Linear(hidden_dim, out_dim),
    )


class WMSE(Method):
    """W-MSE: whitening + MSE between paired views :cite:`ermolov2021whitening`.

    :param encoder_name: timm model name or pre-built ``nn.Module``.
    :param projector_dims: ``(hidden, output)`` for the projector
        (default ``(1024, 64)``; a small whitening dim helps stability).
    :param eps: Cholesky regularisation (default ``1e-3``).
    :param low_resolution: Adapt first conv for low-res input.
    :param pretrained: Load pretrained timm weights.

    Example::

        model = WMSE(encoder_name="resnet18", low_resolution=True)

        v1 = torch.randn(64, 3, 32, 32)
        v2 = torch.randn(64, 3, 32, 32)
        out = model(v1, v2)  # train mode: runs forward.wmse with stage "fit"
        out.loss.backward()

        # eval: single view, embedding only (out.loss is None)
        model.eval()
        out = model(v1)
        features = out.embedding  # [64, embed_dim]
    """

    forward_fn = wmse
    meta = META

    def __init__(
        self,
        encoder_name: Union[str, nn.Module] = "vit_small_patch16_224",
        projector_dims: Sequence[int] = (1024, 64),
        eps: float = 1e-3,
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

        proj_hidden, proj_out = projector_dims
        self.projector = _projector(embed_dim, proj_hidden, proj_out)
        self.eps = eps
