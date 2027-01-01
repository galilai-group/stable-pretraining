"""FroSSL: Frobenius Norm Minimization for Self-Supervised Learning.

Joint-embedding self-supervised learning that minimizes the log squared
Frobenius norm of each view's trace-normalized Gram matrix (an entropy
surrogate) and pulls every view toward the mean view.

References:
    Skean et al. "FroSSL: Frobenius Norm Minimization for Efficient Multiview
    Self-Supervised Learning." ECCV 2024. https://arxiv.org/abs/2310.02903

Example::

    import stable_pretraining as spt

    model = spt.FroSSL(
        "resnet18",
        projector_dims=(2048, 2048, 1024),
        invariance_weight=1.4,
        low_resolution=True,
    )
    model.optim = {"optimizer": {"type": "SGD", "lr": 0.03, "momentum": 0.9}}
    spt.Manager(trainer=trainer, module=model, data=data)()
"""

from typing import Sequence, Union

import torch
import torch.nn as nn

from stable_pretraining.backbone import from_timm
from stable_pretraining.methods._base import Method, MethodOutput
from stable_pretraining.methods._common import _two_views_or_list

from .forward import frossl
from .loss import FroSSLLoss
from .meta import META

__all__ = ["FroSSL", "FroSSLOutput"]

#: Kept for backward compatibility: calling the model on tensors returns a
#: :class:`~stable_pretraining.methods.MethodOutput`.
FroSSLOutput = MethodOutput


def _frossl_projector(in_dim: int, dims: Sequence[int]) -> nn.Module:
    """Authors' projector: (Linear -> BN -> ReLU) x (len(dims) - 1) -> Linear."""
    if len(dims) < 1:
        raise ValueError("projector_dims must contain at least the output dim")
    layers = []
    prev = in_dim
    for dim in dims[:-1]:
        layers += [nn.Linear(prev, dim), nn.BatchNorm1d(dim), nn.ReLU()]
        prev = dim
    layers.append(nn.Linear(prev, dims[-1]))
    return nn.Sequential(*layers)


class FroSSL(Method):
    """FroSSL: multiview Frobenius-norm joint-embedding learning.

    :param encoder_name: timm model name or pre-built ``nn.Module`` returning
        ``[B, D]`` features.
    :param projector_dims: Hidden + output dimensions of the projector
        (default ``(2048, 2048, 1024)``, the authors' CIFAR recipe).
    :param invariance_weight: Weight of the mean-view invariance term
        (default 1.0, the authors' default).
    :param low_resolution: Adapt first conv for low-res input.
    :param pretrained: Load pretrained timm weights.

    Note:
        Called as ``model(batch, stage="fit")`` (or ``model(batch, "fit")``)
        it runs :func:`~stable_pretraining.forward.frossl`, so it trains with
        :class:`~stable_pretraining.Manager` on two or more views. Tensor calls
        take the views as ``model(v1, v2, ...)`` or ``model([v1, v2, ...])``.
        Introduced by Skean et al. :cite:`skean2024frossl`.
    """

    forward_fn = frossl
    meta = META
    inputs = _two_views_or_list

    def __init__(
        self,
        encoder_name: Union[str, nn.Module] = "vit_small_patch16_224",
        projector_dims: Sequence[int] = (2048, 2048, 1024),
        invariance_weight: float = 1.0,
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

        self.projector = _frossl_projector(embed_dim, list(projector_dims))
        self.frossl_loss = FroSSLLoss(invariance_weight=invariance_weight)
