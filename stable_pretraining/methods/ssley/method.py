"""SSL-EY: self-supervised learning with the Eckhart-Young CCA objective.

Two augmented views are encoded and projected; the centered projections ``X``
and ``Y`` are trained with the unconstrained stochastic CCA loss

    L = -2 tr(C) + tr(V V),
    C = 2 X^T Y / (N - 1),   V = (X^T X + Y^T Y) / (N - 1).

References:
    Chapman, Wells, Aguila. "Unconstrained Stochastic CCA: Unifying Multiview
    and Self-Supervised Learning." ICLR 2024. https://arxiv.org/abs/2310.01012
"""

from typing import Sequence, Union

import torch
import torch.nn as nn

from stable_pretraining.backbone import from_timm
from stable_pretraining.methods._base import Method, MethodOutput

from .forward import ssley
from .loss import SSLEYLoss
from .meta import META

__all__ = ["SSLEY", "SSLEYOutput"]

#: Kept for backward compatibility: calling the model on tensors returns a
#: :class:`~stable_pretraining.methods.MethodOutput`.
SSLEYOutput = MethodOutput


def _build_projector(in_dim: int, dims: Sequence[int]) -> nn.Module:
    """Author projector: (Linear -> BN -> ReLU) for hidden layers, then Linear.

    :param in_dim: Backbone output dimension
    :param dims: Hidden + output dimensions, e.g. ``(2048, 2048, 2048)``
    """
    if len(dims) < 1:
        raise ValueError("projector_dims must contain at least one entry")
    layers = []
    prev = in_dim
    for i, dim in enumerate(dims):
        layers.append(nn.Linear(prev, dim))
        if i < len(dims) - 1:
            layers.extend([nn.BatchNorm1d(dim), nn.ReLU()])
        prev = dim
    return nn.Sequential(*layers)


class SSLEY(Method):
    """SSL-EY: unconstrained stochastic CCA on two augmented views :cite:`chapman2024unconstrained`.

    :param encoder_name: timm model name (e.g. ``"vit_small_patch16_224"``,
        ``"resnet18"``) or a pre-instantiated ``nn.Module`` whose ``forward``
        returns a ``[B, D]`` tensor.
    :param projector_dims: Hidden + output dimensions of the projector.
        ``(2048, 2048, 2048)`` matches the authors' CIFAR recipe.
    :param force_float32: Compute the covariance arithmetic in float32 for
        half/bfloat16 inputs (see :class:`~stable_pretraining.losses.SSLEYLoss`).
    :param low_resolution: Adapt first conv for 32x32 inputs (CIFAR-style).
    :param pretrained: Load pretrained timm weights for the encoder.

    Example::

        model = SSLEY(encoder_name="resnet18", low_resolution=True)
        out = model(v1, v2)
        out.loss.backward()

        # Trains with Manager through the dict-based forward; the default
        # optimizer is AdamW(lr=1e-3), override it with ``model.optim``.
        spt.Manager(trainer=trainer, module=model, data=data)()
    """

    forward_fn = ssley
    meta = META

    def __init__(
        self,
        encoder_name: Union[str, nn.Module] = "vit_small_patch16_224",
        projector_dims: Sequence[int] = (2048, 2048, 2048),
        force_float32: bool = True,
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

        self.projector = _build_projector(embed_dim, list(projector_dims))
        self.ssley_loss = SSLEYLoss(force_float32=force_float32)
        # Default optimizer kept from the contributed class; override with
        # ``model.optim = {...}`` (the CIFAR recipe uses LARS + warmup/cosine).
        self.optim = {"optimizer": {"type": "AdamW", "lr": 1e-3}}
