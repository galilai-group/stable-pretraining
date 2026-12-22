"""SSL-EY: self-supervised learning with the Eckhart-Young CCA objective.

Two augmented views are encoded and projected; the centered projections ``X``
and ``Y`` are trained with the unconstrained stochastic CCA loss

    L = -2 tr(C) + tr(V V),
    C = 2 X^T Y / (N - 1),   V = (X^T X + Y^T Y) / (N - 1).

References:
    Chapman, Wells, Aguila. "Unconstrained Stochastic CCA: Unifying Multiview
    and Self-Supervised Learning." ICLR 2024. https://arxiv.org/abs/2310.01012
"""

from dataclasses import dataclass
from typing import Optional, Sequence, Union

import torch
import torch.nn as nn
from transformers.utils import ModelOutput

from stable_pretraining import Module
from stable_pretraining.backbone import from_timm
from stable_pretraining.forward import ssley as ssley_forward
from stable_pretraining.losses import SSLEYLoss


@dataclass
class SSLEYOutput(ModelOutput):
    """Output from SSL-EY forward pass.

    :ivar loss: SSL-EY loss (0 in eval mode)
    :ivar embedding: Backbone features [B, D] in eval mode, [2B, D] in train mode
    :ivar projection: Projector outputs [2B, P] (None in eval mode)
    """

    loss: torch.Tensor = None
    embedding: torch.Tensor = None
    projection: Optional[torch.Tensor] = None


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


class SSLEY(Module):
    """SSL-EY: unconstrained stochastic CCA on two augmented views.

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

    def forward(
        self,
        view1: Union[torch.Tensor, dict],
        view2: Optional[Union[torch.Tensor, str]] = None,
        stage: Optional[str] = None,
    ) -> Union[SSLEYOutput, dict]:
        """Run SSL-EY on two views, or on a batch dict with a stage.

        Called as ``model(batch, stage="fit")`` (or ``model(batch, "fit")``),
        it runs :func:`~stable_pretraining.forward.ssley` on the batch dict and
        returns its output dict, so the class trains with
        :class:`~stable_pretraining.Manager`. Called on image tensors, it
        returns an :class:`SSLEYOutput`; with ``view2=None`` it only embeds
        ``view1``.
        """
        if isinstance(view1, dict):
            if stage is None and isinstance(view2, str):
                stage = view2
            if stage is None:
                raise ValueError(
                    "A batch dict needs a stage, e.g. model(batch, stage='fit')."
                )
            return ssley_forward(self, view1, stage)

        if view2 is None:
            embedding = self.backbone(view1)
            return SSLEYOutput(
                loss=torch.zeros((), device=embedding.device, dtype=embedding.dtype),
                embedding=embedding,
                projection=None,
            )

        h1 = self.backbone(view1)
        h2 = self.backbone(view2)
        z1 = self.projector(h1)
        z2 = self.projector(h2)
        loss = self.ssley_loss(z1, z2)
        return SSLEYOutput(
            loss=loss,
            embedding=torch.cat([h1, h2], dim=0),
            projection=torch.cat([z1, z2], dim=0),
        )
