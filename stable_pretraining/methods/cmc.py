"""CMC: Contrastive Multiview Coding.

Self-supervised learning by contrasting different views of the same image,
where the two views are the L (luminance) and ab (chrominance) channels of
CIE Lab color space rather than two independently augmented crops.

References:
    Tian et al. "Contrastive Multiview Coding." ECCV 2020.
    https://arxiv.org/abs/1906.05849

Example::

    from stable_pretraining.methods import CMC
    import lightning as pl

    model = CMC(encoder_name="resnet18", low_resolution=True)

    trainer = pl.Trainer(max_epochs=300)
    trainer.fit(model, dataloader)
"""

from typing import Sequence

import torch
import torch.nn as nn

from stable_pretraining import Module
from stable_pretraining.backbone import from_torchvision
from stable_pretraining.callbacks.queues import UnsortedQueue
from stable_pretraining.forward import cmc as _cmc_forward
from stable_pretraining.losses import CLIPLoss


def _build_projector(in_dim: int, hidden_dims: Sequence[int]) -> nn.Module:
    """Simple MLP projector: Linear -> BN -> ReLU -> ... -> Linear.

    :param in_dim: Backbone output dimension
    :param hidden_dims: Sequence of hidden + output dimensions, e.g. (128,)
    """
    if len(hidden_dims) < 1:
        raise ValueError("hidden_dims must contain at least one entry (the output dim)")
    layers = []
    prev = in_dim
    for i, dim in enumerate(hidden_dims):
        layers.append(nn.Linear(prev, dim))
        if i < len(hidden_dims) - 1:
            layers.append(nn.BatchNorm1d(dim))
            layers.append(nn.ReLU(inplace=True))
        prev = dim
    return nn.Sequential(*layers)


class CMC(Module):
    """CMC: contrastive learning across CIE Lab color-space channels.

    A thin, pre-configured wrapper around :func:`stable_pretraining.forward.cmc`
    (see that function's docstring for the full forward/negatives semantics) —
    :meth:`forward` just builds the backbones/projectors/queues below and
    delegates every call to it, so the logic lives in exactly one place.

    Architecture:
        - **backbone_l**: feature extractor for the 1-channel L (luminance) view
        - **backbone_ab**: feature extractor for the 2-channel ab (chrominance) view
        - **projector_l** / **projector_ab**: MLPs mapping each backbone's
          features to a shared contrastive space
        - **Loss**: bidirectional InfoNCE (:class:`~stable_pretraining.losses.CLIPLoss`)
          between the two projections, plus (when ``queue_length > 0``) a
          per-rank FIFO memory bank of earlier projections used as extra
          negatives — see :func:`stable_pretraining.forward.cmc` for exactly
          which negatives are local vs. gathered across DDP ranks.

    :param encoder_name: torchvision model name (e.g. ``"resnet18"``) used to
        build both ``backbone_l`` and ``backbone_ab`` with the appropriate
        ``in_channels``.
    :param projector_dims: Hidden + output dimensions of each MLP projector.
    :param temperature: Temperature for the bidirectional InfoNCE loss.
    :param queue_length: Size of the per-rank memory bank of earlier L / ab
        projections used as extra negatives (the paper uses 16384). ``0``
        disables the memory bank, leaving only the in-batch/cross-GPU
        negatives from ``CLIPLoss``.
    :param low_resolution: Adapt first conv for 32x32 inputs (CIFAR-style).
    :param pretrained: Load pretrained torchvision weights for the encoders.

    Example::

        model = CMC(encoder_name="resnet18", low_resolution=True)

        batch = {
            "views": [
                {"image": torch.randn(64, 1, 32, 32)},  # L view
                {"image": torch.randn(64, 2, 32, 32)},  # ab view
            ]
        }
        model.train()
        out = model(batch, stage="fit")
        out["loss"].backward()

        model.eval()
        with torch.no_grad():
            out = model(batch, stage="validate")
        features = out["embedding"]  # [64, 2*embed_dim]
    """

    def __init__(
        self,
        encoder_name: str = "resnet18",
        projector_dims: Sequence[int] = (128,),
        temperature: float = 0.07,
        queue_length: int = 16384,
        low_resolution: bool = False,
        pretrained: bool = False,
    ):
        super().__init__()

        weights = "DEFAULT" if pretrained else None
        self.backbone_l = from_torchvision(
            encoder_name,
            low_resolution=low_resolution,
            weights=weights,
            in_channels=1,
        )
        self.backbone_ab = from_torchvision(
            encoder_name,
            low_resolution=low_resolution,
            weights=weights,
            in_channels=2,
        )

        with torch.no_grad():
            size = 32 if low_resolution else 224
            embed_dim = self.backbone_l(torch.zeros(1, 1, size, size)).shape[-1]
        self.embed_dim = embed_dim

        self.projector_l = _build_projector(embed_dim, list(projector_dims))
        self.projector_ab = _build_projector(embed_dim, list(projector_dims))
        self.cmc_loss = CLIPLoss(temperature=temperature)

        projector_dim = list(projector_dims)[-1]
        if queue_length > 0:
            self.queue_l = UnsortedQueue(
                max_length=queue_length, shape=(projector_dim,)
            )
            self.queue_ab = UnsortedQueue(
                max_length=queue_length, shape=(projector_dim,)
            )

    def forward(self, batch: dict, stage: str) -> dict:
        """Delegates to :func:`stable_pretraining.forward.cmc`.

        :param batch: A list/dict of exactly 2 view dicts (L view, then ab
            view), as produced by
            :class:`~stable_pretraining.data.transforms.RGBToLabViews`.
        :param stage: Training stage (``"fit"``, ``"validate"``, or ``"test"``).
        :return: Dict with ``"embedding"`` and, during training, ``"loss"``
            (and ``"label"`` when present in the batch).
        """
        return _cmc_forward(self, batch, stage)
