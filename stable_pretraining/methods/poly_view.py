"""Poly-View Contrastive Learning.

Generalizes two-view contrastive learning to M > 2 augmented views per sample,
contrasting all views of the same instance jointly.

References:
    Shidani, Hjelm, Ramapuram, Webb, Dhekane, Busbridge. "Poly-View
    Contrastive Learning." ICLR 2024.
    https://arxiv.org/abs/2403.05490

Example::

    import torch
    from stable_pretraining.methods import PolyView

    model = PolyView(encoder_name="vit_small_patch16_224", loss="geometric")
    views = [torch.randn(64, 3, 224, 224) for _ in range(4)]
    out = model(*views)  # M = 4 views of the same 64 images
    out.loss.backward()

    # eval: single view, no loss
    model.eval()
    features = model(views[0]).embedding  # [64, embed_dim]
"""

from dataclasses import dataclass
from typing import Literal, Optional, Sequence, Union

import torch
import torch.nn as nn
from transformers.utils import ModelOutput

from stable_pretraining import Module
from stable_pretraining.backbone import from_timm
from stable_pretraining.forward import poly_view as poly_view_forward
from stable_pretraining.losses import PVCLoss, SufficientStatisticsLoss
from stable_pretraining.methods.simclr import _build_projector


@dataclass
class PolyViewOutput(ModelOutput):
    """Output from PolyView forward pass.

    :ivar loss: Poly-view contrastive loss (0 for a single view)
    :ivar embedding: Backbone features [B, D] for a single view, [M * B, D]
        (view-major) for M views
    :ivar projection: Projector outputs [M * B, P] (None for a single view)
    """

    loss: torch.Tensor = None
    embedding: torch.Tensor = None
    projection: Optional[torch.Tensor] = None


class PolyView(Module):
    """Poly-View contrastive learning with M views per sample.

    Generalizes SimCLR from 2 to ``M`` views. It builds the same backbone and
    projector as :class:`SimCLR` and uses a poly-view loss in place of
    NT-Xent. With two views every loss reduces to SimCLR's NT-Xent.

    All views are encoded in one backbone call, so BatchNorm normalizes over
    all ``M * B`` views together, as in SimCLR's `reference implementation
    <https://github.com/google-research/simclr/blob/master/tf2/model.py>`_.
    :class:`SimCLR` encodes each view separately, so with two views the two
    classes give the same results only for backbones and projectors without
    BatchNorm.

    Args:
        encoder_name: timm model name or a pre-instantiated ``nn.Module``
            returning a ``[B, D]`` tensor.
        projector_dims: Hidden + output dimensions of the MLP projector.
        temperature: Contrastive temperature.
        loss: ``"geometric"`` or ``"arithmetic"`` for :class:`PVCLoss` with that
            aggregation, or ``"sufficient_statistics"`` for
            :class:`SufficientStatisticsLoss`.
        low_resolution: Adapt the first conv for 32x32 inputs (CIFAR-style).
        pretrained: Load pretrained timm weights for the encoder.
    """

    def __init__(
        self,
        encoder_name: Union[str, nn.Module] = "vit_small_patch16_224",
        projector_dims: Sequence[int] = (2048, 2048, 256),
        temperature: float = 0.1,
        loss: Literal["geometric", "arithmetic", "sufficient_statistics"] = "geometric",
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

        # Detect the embedding dimension with a tiny dummy input.
        with torch.no_grad():
            self.embed_dim = self.backbone(torch.zeros(1, 3, 224, 224)).shape[-1]

        self.projector = _build_projector(self.embed_dim, list(projector_dims))
        if loss == "sufficient_statistics":
            self.poly_view_loss = SufficientStatisticsLoss(temperature=temperature)
        else:
            self.poly_view_loss = PVCLoss(temperature=temperature, aggregation=loss)

    def forward(
        self,
        view1: Union[torch.Tensor, dict],
        view2: Optional[Union[torch.Tensor, str]] = None,
        *more_views: torch.Tensor,
        stage: Optional[str] = None,
    ) -> Union[PolyViewOutput, dict]:
        """Run Poly-View on ``M`` views, or on a batch dict with a stage.

        Called as ``model(batch, stage="fit")`` (or ``model(batch, "fit")``,
        as :class:`~stable_pretraining.callbacks.OnlineProbe` does), the way
        :class:`~stable_pretraining.Module` training and validation steps call
        it, it runs :func:`~stable_pretraining.forward.poly_view` on the batch
        dict and returns its output dict, so the class trains with
        :class:`~stable_pretraining.Manager`. Called on image tensors
        ``model(view1, view2, *more_views)`` (``M >= 2`` views of the same
        ``B`` images, each ``[B, C, H, W]``), it encodes all views in one
        backbone call and returns a :class:`PolyViewOutput`; with
        ``view2=None`` it only embeds ``view1`` and the loss is zero.

        :param view1: First view ``[B, C, H, W]``, or a batch dict.
        :param view2: Second view. ``None`` returns only the embedding.
        :param more_views: Views ``3..M``.
        :param stage: Training stage, required with a batch dict (may also be
            passed positionally as ``view2``).
        :return: :class:`PolyViewOutput`, or the forward-function dict for a
            batch dict.
        """
        if isinstance(view1, dict):
            # OnlineProbe calls forward(batch, stage) positionally.
            if stage is None and isinstance(view2, str):
                stage = view2
            if stage is None:
                raise ValueError(
                    "A batch dict needs a stage, e.g. model(batch, stage='fit')."
                )
            return poly_view_forward(self, view1, stage)

        if view2 is None:
            if more_views:
                raise ValueError("view2 is None but more views were given.")
            embedding = self.backbone(view1)
            return PolyViewOutput(
                loss=torch.zeros((), device=embedding.device, dtype=embedding.dtype),
                embedding=embedding,
                projection=None,
            )

        views = [view1, view2, *more_views]
        if any(v.shape != view1.shape for v in views):
            raise ValueError(
                "PolyView encodes all views in one backbone call, so every view "
                f"must have the same shape; got {[tuple(v.shape) for v in views]}."
            )
        # One backbone call over all views (view-major), as poly_view does.
        embedding = self.backbone(torch.cat(views, dim=0))
        projection = self.projector(embedding)
        loss = self.poly_view_loss(list(projection.chunk(len(views))))
        return PolyViewOutput(loss=loss, embedding=embedding, projection=projection)
