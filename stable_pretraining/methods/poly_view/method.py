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

from typing import Literal, Sequence, Union

import torch
import torch.nn as nn

from stable_pretraining.backbone import from_timm
from stable_pretraining.methods._base import Method, MethodOutput
from stable_pretraining.methods._common import _build_projector

from .forward import poly_view
from .loss import PVCLoss, SufficientStatisticsLoss
from .meta import META

__all__ = ["PolyView", "PolyViewOutput"]


#: Kept for backward compatibility: calling the model on tensors returns a
#: :class:`~stable_pretraining.methods.MethodOutput`.
PolyViewOutput = MethodOutput


class PolyView(Method):
    """Poly-View contrastive learning with M views per sample :cite:`shidani2024polyview`.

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

    forward_fn = poly_view
    meta = META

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
