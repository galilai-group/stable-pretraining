"""SimCo: symmetric contrastive learning with dual temperatures.

Two augmented views share one encoder and one projector. The cross-view
InfoNCE term uses the intra-anchor temperature, and each anchor's term is
weighted by a detached ratio that compares the positive's hardness under the
inter- and intra-anchor temperatures. No momentum encoder, predictor or queue
is needed.

References:
    Zhang et al. "Dual Temperature Helps Contrastive Learning Without Many
    Negative Samples: Towards Understanding and Simplifying MoCo." CVPR 2022.
    https://arxiv.org/abs/2203.17248

Example::

    from stable_pretraining.methods import SimCo
    import lightning as pl

    model = SimCo(encoder_name="resnet18", low_resolution=True)

    trainer = pl.Trainer(max_epochs=500)
    trainer.fit(model, dataloader)
"""

from typing import Sequence, Union

import torch
import torch.nn as nn

from stable_pretraining.backbone import from_timm
from stable_pretraining.methods._base import Method, MethodOutput

from .forward import simco
from .loss import SimCoLoss
from .meta import META

__all__ = ["SimCo", "SimCoOutput"]


#: Kept for backward compatibility: calling the model on tensors returns a
#: :class:`~stable_pretraining.methods.MethodOutput`.
SimCoOutput = MethodOutput


class SimCo(Method):
    """SimCo: two-view contrastive learning with dual temperatures :cite:`zhang2022dual`.

    Architecture:
        - **Backbone**: any feature extractor producing a flat [B, D] embedding
          (timm ViT/ResNet with the head removed), shared by both views
        - **Projector**: Linear -> ReLU -> Linear, as in the paper's CIFAR setup
        - **Loss**: :class:`~stable_pretraining.losses.SimCoLoss`

    :param encoder_name: timm model name (e.g. ``"vit_small_patch16_224"``,
        ``"resnet18"``) or a pre-instantiated ``nn.Module`` whose ``forward``
        returns a ``[B, D]`` tensor.
    :param projector_dims: ``(hidden, output)`` dimensions of the projector.
    :param intra_temperature: Temperature of the InfoNCE term (``tau_alpha``,
        0.1 in the paper).
    :param inter_temperature: Temperature used only inside the detached
        weight (``tau_beta``, 1.0 in the paper).
    :param low_resolution: Adapt first conv for 32x32 inputs (CIFAR-style).
    :param pretrained: Load pretrained timm weights for the encoder.

    Example::

        model = SimCo(encoder_name="resnet18", projector_dims=(128, 128))

        v1 = torch.randn(64, 3, 224, 224)
        v2 = torch.randn(64, 3, 224, 224)
        out = model(v1, v2)
        out.loss.backward()

        # eval: single view, no loss
        model.eval()
        out = model(v1)
        features = out.embedding  # [64, embed_dim]
    """

    forward_fn = simco
    meta = META

    def __init__(
        self,
        encoder_name: Union[str, nn.Module] = "vit_small_patch16_224",
        projector_dims: Sequence[int] = (2048, 128),
        intra_temperature: float = 0.1,
        inter_temperature: float = 1.0,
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

        # Detect embedding dimension by running a tiny dummy input
        with torch.no_grad():
            embed_dim = self.backbone(torch.zeros(1, 3, 224, 224)).shape[-1]
        self.embed_dim = embed_dim

        if len(projector_dims) != 2:
            raise ValueError("projector_dims must be a (hidden, output) tuple")
        hidden_dim, output_dim = projector_dims
        self.projector = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, output_dim),
        )
        self.simco_loss = SimCoLoss(intra_temperature, inter_temperature)
