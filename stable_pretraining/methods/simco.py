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

from dataclasses import dataclass
from typing import Optional, Sequence, Union

import torch
import torch.nn as nn
from transformers.utils import ModelOutput

from stable_pretraining import Module
from stable_pretraining.backbone import from_timm
from stable_pretraining.forward import simco as simco_forward
from stable_pretraining.losses import SimCoLoss


@dataclass
class SimCoOutput(ModelOutput):
    """Output from SimCo forward pass.

    :ivar loss: Symmetric dual-temperature loss (0 in eval mode)
    :ivar embedding: Backbone features [B, D] in eval mode, [2B, D] in train mode
    :ivar projection: Projector outputs [2B, P] (None in eval mode)
    """

    loss: torch.Tensor = None
    embedding: torch.Tensor = None
    projection: Optional[torch.Tensor] = None


class SimCo(Module):
    """SimCo: two-view contrastive learning with dual temperatures.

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

    def forward(
        self,
        view1: Union[torch.Tensor, dict],
        view2: Optional[Union[torch.Tensor, str]] = None,
        stage: Optional[str] = None,
    ) -> Union[SimCoOutput, dict]:
        """Run SimCo on two views, or on a batch dict with a stage.

        Called on a batch dict with a stage, either as ``model(batch,
        stage="fit")`` or positionally as ``model(batch, "fit")`` (the way
        :class:`~stable_pretraining.callbacks.OnlineProbe` calls it), it runs
        :func:`~stable_pretraining.forward.simco` and returns its output dict,
        so the class trains with :class:`~stable_pretraining.Manager`.

        :param view1: First augmented view [B, C, H, W] (or single view at
            eval), or a batch dict.
        :param view2: Second augmented view [B, C, H, W]. If ``None``, returns
            only the backbone embedding (eval mode). With a batch dict, the
            stage may be passed here positionally.
        :param stage: Stage name when ``view1`` is a batch dict.
        :return: :class:`SimCoOutput`, or the forward function's dict.
        """
        if isinstance(view1, dict):
            if stage is None:
                stage = view2 if isinstance(view2, str) else None
            if stage is None:
                raise ValueError(
                    "A batch dict needs a stage, e.g. model(batch, stage='fit')."
                )
            return simco_forward(self, view1, stage)

        if view2 is None:
            embedding = self.backbone(view1)
            return SimCoOutput(
                loss=torch.zeros((), device=embedding.device, dtype=embedding.dtype),
                embedding=embedding,
                projection=None,
            )

        h1 = self.backbone(view1)
        h2 = self.backbone(view2)
        z1 = self.projector(h1)
        z2 = self.projector(h2)
        loss = self.simco_loss(z1, z2)
        return SimCoOutput(
            loss=loss,
            embedding=torch.cat([h1, h2], dim=0),
            projection=torch.cat([z1, z2], dim=0),
        )
