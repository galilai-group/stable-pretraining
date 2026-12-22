"""Alignment and Uniformity self-supervised learning.

Wang and Isola. "Understanding Contrastive Representation Learning through
Alignment and Uniformity on the Hypersphere." ICML 2020.
https://arxiv.org/abs/2005.10242
"""

from dataclasses import dataclass
from typing import Optional, Sequence, Union

import torch
import torch.nn as nn
from transformers.utils import ModelOutput

from stable_pretraining import Module
from stable_pretraining.backbone import from_timm
from stable_pretraining.forward import align_uniform
from stable_pretraining.losses import AlignUniformLoss
from stable_pretraining.methods.simclr import _build_projector


@dataclass
class AlignUniformOutput(ModelOutput):
    """Output from Alignment and Uniformity forward pass.

    :ivar loss: Weighted alignment + uniformity loss (0 in eval mode)
    :ivar embedding: Backbone features [B, D] in eval mode, [2B, D] in train mode
    :ivar projection: Projector outputs [2B, P] (None in eval mode)
    :ivar alignment: Unweighted alignment term (None in eval mode)
    :ivar uniformity: Unweighted uniformity term (None in eval mode)
    """

    loss: torch.Tensor = None
    embedding: torch.Tensor = None
    projection: Optional[torch.Tensor] = None
    alignment: Optional[torch.Tensor] = None
    uniformity: Optional[torch.Tensor] = None


class AlignUniform(Module):
    """Alignment and Uniformity self-supervised learning.

    Architecture:
        - **Backbone**: any feature extractor producing a flat [B, D] embedding
        - **Projector**: SimCLR-style MLP (Linear -> BN -> ReLU -> ... -> Linear -> BN)
        - **Loss**: :class:`~stable_pretraining.losses.AlignUniformLoss` on the
          L2-normalized projections

    :param encoder_name: timm model name or a pre-built module returning ``[B, D]``.
    :param projector_dims: Hidden and output dimensions for the projector.
    :param alignment_weight: Weight applied to the positive-pair alignment term.
    :param uniformity_weight: Weight applied to the embedding uniformity term
        (``lambda`` in the paper, 1 by default).
    :param alpha: Exponent applied to positive-pair distances (paper: 2).
    :param t: Temperature for the Gaussian potential in the uniformity term
        (paper: 2).
    :param low_resolution: Adapt the encoder stem for small images.
    :param pretrained: Load pretrained timm weights when ``encoder_name`` is a name.

    Example::

        model = AlignUniform(encoder_name="vit_small_patch16_224")

        v1 = torch.randn(64, 3, 224, 224)
        v2 = torch.randn(64, 3, 224, 224)
        out = model(v1, v2)
        out.loss.backward()

        # eval: single view, no loss
        model.eval()
        features = model(v1).embedding  # [64, embed_dim]
    """

    def __init__(
        self,
        encoder_name: Union[str, nn.Module] = "vit_small_patch16_224",
        projector_dims: Sequence[int] = (2048, 2048, 256),
        alignment_weight: float = 1.0,
        uniformity_weight: float = 1.0,
        alpha: float = 2.0,
        t: float = 2.0,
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

        self.projector = _build_projector(
            embed_dim, list(projector_dims), final_bn_no_bias=False
        )
        self.align_uniform_loss = AlignUniformLoss(
            alignment_weight=alignment_weight,
            uniformity_weight=uniformity_weight,
            alpha=alpha,
            t=t,
        )

    def forward(
        self,
        view1: Union[torch.Tensor, dict],
        view2: Optional[Union[torch.Tensor, str]] = None,
        stage: Optional[str] = None,
    ) -> Union[AlignUniformOutput, dict]:
        """Run Alignment and Uniformity on two views, or on a batch dict with a stage.

        Called as ``model(batch, stage="fit")`` (or ``model(batch, "fit")``,
        as :class:`~stable_pretraining.callbacks.OnlineProbe` does), the way
        :class:`~stable_pretraining.Module` training and validation steps call
        it, it runs :func:`~stable_pretraining.forward.align_uniform` on the
        batch dict and returns its output dict, so the class trains with
        :class:`~stable_pretraining.Manager`. Called on image tensors, it
        returns an :class:`AlignUniformOutput`; with ``view2=None`` it only
        embeds ``view1``.

        :param view1: First augmented view [B, C, H, W] (or single view at
            eval), or a batch dict.
        :param view2: Second augmented view [B, C, H, W]. If ``None``, returns
            only the backbone embedding (eval mode).
        :param stage: Stage name; required when ``view1`` is a batch dict
            (may also be passed positionally as ``view2``).
        :return: :class:`AlignUniformOutput`, or the forward-function dict for
            a batch dict input.
        """
        if isinstance(view1, dict):
            # OnlineProbe calls forward(batch, stage) positionally.
            if stage is None and isinstance(view2, str):
                stage = view2
            if stage is None:
                raise ValueError(
                    "A batch dict needs a stage, e.g. model(batch, stage='fit')."
                )
            return align_uniform(self, view1, stage)

        if view2 is None:
            embedding = self.backbone(view1)
            return AlignUniformOutput(
                loss=torch.zeros((), device=embedding.device, dtype=embedding.dtype),
                embedding=embedding,
                projection=None,
            )

        h1 = self.backbone(view1)
        h2 = self.backbone(view2)
        z1 = self.projector(h1)
        z2 = self.projector(h2)
        loss, alignment, uniformity = self.align_uniform_loss.loss_and_terms(z1, z2)
        return AlignUniformOutput(
            loss=loss,
            embedding=torch.cat([h1, h2], dim=0),
            projection=torch.cat([z1, z2], dim=0),
            alignment=alignment,
            uniformity=uniformity,
        )
