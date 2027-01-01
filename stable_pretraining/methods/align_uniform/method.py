"""Alignment and Uniformity self-supervised learning.

Wang and Isola. "Understanding Contrastive Representation Learning through
Alignment and Uniformity on the Hypersphere." ICML 2020.
https://arxiv.org/abs/2005.10242
"""

from typing import Sequence, Union

import torch
import torch.nn as nn

from stable_pretraining.backbone import from_timm
from stable_pretraining.methods._base import Method, MethodOutput
from stable_pretraining.methods._common import _build_projector

from .forward import align_uniform
from .loss import AlignUniformLoss
from .meta import META

__all__ = ["AlignUniform", "AlignUniformOutput"]


#: Kept for backward compatibility: calling the model on tensors returns a
#: :class:`~stable_pretraining.methods.MethodOutput`.
AlignUniformOutput = MethodOutput


class AlignUniform(Method):
    """Alignment and Uniformity self-supervised learning :cite:`wang2020understanding`.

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

    forward_fn = align_uniform
    meta = META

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
