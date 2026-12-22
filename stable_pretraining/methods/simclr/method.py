"""SimCLR preset: a timm backbone, an MLP projector and the NT-Xent loss."""

from typing import Sequence, Union

import torch
import torch.nn as nn

from stable_pretraining.backbone import from_timm
from stable_pretraining.losses import NTXEntLoss
from stable_pretraining.methods._base import Method, MethodOutput
from stable_pretraining.methods._common import _build_projector

from .forward import simclr
from .meta import META

__all__ = ["SimCLR", "SimCLROutput"]

#: Kept for backward compatibility: calling the model on tensors returns a
#: :class:`~stable_pretraining.methods.MethodOutput`.
SimCLROutput = MethodOutput


class SimCLR(Method):
    """SimCLR: contrastive joint-embedding self-supervised learning :cite:`chen2020simple`.

    Architecture:
        - **Backbone**: any feature extractor producing a flat [B, D] embedding
          (timm ViT/ResNet with the head removed)
        - **Projector**: 2- or 3-layer MLP mapping features to the contrastive space
        - **Loss**: NT-Xent (normalised temperature-scaled cross entropy)

    :param encoder_name: timm model name (e.g. ``"vit_small_patch16_224"``,
        ``"resnet50"``) or a pre-instantiated ``nn.Module`` whose ``forward``
        returns a ``[B, D]`` tensor.
    :param projector_dims: Hidden + output dimensions of the MLP projector.
        ``(2048, 2048, 128)`` matches the original SimCLR ResNet50 recipe; for
        ViT backbones the input is taken from the encoder embed_dim.
    :param temperature: Temperature for NT-Xent (0.5 in original SimCLR; 0.1
        is common for harder/larger batches).
    :param low_resolution: Adapt first conv for 32x32 inputs (CIFAR-style).
    :param pretrained: Load pretrained timm weights for the encoder.

    Example::

        model = SimCLR(
            encoder_name="vit_small_patch16_224",
            projector_dims=(2048, 2048, 256),
            temperature=0.2,
        )

        v1 = torch.randn(64, 3, 224, 224)
        v2 = torch.randn(64, 3, 224, 224)
        out = model(v1, v2)  # train mode: runs forward.simclr with stage "fit"
        out.loss.backward()

        # eval: single view, embedding only (out.loss is None)
        model.eval()
        out = model(v1)
        features = out.embedding  # [64, embed_dim]
    """

    forward_fn = simclr
    meta = META

    def __init__(
        self,
        encoder_name: Union[str, nn.Module] = "vit_small_patch16_224",
        projector_dims: Sequence[int] = (2048, 2048, 256),
        temperature: float = 0.5,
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
            dummy = torch.zeros(1, 3, 224, 224)
            embed_dim = self.backbone(dummy).shape[-1]
        self.embed_dim = embed_dim

        self.projector = _build_projector(embed_dim, list(projector_dims))
        self.simclr_loss = NTXEntLoss(temperature=temperature)
