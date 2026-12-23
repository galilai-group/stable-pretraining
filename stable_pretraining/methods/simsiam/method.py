"""SimSiam: Simple Siamese self-supervised learning.

Two-view siamese network with a stop-gradient on the target branch — no
momentum encoder, no negatives, no large batches. The student has a
backbone, projector, and predictor; the loss is the negative cosine
similarity between the predictor output and a stop-gradient projection
of the other view.

References:
    Chen, He. "Exploring Simple Siamese Representation Learning." CVPR 2021.
    https://arxiv.org/abs/2011.10566
"""

from typing import Union

import torch
import torch.nn as nn

from stable_pretraining.backbone import from_timm
from stable_pretraining.methods._base import Method, MethodOutput

from .forward import simsiam
from .meta import META

__all__ = ["SimSiam", "SimSiamOutput"]

#: Kept for backward compatibility: calling the model on tensors returns a
#: :class:`~stable_pretraining.methods.MethodOutput`.
SimSiamOutput = MethodOutput


def _projector(in_dim: int, hidden_dim: int, out_dim: int) -> nn.Module:
    """SimSiam projector: 3-layer MLP with BN, no final ReLU."""
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim, bias=False),
        nn.BatchNorm1d(hidden_dim),
        nn.ReLU(inplace=True),
        nn.Linear(hidden_dim, hidden_dim, bias=False),
        nn.BatchNorm1d(hidden_dim),
        nn.ReLU(inplace=True),
        nn.Linear(hidden_dim, out_dim, bias=False),
        nn.BatchNorm1d(out_dim, affine=False),
    )


def _predictor(dim: int, hidden_dim: int) -> nn.Module:
    """SimSiam predictor: 2-layer MLP with bottleneck."""
    return nn.Sequential(
        nn.Linear(dim, hidden_dim, bias=False),
        nn.BatchNorm1d(hidden_dim),
        nn.ReLU(inplace=True),
        nn.Linear(hidden_dim, dim),
    )


class SimSiam(Method):
    """SimSiam: simple siamese SSL with stop-gradient :cite:`chen2021exploring`.

    :param encoder_name: timm model name or pre-built ``nn.Module``.
    :param projector_dim: Projector hidden + output dim (default 2048).
    :param predictor_hidden_dim: Predictor bottleneck dim (default 512).
    :param low_resolution: Adapt first conv for 32x32.
    :param pretrained: Load pretrained timm weights.

    Example::

        model = SimSiam(encoder_name="resnet18", low_resolution=True)

        v1 = torch.randn(64, 3, 32, 32)
        v2 = torch.randn(64, 3, 32, 32)
        out = model(v1, v2)  # train mode: runs forward.simsiam with stage "fit"
        out.loss.backward()

        # eval: single view, embedding only (out.loss is None)
        model.eval()
        out = model(v1)
        features = out.embedding  # [64, embed_dim]
    """

    forward_fn = simsiam
    meta = META

    def __init__(
        self,
        encoder_name: Union[str, nn.Module] = "vit_small_patch16_224",
        projector_dim: int = 2048,
        predictor_hidden_dim: int = 512,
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

        self.projector = _projector(embed_dim, projector_dim, projector_dim)
        self.predictor = _predictor(projector_dim, predictor_hidden_dim)
