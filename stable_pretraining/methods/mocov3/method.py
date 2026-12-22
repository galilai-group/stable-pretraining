"""MoCo v3: Momentum Contrast for ViTs.

Symmetric InfoNCE between a student-predicted projection and a momentum
target's projection of the other view. No memory queue (the original MoCo
v3 paper showed it isn't needed for ViTs at modern batch sizes).

References:
    Chen, Xie, He. "An Empirical Study of Training Self-Supervised Vision
    Transformers." ICCV 2021. https://arxiv.org/abs/2104.02057
"""

from typing import Sequence, Union

import torch
import torch.nn as nn

from stable_pretraining.backbone import TeacherStudentWrapper, from_timm
from stable_pretraining.methods._base import Method, MethodOutput

from .forward import mocov3
from .meta import META

__all__ = ["MoCov3", "MoCov3Output"]

#: Kept for backward compatibility: calling the model on tensors returns a
#: :class:`~stable_pretraining.methods.MethodOutput`.
MoCov3Output = MethodOutput


def _mlp(dims: Sequence[int], last_bn: bool = True) -> nn.Module:
    """N-layer Linear-BN-ReLU MLP with optional final BN (no bias)."""
    layers = []
    for i in range(len(dims) - 1):
        is_last = i == len(dims) - 2
        layers.append(nn.Linear(dims[i], dims[i + 1], bias=False))
        if is_last:
            if last_bn:
                layers.append(nn.BatchNorm1d(dims[-1], affine=False))
        else:
            layers.append(nn.BatchNorm1d(dims[i + 1]))
            layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


class MoCov3(Method):
    """MoCo v3: ViT-friendly momentum contrastive learning :cite:`chen2021empirical`.

    Runs :func:`~stable_pretraining.forward.mocov3`. Use
    :class:`~stable_pretraining.callbacks.TeacherStudentCallback` (added by
    :class:`~stable_pretraining.Manager`) to update the momentum encoder.

    Architecture:
        - Backbone (student) wrapped with EMA teacher.
        - Projector (student) wrapped with EMA teacher.
        - Predictor on the student side only.

    :param encoder_name: timm model or pre-built ``nn.Module``.
    :param projector_dims: 3-layer projector dims (default ``(4096, 4096, 256)``).
    :param predictor_hidden_dim: Predictor hidden dim (default 4096).
    :param temperature: InfoNCE temperature (default 0.2).
    :param ema_decay_start: Initial EMA (default 0.99).
    :param ema_decay_end: Final EMA (default 1.0).
    :param low_resolution: Adapt first conv for low-res input.
    :param pretrained: Load pretrained timm weights.

    Example::

        model = MoCov3("vit_small_patch16_224")
        out = model(view1, view2)  # train mode: loss, embedding, prediction, target
        out.loss.backward()

        model.eval()
        features = model(view1).embedding  # momentum-encoder features
    """

    forward_fn = mocov3
    meta = META

    def __init__(
        self,
        encoder_name: Union[str, nn.Module] = "vit_small_patch16_224",
        projector_dims: Sequence[int] = (4096, 4096, 256),
        predictor_hidden_dim: int = 4096,
        temperature: float = 0.2,
        ema_decay_start: float = 0.99,
        ema_decay_end: float = 1.0,
        low_resolution: bool = False,
        pretrained: bool = False,
    ):
        super().__init__()

        if isinstance(encoder_name, str):
            base = from_timm(
                encoder_name,
                num_classes=0,
                low_resolution=low_resolution,
                pretrained=pretrained,
            )
        else:
            base = encoder_name

        with torch.no_grad():
            embed_dim = base(torch.zeros(1, 3, 224, 224)).shape[-1]
        self.embed_dim = embed_dim
        self.temperature = temperature

        proj_dims = (embed_dim, *projector_dims)
        self.backbone = TeacherStudentWrapper(
            base,
            warm_init=True,
            base_ema_coefficient=ema_decay_start,
            final_ema_coefficient=ema_decay_end,
        )
        self.projector = TeacherStudentWrapper(
            _mlp(list(proj_dims), last_bn=True),
            warm_init=True,
            base_ema_coefficient=ema_decay_start,
            final_ema_coefficient=ema_decay_end,
        )
        self.predictor = _mlp(
            [projector_dims[-1], predictor_hidden_dim, projector_dims[-1]],
            last_bn=False,
        )
