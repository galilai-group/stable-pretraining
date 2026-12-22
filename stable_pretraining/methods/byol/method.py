"""BYOL: Bootstrap Your Own Latent.

Self-supervised learning without negative pairs. The student network has a
backbone, a projector, and a predictor; the teacher (EMA of student) has
only a backbone and projector. The student predicts the teacher's projection
of the other view; the loss is symmetric MSE between L2-normalised vectors.

References:
    Grill et al. "Bootstrap Your Own Latent: A New Approach to
    Self-Supervised Learning." NeurIPS 2020.
    https://arxiv.org/abs/2006.07733
"""

from typing import Sequence, Union

import torch
import torch.nn as nn

from stable_pretraining.backbone import TeacherStudentWrapper, from_timm
from stable_pretraining.losses import BYOLLoss
from stable_pretraining.methods._base import Method, MethodOutput
from stable_pretraining.methods._common import _byol_mlp

from .forward import byol
from .meta import META

__all__ = ["BYOL", "BYOLOutput"]

#: Kept for backward compatibility: calling the model on tensors returns a
#: :class:`~stable_pretraining.methods.MethodOutput`.
BYOLOutput = MethodOutput


class BYOL(Method):
    """BYOL self-supervised learning with EMA target network :cite:`grill2020bootstrap`.

    :param encoder_name: timm model name or pre-built ``nn.Module``.
    :param projector_dims: ``(hidden, output)`` for the 2-layer projector
        (default ``(4096, 256)``).
    :param predictor_dims: ``(hidden, output)`` for the predictor
        (default ``(4096, 256)``).
    :param ema_decay_start: Initial EMA decay (default 0.99).
    :param ema_decay_end: Final EMA decay (default 1.0).
    :param low_resolution: Adapt first conv for low-res input.
    :param pretrained: Load pretrained timm weights.

    Note:
        Use :class:`~stable_pretraining.callbacks.TeacherStudentCallback`
        to drive teacher EMA updates during training.

    Example::

        model = BYOL(encoder_name="resnet18", low_resolution=True)

        v1 = torch.randn(64, 3, 32, 32)
        v2 = torch.randn(64, 3, 32, 32)
        out = model(v1, v2)  # train mode: runs forward.byol with stage "fit"
        out.loss.backward()

        # eval: single view, teacher embedding only (out.loss is None)
        model.eval()
        out = model(v1)
        features = out.embedding  # [64, embed_dim]
    """

    forward_fn = byol
    meta = META

    def __init__(
        self,
        encoder_name: Union[str, nn.Module] = "vit_small_patch16_224",
        projector_dims: Sequence[int] = (4096, 256),
        predictor_dims: Sequence[int] = (4096, 256),
        ema_decay_start: float = 0.99,
        ema_decay_end: float = 1.0,
        low_resolution: bool = False,
        pretrained: bool = False,
    ):
        super().__init__()

        if isinstance(encoder_name, str):
            base_backbone = from_timm(
                encoder_name,
                num_classes=0,
                low_resolution=low_resolution,
                pretrained=pretrained,
            )
        else:
            base_backbone = encoder_name

        with torch.no_grad():
            embed_dim = base_backbone(torch.zeros(1, 3, 224, 224)).shape[-1]
        self.embed_dim = embed_dim

        if len(projector_dims) != 2 or len(predictor_dims) != 2:
            raise ValueError(
                "projector_dims and predictor_dims must be (hidden, output) tuples"
            )
        proj_hidden, proj_out = projector_dims
        pred_hidden, pred_out = predictor_dims
        if pred_out != proj_out:
            raise ValueError(
                f"predictor output dim ({pred_out}) must match projector output dim ({proj_out})"
            )

        self.backbone = TeacherStudentWrapper(
            base_backbone,
            warm_init=True,
            base_ema_coefficient=ema_decay_start,
            final_ema_coefficient=ema_decay_end,
        )
        self.projector = TeacherStudentWrapper(
            _byol_mlp(embed_dim, proj_hidden, proj_out),
            warm_init=True,
            base_ema_coefficient=ema_decay_start,
            final_ema_coefficient=ema_decay_end,
        )
        self.predictor = _byol_mlp(proj_out, pred_hidden, pred_out)
        self.byol_loss = BYOLLoss()
