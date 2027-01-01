"""CMAE: Contrastive Masked AutoEncoders.

Combines MAE-style pixel reconstruction with a SimSiam-/BYOL-style
contrastive loss between two views. The student encodes a masked view; an
EMA target encoder encodes a different (un-masked) view; the loss is
``MAE_recon + lambda * contrastive``.

References:
    Huang et al. "Contrastive Masked Autoencoders are Stronger Vision
    Learners." TPAMI 2023. https://arxiv.org/abs/2207.13532
"""

from typing import Union

import torch
import torch.nn as nn

from stable_pretraining.backbone import TeacherStudentWrapper
from stable_pretraining.methods._base import Method, MethodOutput

from .forward import cmae
from .meta import META

__all__ = ["CMAE", "CMAEOutput"]

#: Kept for backward compatibility: calling the model on tensors returns a
#: :class:`~stable_pretraining.methods.MethodOutput`.
CMAEOutput = MethodOutput


def _projector(in_dim: int, hidden_dim: int, out_dim: int) -> nn.Module:
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.BatchNorm1d(hidden_dim),
        nn.ReLU(inplace=True),
        nn.Linear(hidden_dim, out_dim),
    )


def _predictor(in_dim: int, hidden_dim: int) -> nn.Module:
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.BatchNorm1d(hidden_dim),
        nn.ReLU(inplace=True),
        nn.Linear(hidden_dim, in_dim),
    )


class CMAE(Method):
    """CMAE: MAE pixel loss + EMA contrastive loss :cite:`huang2023contrastive`.

    :param encoder_name: timm ViT name (default ``"vit_small_patch16_224"``).
    :param patch_size: Patch size (default 16).
    :param mask_ratio: Mask ratio (default 0.75, as in MAE).
    :param projector_dim: Contrastive projector hidden/out dim (default 256).
    :param contrast_weight: Weight on the contrastive term (default 1.0).
    :param ema_decay_start: Initial EMA (default 0.99).
    :param ema_decay_end: Final EMA (default 1.0).
    :param image_size: Input size (default 224).
    :param in_channels: Channels (default 3).
    :param pretrained: Load pretrained timm weights.

    Example::

        model = CMAE("vit_small_patch16_224")
        v1 = torch.randn(8, 3, 224, 224)
        v2 = torch.randn(8, 3, 224, 224)

        out = model(v1, v2)  # train mode: runs forward.cmae with stage "fit"
        out.loss.backward()

        model.eval()
        features = model(v1).embedding  # teacher CLS [8, embed_dim]; out.loss is None
    """

    forward_fn = cmae
    meta = META

    def __init__(
        self,
        encoder_name: Union[str, nn.Module] = "vit_small_patch16_224",
        patch_size: int = 16,
        mask_ratio: float = 0.75,
        projector_dim: int = 256,
        contrast_weight: float = 1.0,
        ema_decay_start: float = 0.99,
        ema_decay_end: float = 1.0,
        image_size: int = 224,
        in_channels: int = 3,
        pretrained: bool = False,
    ):
        super().__init__()
        if isinstance(encoder_name, str):
            import timm

            base = timm.create_model(encoder_name, num_classes=0, pretrained=pretrained)
        else:
            base = encoder_name

        with torch.no_grad():
            seq = base.forward_features(
                torch.zeros(1, in_channels, image_size, image_size)
            )
        self.has_cls = (
            hasattr(base, "cls_token")
            and base.cls_token is not None
            and seq.shape[1] > 1
        )
        embed_dim = seq.shape[-1]
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.mask_ratio = mask_ratio
        self.contrast_weight = contrast_weight
        self.image_size = image_size
        self.in_channels = in_channels

        self.backbone = TeacherStudentWrapper(
            base,
            warm_init=True,
            base_ema_coefficient=ema_decay_start,
            final_ema_coefficient=ema_decay_end,
        )
        self.projector = TeacherStudentWrapper(
            _projector(embed_dim, embed_dim, projector_dim),
            warm_init=True,
            base_ema_coefficient=ema_decay_start,
            final_ema_coefficient=ema_decay_end,
        )
        self.predictor = _predictor(projector_dim, projector_dim * 2)

        self.mask_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        self.recon_head = nn.Linear(embed_dim, in_channels * patch_size * patch_size)
