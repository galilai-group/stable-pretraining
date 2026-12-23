"""iBOT: Image BERT pre-training with Online Tokenizer.

Combines DINO's CLS-token self-distillation with a per-patch masked
self-distillation: the teacher sees the unmasked image and produces patch
prototype logits; the student sees the masked image, and on masked
positions has to match the teacher's prototype distribution.

References:
    Zhou et al. "iBOT: Image BERT Pre-Training with Online Tokenizer."
    ICLR 2022. https://arxiv.org/abs/2111.07832
"""

from typing import Union

import torch
import torch.nn as nn

from stable_pretraining.backbone import L2Norm, TeacherStudentWrapper
from stable_pretraining.losses import DINOv1Loss, iBOTPatchLoss
from stable_pretraining.methods._base import Method, MethodOutput, multi_crop

from .forward import ibot
from .meta import META

__all__ = ["iBOT", "iBOTOutput"]

#: Kept for backward compatibility: calling the model on tensors returns a
#: :class:`~stable_pretraining.methods.MethodOutput`.
iBOTOutput = MethodOutput


def _ibot_head(
    in_dim: int, hidden_dim: int, bottleneck_dim: int, n_prototypes: int
) -> nn.Module:
    """Shared head for both CLS and patch prototypes."""
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.GELU(),
        nn.Linear(hidden_dim, hidden_dim),
        nn.GELU(),
        nn.Linear(hidden_dim, bottleneck_dim),
        L2Norm(),
        nn.Linear(bottleneck_dim, n_prototypes, bias=False),
    )


def _inputs(global_views=None, images=None) -> dict:
    """Pack global views (training) or images (evaluation); iBOT has no local crops."""
    return multi_crop(global_views=global_views, images=images)


class iBOT(Method):
    """iBOT: DINO on CLS + masked patch self-distillation :cite:`zhou2022ibot`.

    Architecture:
        - Backbone wrapped with EMA teacher (timm ViT with ``forward_features``).
        - Two prototype heads: CLS head and patch head, both wrapped with EMA.
        - Loss: DINOv1 on CLS + iBOT patch loss on masked patch positions.

    :param encoder_name: timm ViT name (default ``"vit_small_patch16_224"``).
    :param projector_hidden_dim: Hidden dim for both heads (default 2048).
    :param projector_bottleneck_dim: Bottleneck dim before prototypes (default 256).
    :param n_cls_prototypes: Number of CLS prototypes (default 65536).
    :param n_patch_prototypes: Number of patch prototypes (default 8192).
    :param mask_ratio: Patch masking ratio for the student (default 0.3).
    :param patch_loss_weight: Weight on the patch loss term (default 1.0).
    :param temperature_student: Student softmax temperature (default 0.1).
    :param temperature_teacher_warmup: Teacher temperature at start (default 0.04).
    :param temperature_teacher: Teacher temperature after warmup (default 0.07).
    :param warmup_epochs_temperature_teacher: Warmup length (default 30).
    :param ema_decay_start: Initial backbone/head EMA (default 0.996).
    :param ema_decay_end: Final EMA (default 1.0).
    :param image_size: Input size (default 224).
    :param pretrained: Load pretrained timm weights.

    Example::

        model = iBOT("vit_small_patch16_224")
        global_views = [torch.randn(8, 3, 224, 224) for _ in range(2)]
        out = model(global_views=global_views)  # train mode: forward.ibot, "fit"
        out.loss.backward()

        # eval: teacher CLS embedding only (out.loss is None)
        model.eval()
        features = model(images=torch.randn(8, 3, 224, 224)).embedding
    """

    forward_fn = ibot
    meta = META
    inputs = _inputs

    def __init__(
        self,
        encoder_name: Union[str, nn.Module] = "vit_small_patch16_224",
        projector_hidden_dim: int = 2048,
        projector_bottleneck_dim: int = 256,
        n_cls_prototypes: int = 65536,
        n_patch_prototypes: int = 8192,
        mask_ratio: float = 0.3,
        patch_loss_weight: float = 1.0,
        temperature_student: float = 0.1,
        temperature_teacher_warmup: float = 0.04,
        temperature_teacher: float = 0.07,
        warmup_epochs_temperature_teacher: int = 30,
        ema_decay_start: float = 0.996,
        ema_decay_end: float = 1.0,
        image_size: int = 224,
        pretrained: bool = False,
    ):
        super().__init__()

        if isinstance(encoder_name, str):
            import timm

            base = timm.create_model(encoder_name, num_classes=0, pretrained=pretrained)
        else:
            base = encoder_name

        with torch.no_grad():
            dummy = torch.zeros(1, 3, image_size, image_size)
            seq = base.forward_features(dummy)
        self._has_cls = (
            hasattr(base, "cls_token")
            and base.cls_token is not None
            and seq.shape[1] > 1
        )
        embed_dim = seq.shape[-1]
        self.embed_dim = embed_dim
        self.mask_ratio = mask_ratio
        self.patch_loss_weight = patch_loss_weight
        self.image_size = image_size

        self.backbone = TeacherStudentWrapper(
            base,
            warm_init=True,
            base_ema_coefficient=ema_decay_start,
            final_ema_coefficient=ema_decay_end,
        )
        self.cls_head = TeacherStudentWrapper(
            _ibot_head(
                embed_dim,
                projector_hidden_dim,
                projector_bottleneck_dim,
                n_cls_prototypes,
            ),
            warm_init=True,
            base_ema_coefficient=ema_decay_start,
            final_ema_coefficient=ema_decay_end,
        )
        self.patch_head = TeacherStudentWrapper(
            _ibot_head(
                embed_dim,
                projector_hidden_dim,
                projector_bottleneck_dim,
                n_patch_prototypes,
            ),
            warm_init=True,
            base_ema_coefficient=ema_decay_start,
            final_ema_coefficient=ema_decay_end,
        )

        self.mask_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)

        self.dino_loss = DINOv1Loss(temperature_student=temperature_student)
        self.ibot_patch_loss = iBOTPatchLoss(student_temp=temperature_student)
        self.temperature_teacher_warmup = temperature_teacher_warmup
        self.temperature_teacher = temperature_teacher
        self.warmup_epochs_temperature_teacher = warmup_epochs_temperature_teacher
