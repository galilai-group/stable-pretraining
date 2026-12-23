"""DINOv3: DINOv2 + register tokens + KoLeo regularisation.

Inherits the DINOv2 multi-task self-distillation (CLS + iBOT patch loss
with Sinkhorn-Knopp normalisation) and adds:
- **Register tokens**: extra learnable tokens prepended to the sequence,
  introduced by Darcet et al. 2024 to absorb high-norm artefacts in ViTs.
- **KoLeo regularisation**: encourages student CLS embeddings to be
  uniformly spread over the unit sphere by penalising the distance to
  their nearest neighbour in the batch.

References:
    Siméoni et al. "DINOv3." arXiv 2025.
    Darcet et al. "Vision Transformers Need Registers." ICLR 2024.
"""

from typing import Union

import torch
import torch.nn as nn

from stable_pretraining.backbone import L2Norm, TeacherStudentWrapper
from stable_pretraining.losses import DINOv2Loss
from stable_pretraining.methods._base import Method, MethodOutput, multi_crop

from .forward import dinov3
from .meta import META

__all__ = ["DINOv3", "DINOv3Output"]

#: Kept for backward compatibility: calling the model on tensors returns a
#: :class:`~stable_pretraining.methods.MethodOutput`.
DINOv3Output = MethodOutput


def _ibot_head(
    in_dim: int, hidden_dim: int, bottleneck_dim: int, n_prototypes: int
) -> nn.Module:
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.GELU(),
        nn.Linear(hidden_dim, hidden_dim),
        nn.GELU(),
        nn.Linear(hidden_dim, bottleneck_dim),
        L2Norm(),
        nn.Linear(bottleneck_dim, n_prototypes, bias=False),
    )


class DINOv3(Method):
    """DINOv3: DINOv2 with register tokens + KoLeo :cite:`simeoni2025dinov3`.

    :param encoder_name: timm ViT name. Register tokens are added on top of
        the timm model via a ``Parameter``.
    :param n_register_tokens: Number of register tokens (default 4).
    :param koleo_weight: Weight on the KoLeo penalty (default 0.1).
    :param projector_hidden_dim: Hidden dim for both heads (default 2048).
    :param projector_bottleneck_dim: Bottleneck dim (default 256).
    :param n_cls_prototypes: CLS prototypes (default 65536).
    :param n_patch_prototypes: Patch prototypes (default 8192).
    :param mask_ratio: Patch mask ratio for the student (default 0.3).
    :param patch_loss_weight: Weight on the patch loss term (default 1.0).
    :param temperature_student: Student softmax temperature (default 0.1).
    :param temperature_teacher: Teacher softmax temperature (default 0.07).
    :param ema_decay_start: Initial EMA (default 0.996).
    :param ema_decay_end: Final EMA (default 1.0).
    :param image_size: Input size (default 224).
    :param pretrained: Load pretrained timm weights.

    Example::

        model = DINOv3("vit_small_patch16_224")
        global_views = [torch.randn(8, 3, 224, 224) for _ in range(2)]
        local_views = [torch.randn(8, 3, 96, 96) for _ in range(6)]
        out = model(global_views=global_views, local_views=local_views)
        out.loss.backward()  # train mode: runs forward.dinov3 with stage "fit"

        # eval: teacher CLS embedding only (out.loss is None)
        model.eval()
        features = model(images=torch.randn(8, 3, 224, 224)).embedding
    """

    forward_fn = dinov3
    meta = META
    inputs = multi_crop

    def __init__(
        self,
        encoder_name: Union[str, nn.Module] = "vit_small_patch16_224",
        n_register_tokens: int = 4,
        koleo_weight: float = 0.1,
        projector_hidden_dim: int = 2048,
        projector_bottleneck_dim: int = 256,
        n_cls_prototypes: int = 65536,
        n_patch_prototypes: int = 8192,
        mask_ratio: float = 0.3,
        patch_loss_weight: float = 1.0,
        temperature_student: float = 0.1,
        temperature_teacher: float = 0.07,
        ema_decay_start: float = 0.996,
        ema_decay_end: float = 1.0,
        image_size: int = 224,
        pretrained: bool = False,
    ):
        super().__init__()
        if isinstance(encoder_name, str):
            import timm

            base = timm.create_model(
                encoder_name,
                num_classes=0,
                pretrained=pretrained,
                dynamic_img_size=True,  # support multi-crop (224 + 96 etc.)
            )
        else:
            base = encoder_name

        with torch.no_grad():
            seq = base.forward_features(torch.zeros(1, 3, image_size, image_size))
        self._has_cls = (
            hasattr(base, "cls_token")
            and base.cls_token is not None
            and seq.shape[1] > 1
        )
        if not self._has_cls:
            raise ValueError("DINOv3 requires a CLS-token ViT")
        embed_dim = seq.shape[-1]
        self.embed_dim = embed_dim
        self.n_register_tokens = n_register_tokens
        self.koleo_weight = koleo_weight
        self.mask_ratio = mask_ratio
        self.patch_loss_weight = patch_loss_weight
        self.temperature_teacher = temperature_teacher
        self.image_size = image_size

        # Register tokens (shared between teacher and student via deepcopy).
        register_tokens = nn.Parameter(torch.zeros(1, n_register_tokens, embed_dim))
        nn.init.trunc_normal_(register_tokens, std=0.02)
        base.register_tokens = (
            register_tokens  # attach to the timm module so EMA copies it
        )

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
        self.dinov2_loss = DINOv2Loss(student_temp=temperature_student)
