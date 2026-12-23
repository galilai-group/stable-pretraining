"""MSN: Masked Siamese Networks.

DINO-style prototype matching where the student sees a *randomly-masked*
view of the image and the teacher sees the unmasked view. Uses
Sinkhorn-Knopp on the teacher's soft assignments to enforce a balanced
prototype distribution; also adds a mean-entropy regulariser to prevent
trivial solutions.

References:
    Assran et al. "Masked Siamese Networks for Label-Efficient Learning."
    ECCV 2022. https://arxiv.org/abs/2204.07141
"""

from typing import Union

import torch
import torch.nn as nn

from stable_pretraining.backbone import L2Norm, TeacherStudentWrapper
from stable_pretraining.methods._base import Method, MethodOutput

from .forward import msn
from .meta import META

__all__ = ["MSN", "MSNOutput"]

#: Kept for backward compatibility: calling the model on tensors returns a
#: :class:`~stable_pretraining.methods.MethodOutput`.
MSNOutput = MethodOutput


def _msn_head(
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


def _inputs(view1=None, view2=None, images=None) -> dict:
    """Pack ``(view1, view2)`` for training, or ``images`` / a lone ``view1``."""
    if images is not None or (view1 is not None and view2 is None):
        return {"image": images if images is not None else view1}
    if view1 is None or view2 is None:
        raise ValueError("MSN.forward needs view1 and view2 (or images for eval)")
    return {"views": [{"image": view1}, {"image": view2}]}


class MSN(Method):
    """MSN: masked siamese DINO-style SSL :cite:`assran2022masked`.

    :param encoder_name: timm ViT name (default ``"vit_small_patch16_224"``).
    :param projector_hidden_dim: Hidden dim (default 2048).
    :param projector_bottleneck_dim: Bottleneck dim (default 256).
    :param n_prototypes: Prototype count (default 1024).
    :param mask_ratio: Patch mask ratio for the *student* (default 0.6).
    :param temperature_student: Student softmax temperature (default 0.1).
    :param temperature_teacher: Teacher softmax temperature (default 0.025).
    :param me_max_weight: Mean-entropy maximisation weight (default 1.0).
    :param ema_decay_start: Initial backbone/head EMA (default 0.996).
    :param ema_decay_end: Final EMA (default 1.0).
    :param image_size: Input size (default 224).
    :param pretrained: Load pretrained timm weights.

    Example::

        model = MSN("vit_small_patch16_224")
        v1 = torch.randn(8, 3, 224, 224)  # student view (masked)
        v2 = torch.randn(8, 3, 224, 224)  # teacher view (unmasked)
        out = model(v1, v2)  # train mode: runs forward.msn with stage "fit"
        out.loss.backward()

        # eval: teacher CLS embedding only (out.loss is None)
        model.eval()
        features = model(images=v1).embedding
    """

    forward_fn = msn
    meta = META
    inputs = _inputs

    def __init__(
        self,
        encoder_name: Union[str, nn.Module] = "vit_small_patch16_224",
        projector_hidden_dim: int = 2048,
        projector_bottleneck_dim: int = 256,
        n_prototypes: int = 1024,
        mask_ratio: float = 0.6,
        temperature_student: float = 0.1,
        temperature_teacher: float = 0.025,
        me_max_weight: float = 1.0,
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
            seq = base.forward_features(torch.zeros(1, 3, image_size, image_size))
        self._has_cls = (
            hasattr(base, "cls_token")
            and base.cls_token is not None
            and seq.shape[1] > 1
        )
        embed_dim = seq.shape[-1]
        self.embed_dim = embed_dim
        self.mask_ratio = mask_ratio
        self.temperature_student = temperature_student
        self.temperature_teacher = temperature_teacher
        self.me_max_weight = me_max_weight
        self.image_size = image_size

        self.backbone = TeacherStudentWrapper(
            base,
            warm_init=True,
            base_ema_coefficient=ema_decay_start,
            final_ema_coefficient=ema_decay_end,
        )
        self.projector = TeacherStudentWrapper(
            _msn_head(
                embed_dim, projector_hidden_dim, projector_bottleneck_dim, n_prototypes
            ),
            warm_init=True,
            base_ema_coefficient=ema_decay_start,
            final_ema_coefficient=ema_decay_end,
        )

        self.mask_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)
