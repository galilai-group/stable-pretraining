"""DINO: Self-distillation with no labels.

Self-supervised learning by distilling a teacher (EMA of student) into a
student that processes a richer view of the data (multi-crop). The student
matches the teacher's softmaxed prototype assignments via cross-entropy.

References:
    Caron et al. "Emerging Properties in Self-Supervised Vision Transformers."
    ICCV 2021. https://arxiv.org/abs/2104.14294
"""

from typing import Optional, Union

import torch
import torch.nn as nn

from stable_pretraining.backbone import L2Norm, TeacherStudentWrapper
from stable_pretraining.losses import DINOv1Loss
from stable_pretraining.methods._base import Method, MethodOutput, multi_crop

from .forward import dino
from .meta import META

__all__ = ["DINO", "DINOOutput"]

#: Kept for backward compatibility: calling the model on tensors returns a
#: :class:`~stable_pretraining.methods.MethodOutput`.
DINOOutput = MethodOutput


def _build_dino_projector(
    in_dim: int, hidden_dim: int, bottleneck_dim: int, n_prototypes: int
) -> nn.Module:
    """Standard DINO projector: 3-layer MLP + L2 norm + linear prototypes.

    The prototypes layer is bias-free; weight-norm is applied via the L2Norm
    on the bottleneck (the original DINO uses ``nn.utils.weight_norm`` on the
    prototypes Linear instead — equivalent up to a learnable scale that is
    typically frozen).
    """
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.GELU(),
        nn.Linear(hidden_dim, hidden_dim),
        nn.GELU(),
        nn.Linear(hidden_dim, bottleneck_dim),
        L2Norm(),
        nn.Linear(bottleneck_dim, n_prototypes, bias=False),
    )


def _to_cls(features: torch.Tensor) -> torch.Tensor:
    """Reduce backbone output to a [B, D] CLS-like representation.

    timm ViTs with ``num_classes=0`` already pool to ``[B, D]`` (default
    is class-token pooling). For backbones that return a sequence
    ``[B, N, D]``, take the first token.
    """
    if features.ndim == 2:
        return features
    if features.ndim == 3:
        return features[:, 0]
    raise ValueError(f"Unexpected backbone output shape {tuple(features.shape)}")


class DINO(Method):
    """DINO self-distillation with multi-crop and an EMA teacher :cite:`caron2021emerging`.

    Architecture:
        - **Backbone** (student) wrapped in :class:`TeacherStudentWrapper`
          (teacher is an EMA copy).
        - **Projector** (student) wrapped in :class:`TeacherStudentWrapper`:
          3-layer MLP -> L2-norm -> linear prototypes (default 65k).
        - **Loss**: :class:`DINOv1Loss` with classical centering.

    The teacher only sees global crops; the student sees both global and
    local crops. Loss is the average pairwise cross-entropy between every
    student view and every teacher view (excluding same-view pairs handled
    inside :class:`DINOv1Loss`).

    :param encoder_name: timm model name (default ``"vit_small_patch16_224"``)
        or pre-built ``nn.Module``. For multi-crop, the backbone must accept
        variable input sizes; pass ``dynamic_img_size=True`` via ``encoder_kwargs``
        for timm ViTs.
    :param projector_hidden_dim: Hidden dim of the 3-layer MLP (default 2048).
    :param projector_bottleneck_dim: Bottleneck dim before prototypes (default 256).
    :param n_prototypes: Number of prototypes / output dim (default 65536).
    :param temperature_student: Student softmax temperature (default 0.1).
    :param temperature_teacher_warmup: Teacher temp at start (default 0.04).
    :param temperature_teacher: Teacher temp after warmup (default 0.07).
    :param warmup_epochs_temperature_teacher: Linear warmup epochs (default 30).
    :param center_momentum: EMA momentum for the teacher centering (default 0.9).
    :param ema_decay_start: Initial backbone/projector EMA (default 0.996).
    :param ema_decay_end: Final EMA (default 1.0).
    :param encoder_kwargs: Extra kwargs forwarded to ``timm.create_model``.
    :param pretrained: Load pretrained timm weights for the encoder.

    Example::

        model = DINO("vit_small_patch16_224", encoder_kwargs={"dynamic_img_size": True})

        global_views = [torch.randn(8, 3, 224, 224), torch.randn(8, 3, 224, 224)]
        local_views = [torch.randn(8, 3, 96, 96) for _ in range(6)]

        out = model(global_views=global_views, local_views=local_views)
        out.loss.backward()  # train mode: runs forward.dino with stage "fit"

        # eval: teacher CLS embedding only (out.loss is None)
        model.eval()
        features = model(images=torch.randn(8, 3, 224, 224)).embedding
    """

    forward_fn = dino
    meta = META
    inputs = multi_crop

    def __init__(
        self,
        encoder_name: Union[str, nn.Module] = "vit_small_patch16_224",
        projector_hidden_dim: int = 2048,
        projector_bottleneck_dim: int = 256,
        n_prototypes: int = 65536,
        temperature_student: float = 0.1,
        temperature_teacher_warmup: float = 0.04,
        temperature_teacher: float = 0.07,
        warmup_epochs_temperature_teacher: int = 30,
        center_momentum: float = 0.9,
        ema_decay_start: float = 0.996,
        ema_decay_end: float = 1.0,
        encoder_kwargs: Optional[dict] = None,
        pretrained: bool = False,
    ):
        super().__init__()

        if isinstance(encoder_name, str):
            import timm

            kw = dict(num_classes=0, pretrained=pretrained)
            kw.update(encoder_kwargs or {})
            base_backbone = timm.create_model(encoder_name, **kw)
        else:
            base_backbone = encoder_name

        with torch.no_grad():
            embed_dim = _to_cls(base_backbone(torch.zeros(1, 3, 224, 224))).shape[-1]
        self.embed_dim = embed_dim
        self.n_prototypes = n_prototypes

        self.backbone = TeacherStudentWrapper(
            base_backbone,
            warm_init=True,
            base_ema_coefficient=ema_decay_start,
            final_ema_coefficient=ema_decay_end,
        )
        self.projector = TeacherStudentWrapper(
            _build_dino_projector(
                embed_dim, projector_hidden_dim, projector_bottleneck_dim, n_prototypes
            ),
            warm_init=True,
            base_ema_coefficient=ema_decay_start,
            final_ema_coefficient=ema_decay_end,
        )

        self.dino_loss = DINOv1Loss(
            temperature_student=temperature_student,
            center_momentum=center_momentum,
        )
        # Attribute names read by :func:`~stable_pretraining.forward.dino`.
        self.warmup_temperature_teacher = temperature_teacher_warmup
        self.temperature_teacher = temperature_teacher
        self.warmup_epochs_temperature_teacher = warmup_epochs_temperature_teacher
        # timm ViTs resize their position embeddings themselves
        # (``dynamic_img_size=True``) and reject this HuggingFace argument.
        self.interpolate_pos_encoding = False

    @property
    def temperature_teacher_warmup(self) -> float:
        """Starting teacher temperature (alias of ``warmup_temperature_teacher``).

        Kept so code written for the earlier attribute name keeps working;
        :func:`~stable_pretraining.forward.dino` reads ``warmup_temperature_teacher``.
        """
        return self.warmup_temperature_teacher

    @temperature_teacher_warmup.setter
    def temperature_teacher_warmup(self, value: float) -> None:
        self.warmup_temperature_teacher = value

    def __setstate__(self, state: dict) -> None:
        # Models pickled before the method-folder reorganisation stored the
        # warmup temperature as ``temperature_teacher_warmup`` and had no
        # ``interpolate_pos_encoding`` attribute.
        state = dict(state)
        if "warmup_temperature_teacher" not in state:
            state["warmup_temperature_teacher"] = state.pop(
                "temperature_teacher_warmup", 0.04
            )
        state.setdefault("interpolate_pos_encoding", False)
        super().__setstate__(state)
