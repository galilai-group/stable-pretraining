"""SimDINOv2 preset: a timm ViT, EMA teacher, cosine heads and the SimDINOv2 loss."""

import math
from typing import Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn

from stable_pretraining.backbone import L2Norm, TeacherStudentWrapper, from_timm
from stable_pretraining.methods._base import Method, MethodOutput, multi_crop

from .forward import _has_cls_token, simdinov2
from .loss import SimDINOv2Loss
from .meta import META

__all__ = ["SimDINOv2", "SimDINOv2Output"]

#: Kept for backward compatibility: calling the model on tensors returns a
#: :class:`~stable_pretraining.methods.MethodOutput`.
SimDINOv2Output = MethodOutput


def _cosine_projector(in_dim: int, dims: Sequence[int]) -> nn.Module:
    """MLP (Linear + GELU per hidden layer, then Linear) ending in L2-norm.

    SimDINOv2 drops the prototype layer that DINOv2 needs for Sinkhorn-Knopp: every
    term in the loss is a cosine similarity, so normalizing here makes the raw dot
    product upstream scores numerically identical. ``dims=(2048, 2048, 256)`` is
    the official 3-layer head with ``remove_last_layer=True``.

    Args:
        in_dim: Backbone embedding dimension.
        dims: Hidden widths followed by the output width.

    Returns:
        nn.Module: The projection head.
    """
    dims = list(dims)
    if not dims:
        raise ValueError("projector_dims must contain at least the output dim")
    layers = []
    prev = in_dim
    for dim in dims[:-1]:
        layers += [nn.Linear(prev, dim), nn.GELU()]
        prev = dim
    layers += [nn.Linear(prev, dims[-1]), L2Norm()]
    return nn.Sequential(*layers)


def _inputs(global_views=None, local_views=None, images=None) -> dict:
    """Pack tensors like :func:`multi_crop`; a lone positional tensor is ``images``."""
    if isinstance(global_views, torch.Tensor) and images is None:
        images, global_views = global_views, None
    return multi_crop(global_views, local_views, images)


class SimDINOv2(Method):
    """SimDINOv2: cosine self-distillation with a coding rate and masked patches :cite:`wu2025simplifying`.

    SimDINOv2 removes DINOv2's prototype heads, softmax, centering, and
    Sinkhorn-Knopp normalization. What replaces them:

    - **Compression**: mean cosine similarity between every student CLS view and
      every teacher CLS view, excluding same-index pairs.
    - **Expansion**: Gaussian coding rate of the student's global-view CLS
      features, from their uncentered Gram matrix. This is what keeps the
      features from collapsing.
    - **Masked patches**: cosine similarity between student and teacher patch
      features at the positions the student had hidden behind ``mask_token``.

    The teacher is an EMA copy of the student that only sees unmasked global
    crops. The student sees the global crops with a mask applied, plus every
    local crop unmasked. Masked positions are drawn per ``(view, sample)`` row by
    :func:`~stable_pretraining.methods.simdinov2.forward._simdinov2_patch_masks`, whose ``True`` means masked.

    :param encoder_name: timm ViT name or a pre-built ``nn.Module``. Multi-crop
        requires a backbone that accepts variable input sizes; timm models
        built by name get ``dynamic_img_size=True``.
    :param projector_dims: Hidden + output widths of the CLS and patch heads
        (each ends in an L2 norm). ``(2048, 2048, 256)`` is the official head.
    :param eps: Coding-rate precision (official 0.05).
    :param coeff: Weight on the compression term (official 1.0).
    :param expa_type: ``1`` computes the coding rate on the average of student
        and teacher global features (official), ``0`` on the student alone.
    :param reduce_cov: Sum the coding-rate covariance across DDP ranks
        (official ``False``: per-rank covariance, scaled by the world size).
    :param cls_loss_weight: Weight on the CLS term (default 1.0).
    :param patch_loss_weight: Weight on the masked-patch term (default 1.0).
    :param mask_ratio_min_max: ``(min, max)`` masked-patch ratio band (official
        ``(0.1, 0.5)``).
    :param mask_sample_probability: Fraction of ``(view, sample)`` rows that
        receive a mask at all. Because the patch loss normalizes by row count,
        this also scales the patch term (official 0.5).
    :param max_num_patches: Cap on one block's area. Defaults to ``n_patches // 2``.
    :param min_num_patches: Lower bound on a block's area (default 4).
    :param min_aspect: Minimum block aspect ratio (default 0.3).
    :param max_aspect: Maximum block aspect ratio. Defaults to ``1 / min_aspect``.
    :param grid_size: Patch grid of the global crops as ``(height, width)``.
        Inferred from a dummy ``patch_embed`` forward at ``image_size`` when
        ``None``.
    :param image_size: Global-crop size used for the grid inference (default 224).
    :param ema_decay_start: Initial EMA coefficient for the backbone and heads
        (default 0.9: official SimDINOv2 config
        ``simdinov2/configs/simdino_config.yaml`` line 77,
        ``teacher.momentum_teacher: 0.9``, RobinWu218/SimDINO@8149fc4e, which
        the upstream README uses for every architecture by changing
        ``student.arch``; paper Table 4 "Init EMA momentum" 0.9).
    :param ema_decay_end: Final EMA coefficient (default 1.0, as in the official
        configs).
    :param encoder_kwargs: Extra kwargs forwarded to ``timm.create_model``.
    :param low_resolution: Adapt the first conv for 32x32 inputs (CNNs only).
    :param pretrained: Load pretrained timm weights.

    Note:
        The CLS and patch heads are separate networks here; the official
        SimDINOv2 config shares one head (``ibot.separate_head: false``).

    Example::

        model = SimDINOv2("vit_small_patch16_224")
        global_views = [torch.randn(8, 3, 224, 224) for _ in range(2)]
        local_views = [torch.randn(8, 3, 96, 96) for _ in range(6)]
        out = model(global_views=global_views, local_views=local_views)
        out.loss.backward()

        # eval: teacher CLS embedding only (out.loss is None)
        model.eval()
        features = model(images=torch.randn(8, 3, 224, 224)).embedding

        # spt.Module / Manager form: a batch of named views plus a stage
        out = model({"global_0": {"image": ...}, ...}, stage="fit")  # dict
    """

    forward_fn = simdinov2
    meta = META
    inputs = _inputs

    def __init__(
        self,
        encoder_name: Union[str, nn.Module] = "vit_small_patch16_224",
        projector_dims: Sequence[int] = (2048, 2048, 256),
        eps: float = 0.05,
        coeff: float = 1.0,
        expa_type: int = 1,
        reduce_cov: bool = False,
        cls_loss_weight: float = 1.0,
        patch_loss_weight: float = 1.0,
        mask_ratio_min_max: Tuple[float, float] = (0.1, 0.5),
        mask_sample_probability: float = 0.5,
        max_num_patches: Optional[int] = None,
        min_num_patches: int = 4,
        min_aspect: float = 0.3,
        max_aspect: Optional[float] = None,
        grid_size: Optional[Tuple[int, int]] = None,
        image_size: int = 224,
        ema_decay_start: float = 0.9,
        ema_decay_end: float = 1.0,
        encoder_kwargs: Optional[dict] = None,
        low_resolution: bool = False,
        pretrained: bool = False,
    ):
        super().__init__()

        if isinstance(encoder_name, str):
            kwargs = dict(encoder_kwargs or {})
            kwargs.setdefault("dynamic_img_size", True)  # multi-crop: 224 + 96 etc.
            base = from_timm(
                encoder_name,
                num_classes=0,
                low_resolution=low_resolution,
                pretrained=pretrained,
                **kwargs,
            )
        else:
            base = encoder_name

        with torch.no_grad():
            seq = base.forward_features(torch.zeros(1, 3, image_size, image_size))
        self._has_cls = _has_cls_token(base) and seq.shape[1] > 1
        self.embed_dim = seq.shape[-1]

        self.backbone = TeacherStudentWrapper(
            base,
            warm_init=True,
            base_ema_coefficient=ema_decay_start,
            final_ema_coefficient=ema_decay_end,
        )
        self.cls_head = TeacherStudentWrapper(
            _cosine_projector(self.embed_dim, projector_dims),
            warm_init=True,
            base_ema_coefficient=ema_decay_start,
            final_ema_coefficient=ema_decay_end,
        )
        self.patch_head = TeacherStudentWrapper(
            _cosine_projector(self.embed_dim, projector_dims),
            warm_init=True,
            base_ema_coefficient=ema_decay_start,
            final_ema_coefficient=ema_decay_end,
        )

        self.mask_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)

        self.simdinov2_loss = SimDINOv2Loss(
            eps=eps,
            coeff=coeff,
            expa_type=expa_type,
            reduce_cov=reduce_cov,
            cls_loss_weight=cls_loss_weight,
            patch_loss_weight=patch_loss_weight,
        )

        self.mask_ratio_min_max = mask_ratio_min_max
        self.mask_sample_probability = mask_sample_probability
        self.max_num_patches = max_num_patches
        self.min_num_patches = min_num_patches
        self.min_aspect = min_aspect
        self.max_aspect = max_aspect

        # One grid for the whole run: masks are drawn for the global crops only,
        # and they all share one resolution.
        self.grid_size = grid_size or self._infer_grid(base, image_size)

    @staticmethod
    def _infer_grid(base: nn.Module, image_size: int) -> Tuple[int, int]:
        """Read the patch grid off a dummy ``patch_embed`` forward.

        Args:
            base: The timm backbone.
            image_size: Spatial size to probe at.

        Returns:
            Tuple of ``(grid_height, grid_width)``.

        Raises:
            ValueError: If a flat patch sequence is not a square grid.
        """
        with torch.no_grad():
            pe = base.patch_embed(torch.zeros(1, 3, image_size, image_size))
        # ``dynamic_img_size=True`` returns [B, H', W', D];
        # flat models return [B, N, D].
        if pe.ndim == 4:
            return pe.shape[1], pe.shape[2]
        n = pe.shape[1]
        side = math.isqrt(n)
        if side * side != n:
            raise ValueError(
                f"cannot infer a square patch grid from {n} patches; "
                f"pass grid_size=(height, width) explicitly"
            )
        return side, side
