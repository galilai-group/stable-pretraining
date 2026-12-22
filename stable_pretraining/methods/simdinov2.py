"""SimDINOv2 method: the training step, the method class, and its patch masking.

SimDINOv2 pairs DINOv2's CLS-token self-distillation with iBOT-style masked-patch
prediction. The patch term hides a set of patches from the student, and the
masking helpers below decide *which* patches those are.

**Polarity.** ``True`` means the patch is **masked out** (hidden from the
student). This is the opposite of the ``1 = in block = visible`` convention used
by :func:`stable_pretraining.data.masking.multi_block_mask`, which serves SALT
and the masking transforms in ``stable_pretraining.data.transforms``. The two
must never be interchanged;
the polarity here is fixed by :class:`~stable_pretraining.losses.SimDINOv2Loss`,
which expects a mask of hidden positions.

These helpers port the official ``simdinov2`` masking, whose reference
implementation lives in ``simdinov2/data/masking.py`` (``MaskingGenerator`` for
one mask, plus the collate function that assigns masks across a batch). Only the
batched form is kept here, because only the batched form has the seams the
method needs: one shared RNG pool, per-row ratios fixed up front by the
stratification ladder, and integer bitmasks rather than ``[h, w]`` tensors.

The helpers are private to the method. Other methods in this codebase keep their
own masking inline -- see the ``_random_mask`` helpers in ``ibot``, ``dinov2``,
and ``msn`` -- and none of them share an implementation, so this stays local
until a second method actually needs it.
"""

import math
from dataclasses import dataclass
from typing import Any, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
from transformers.utils import ModelOutput

from stable_pretraining import Module
from stable_pretraining.backbone import L2Norm, TeacherStudentWrapper, from_timm
from stable_pretraining.losses import SimDINOv2Loss


class _UniformPool:
    """Replenishable stream of floats drawn from one ``torch.Generator``.

    Drawing the whole batch's randomness up front is what keeps mask generation
    off the critical path: the block-placement loop is inherently sequential per
    row, but every random decision it makes can be vectorized in a single call.
    Measured on a 14x14 grid, drawing per-decision costs ~55 ms per step for 256
    rows versus ~25 ms for this pooled form.
    """

    def __init__(self, generator: torch.Generator | None, size: int):
        self.generator = generator
        self.values = self._draw(size)

    def _draw(self, size: int) -> list[float]:
        return torch.rand(size, generator=self.generator).tolist()

    def next(self) -> float:
        if not self.values:
            # Refill unconditionally rather than imposing a draw budget. The
            # placement loop is bounded by construction -- it stops after a
            # round of ten attempts places nothing, and otherwise raises
            # ``count`` by at least one per round -- so refilling cannot spin
            # forever, and a cap would only add failures upstream never has.
            self.values = self._draw(1024)
        return self.values.pop()


def _place_blocks(
    height: int,
    width: int,
    target: int,
    min_num_patches: int,
    max_num_patches: int,
    log_aspect_ratio: tuple[float, float],
    pool: _UniformPool,
) -> int:
    """Accumulate rectangular blocks into a Python-int bitmask.

    Faithful to ``simdinov2/data/masking.py``: each attempt draws a target area
    and an aspect ratio, converts them to a ``(h, w)`` block that must fit with a
    strict inequality on both axes, and is accepted only when it covers at least
    one previously-unmasked cell without exceeding the remaining budget. Ten
    attempts are made per block, and the first accepted block ends them.

    Args:
        height: Grid height in patches.
        width: Grid width in patches.
        target: Desired number of masked cells; ``0`` gives an empty mask.
        min_num_patches: Lower bound of a block's target area.
        max_num_patches: Upper bound of a block's target area.
        log_aspect_ratio: Natural-log aspect ratio bounds, sampled uniformly.
        pool: Source of uniform ``[0, 1)`` floats.

    Returns:
        int: Bitmask over ``height * width`` cells, bit ``i * width + j`` set when
        cell ``(i, j)`` is masked.
    """
    lo, hi = log_aspect_ratio
    bits = 0
    count = 0

    while count < target:
        budget = min(target - count, max_num_patches)
        delta = 0
        for _ in range(10):
            area = pool.next() * (budget - min_num_patches) + min_num_patches
            aspect_ratio = math.exp(pool.next() * (hi - lo) + lo)
            h = int(round(math.sqrt(area * aspect_ratio)))
            w = int(round(math.sqrt(area / aspect_ratio)))

            if w < width and h < height:
                top = int(pool.next() * (height - h + 1))
                left = int(pool.next() * (width - w + 1))
                row_bits = ((1 << w) - 1) << left
                block = 0
                for row in range(h):
                    block |= row_bits << ((top + row) * width)

                fresh = (~bits) & block
                n_fresh = fresh.bit_count()
                if 0 < n_fresh <= budget:
                    bits |= fresh
                    delta = n_fresh
            if delta > 0:
                break

        if delta == 0:
            break
        count += delta

    assert bits < 1 << (height * width), "bitmask overflowed the grid"
    return bits


def _unpack_masks(rows: list[int], n_patches: int) -> torch.Tensor:
    """Unpack row bitmasks into a ``[len(rows), n_patches]`` bool tensor.

    Single source of truth for the bit layout: cell ``c = row * width + col``
    lives at bit ``c``, so unpack through here rather than re-deriving the
    index arithmetic. Each int is written little-endian and unpacked LSB-first
    within every byte, matching ``(bits >> c) & 1``.
    """
    n_bytes = (n_patches + 7) // 8
    buf = bytearray(b"".join(row.to_bytes(n_bytes, "little") for row in rows))
    packed = torch.frombuffer(buf, dtype=torch.uint8).view(len(rows), n_bytes)
    shifts = torch.arange(8, dtype=torch.uint8)
    bits = (packed.unsqueeze(-1) >> shifts) & 1
    return bits.reshape(len(rows), n_bytes * 8)[:, :n_patches].bool()


def _log_aspect_bounds(
    min_aspect: float, max_aspect: float | None
) -> Tuple[float, float]:
    if min_aspect <= 0:
        raise ValueError(f"min_aspect must be positive, got {min_aspect}")
    if max_aspect is None:
        max_aspect = 1 / min_aspect
    if max_aspect <= 0:
        raise ValueError(f"max_aspect must be positive, got {max_aspect}")
    if max_aspect < min_aspect:
        raise ValueError(
            f"max_aspect ({max_aspect}) must be >= min_aspect ({min_aspect})"
        )
    return math.log(min_aspect), math.log(max_aspect)


def _simdinov2_patch_masks(
    n_rows: int,
    n_patches: int,
    grid_size: tuple[int, int],
    mask_ratio_min_max: tuple[float, float] = (0.1, 0.5),
    mask_sample_probability: float = 0.5,
    max_num_patches: int | None = None,
    min_num_patches: int = 4,
    min_aspect: float = 0.3,
    max_aspect: float | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Assign per-row block masks the way SimDINOv2's collate function does.

    Each row is one ``(view, sample)`` pair. Only ``int(n_rows *
    mask_sample_probability)`` rows receive a mask, their target ratios are
    **stratified** across ``mask_ratio_min_max`` so no two rows draw from the
    same band, the remaining rows get empty masks, and finally all rows are
    permuted -- so masked rows are scattered across views rather than
    front-loaded.

    Args:
        n_rows: Number of ``(view, sample)`` rows. Upstream uses
            ``n_global_crops * batch_size``, pooling every view together.
        n_patches: Patches per row, i.e. ``grid_h * grid_w``.
        grid_size: Patch grid as ``(height, width)``.
        mask_ratio_min_max: ``(min, max)`` masked-patch ratio band. Default is
            ``(0.1, 0.5)``, the official value.
        mask_sample_probability: Fraction of rows that receive a mask. Default is
            0.5, the official value.
        max_num_patches: Cap on a single block's area. Defaults to
            ``n_patches // 2``.
        min_num_patches: Lower bound of a block's target area. Default is 4.
        min_aspect: Minimum block aspect ratio. Default is 0.3.
        max_aspect: Maximum block aspect ratio. Defaults to ``1 / min_aspect``.
        generator: Optional ``torch.Generator`` for reproducible masks.

    Returns:
        torch.Tensor: ``[n_rows, n_patches]`` bool tensor, ``True`` where masked.
        Rows are ordered row-major over ``(view, sample)`` to match the
        ``flatten(0, 1)`` feature layout
        :class:`~stable_pretraining.losses.SimDINOv2Loss` expects.

    Raises:
        ValueError: If the row count, grid or ratio/probability arguments are
            inconsistent.

    Example:
        >>> masks = _simdinov2_patch_masks(n_rows=16, n_patches=196, grid_size=(14, 14))
        >>> masks.shape
        torch.Size([16, 196])
        >>> masks.dtype == torch.bool
        True
        >>> int(masks.any(dim=1).sum()) <= 8
        True
    """
    if n_rows < 1:
        raise ValueError(f"n_rows must be >= 1, got {n_rows}")
    if grid_size[0] * grid_size[1] != n_patches:
        raise ValueError(
            f"grid_size {grid_size} has {grid_size[0] * grid_size[1]} cells but "
            f"n_patches={n_patches}"
        )
    ratio_min, ratio_max = mask_ratio_min_max
    if not 0 < ratio_min <= ratio_max <= 1:
        raise ValueError(
            "mask_ratio_min_max must satisfy 0 < min <= max <= 1, "
            f"got {mask_ratio_min_max}"
        )
    if not 0.0 <= mask_sample_probability <= 1.0:
        raise ValueError(
            f"mask_sample_probability must be in [0, 1], got {mask_sample_probability}"
        )
    if min_num_patches < 1:
        raise ValueError(f"min_num_patches must be >= 1, got {min_num_patches}")
    if max_num_patches is None:
        max_num_patches = n_patches // 2
    if max_num_patches < 1:
        raise ValueError(f"max_num_patches must be >= 1, got {max_num_patches}")
    aspect_bounds = _log_aspect_bounds(min_aspect, max_aspect)

    n_masked_rows = int(n_rows * mask_sample_probability)
    # One shared pool for the whole batch; placement stays sequential per row
    # because each block depends on what previous blocks already covered.
    pool = _UniformPool(generator, max(64, n_rows * 16))

    # Stratify so every masked row draws its ratio from its own sub-band.
    bands = torch.linspace(ratio_min, ratio_max, n_masked_rows + 1).tolist()
    rows = []
    for index in range(n_rows):
        if index < n_masked_rows:
            low, high = bands[index], bands[index + 1]
            target = int(n_patches * (pool.next() * (high - low) + low))
        else:
            target = 0
        rows.append(
            _place_blocks(
                grid_size[0],
                grid_size[1],
                target,
                min_num_patches,
                max_num_patches,
                aspect_bounds,
                pool,
            )
        )

    # Upstream shuffles the mask list before stacking, which is the same as
    # stacking then permuting: it decides *which* rows get masked, not what
    # shape those masks have.
    order = torch.randperm(n_rows, generator=generator).tolist()
    return _unpack_masks([rows[i] for i in order], n_patches)


@dataclass
class SimDINOv2Output(ModelOutput):
    """Output of :class:`SimDINOv2` called on image tensors.

    :ivar loss: Total SimDINOv2 loss (0 in eval mode).
    :ivar embedding: Detached teacher backbone CLS features, ``[n_global * B, D]``
        in training and ``[B, D]`` in eval mode.
    :ivar projection: Student CLS head outputs ``[(n_global + n_local) * B, P]``,
        global views first (None in eval mode).
    :ivar loss_cls: Detached CLS term (compression + expansion).
    :ivar loss_patch: Detached masked-patch term.
    :ivar comp_loss: Detached compression (mean cosine) term.
    :ivar expa_loss: Detached coding-rate expansion term.
    :ivar global_comp_loss: Detached diagnostic, as in the official code.
    """

    loss: torch.Tensor = None
    embedding: torch.Tensor = None
    projection: Optional[torch.Tensor] = None
    loss_cls: Optional[torch.Tensor] = None
    loss_patch: Optional[torch.Tensor] = None
    comp_loss: Optional[torch.Tensor] = None
    expa_loss: Optional[torch.Tensor] = None
    global_comp_loss: Optional[torch.Tensor] = None


def _split_cls_patches(
    features: torch.Tensor, has_cls: bool, n_prefix: Optional[int] = None
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Split a token sequence into ``(cls, patches)``.

    Args:
        features: Backbone tokens ``[B, T, D]``, or ``[B, D]`` when the backbone
            already pools.
        has_cls: Whether the sequence carries a CLS token at position 0.
        n_prefix: Number of non-patch tokens (CLS plus any register tokens)
            before the patches. Defaults to ``int(has_cls)``.

    Returns:
        Tuple of ``(cls, patches)``; ``patches`` is ``None`` for pooled outputs.
        Without a CLS token, ``cls`` is the mean of the patch tokens.
    """
    if features.ndim == 2:
        return features, None
    if n_prefix is None:
        n_prefix = int(has_cls)
    patches = features[:, n_prefix:] if n_prefix else features
    cls = features[:, 0] if has_cls else patches.mean(dim=1)
    return cls, patches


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


_MASK_SETTINGS = (
    "mask_ratio_min_max",
    "mask_sample_probability",
    "max_num_patches",
    "min_num_patches",
    "min_aspect",
    "max_aspect",
)


def _mask_settings(module: nn.Module) -> dict:
    """Read whichever masking settings ``module`` carries.

    Missing ones fall back to the official defaults of
    :func:`_simdinov2_patch_masks`.

    Args:
        module: Object that may carry any of the attributes in ``_MASK_SETTINGS``.

    Returns:
        dict: Keyword arguments for :func:`_simdinov2_patch_masks`.
    """
    return {key: getattr(module, key) for key in _MASK_SETTINGS if hasattr(module, key)}


def _has_cls_token(vit: nn.Module) -> bool:
    """Return whether a timm ViT prepends a CLS token to its patch tokens."""
    return getattr(vit, "cls_token", None) is not None


def _patch_grid(vit: nn.Module, images: torch.Tensor) -> Tuple[int, int]:
    """Return the ``(height, width)`` patch grid ``vit`` produces for ``images``."""
    patch_h, patch_w = vit.patch_embed.patch_size
    return images.shape[-2] // patch_h, images.shape[-1] // patch_w


def _encode(
    vit: nn.Module,
    images: torch.Tensor,
    mask_token: Optional[torch.Tensor] = None,
    mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Run a timm ViT, swapping hidden patch embeddings for ``mask_token``.

    ``vit(images)`` cannot be used: the mask token has to replace patch
    embeddings after ``patch_embed`` but before positional embeddings are added,
    so the forward pass is unrolled here. It honours
    ``vit.set_grad_checkpointing()`` the way timm's ``forward_features`` does.

    Args:
        vit: timm ``VisionTransformer`` (the student or the teacher copy).
        images: Images ``[B, 3, H, W]``.
        mask_token: Learned embedding ``[1, 1, D]`` for hidden patches. Required
            when ``mask`` is given.
        mask: Optional bool tensor ``[B, n_patches]``, ``True`` where hidden.

    Returns:
        torch.Tensor: Normalized tokens ``[B, T, D]``.
    """
    x = vit.patch_embed(images)
    if mask is not None:
        # ``dynamic_img_size=True`` makes patch_embed return [B, H', W', D] and
        # ``_pos_embed`` requires that layout back, so flatten only to mask.
        shape = x.shape
        x = x.reshape(shape[0], -1, shape[-1])
        # ``.to(x.dtype)`` keeps the substitution in the autocast dtype.
        x = torch.where(mask.unsqueeze(-1), mask_token.to(x.dtype), x)
        x = x.reshape(shape)
    x = vit._pos_embed(x)
    if hasattr(vit, "patch_drop"):
        x = vit.patch_drop(x)
    if hasattr(vit, "norm_pre"):
        x = vit.norm_pre(x)
    # Unrolling the forward bypasses timm's own checkpointing branch, so it has
    # to be re-applied here; under no_grad (the teacher) there is nothing to save.
    if getattr(vit, "grad_checkpointing", False) and torch.is_grad_enabled():
        from timm.models import checkpoint_seq

        x = checkpoint_seq(vit.blocks, x)
    else:
        x = vit.blocks(x)
    return vit.norm(x)


def _teacher_embedding(
    backbone: TeacherStudentWrapper, images: torch.Tensor, has_cls: bool
) -> torch.Tensor:
    """Return the detached teacher backbone CLS embedding ``[B, D]`` for probes."""
    feats = backbone.forward_teacher(images)
    cls, _ = _split_cls_patches(feats, has_cls)
    return cls.detach()


def _simdinov2_step(
    module: nn.Module,
    global_views: Sequence[torch.Tensor],
    local_views: Sequence[torch.Tensor],
    loss_fn: nn.Module,
    has_cls: bool,
    grid_size: Optional[Tuple[int, int]] = None,
) -> SimDINOv2Output:
    """Run one SimDINOv2 training step.

    Shared by :class:`SimDINOv2` and :func:`stable_pretraining.forward.simdinov2`
    so the two entry points cannot drift apart.

    Args:
        module: Object carrying ``backbone``, ``cls_head`` and ``patch_head``
            (each a :class:`~stable_pretraining.backbone.TeacherStudentWrapper`
            around a timm ViT or a projection head) and ``mask_token``, plus
            optional masking settings (see ``_MASK_SETTINGS``).
        global_views: Global crops, each ``[B, 3, H, W]``. The teacher sees them
            unmasked, the student sees them masked.
        local_views: Local crops, each ``[B, 3, h, w]``, seen unmasked by the
            student only. May be empty.
        loss_fn: A :class:`~stable_pretraining.losses.SimDINOv2Loss`.
        has_cls: Whether backbone tokens start with a CLS token.
        grid_size: Patch grid of the global crops. Inferred from the student's
            ``patch_embed`` when ``None``.

    Returns:
        SimDINOv2Output: The loss, detached diagnostics, and the teacher backbone
        CLS embedding ``[n_global * B, D]``.
    """
    global_views = list(global_views)
    local_views = list(local_views)
    n_global = len(global_views)
    n_local = len(local_views)
    batch_size = global_views[0].shape[0]
    global_imgs = torch.cat(global_views, dim=0)
    student = module.backbone.student
    teacher = module.backbone.teacher
    # Register tokens sit between the CLS token and the patches.
    n_prefix = getattr(student, "num_prefix_tokens", int(has_cls))

    if grid_size is None:
        grid_size = _patch_grid(student, global_imgs)
    mask = _simdinov2_patch_masks(
        n_rows=n_global * batch_size,
        n_patches=grid_size[0] * grid_size[1],
        grid_size=grid_size,
        **_mask_settings(module),
    ).to(global_imgs.device)
    # Row-major over (rows, patches), the same order ``flatten(0, 1)`` uses.
    mask_flat = mask.flatten()

    with torch.no_grad():
        t_feats = _encode(teacher, global_imgs)
        t_cls, t_patches = _split_cls_patches(t_feats, has_cls, n_prefix)
        t_cls_feats = module.cls_head.forward_teacher(t_cls)
        t_cls_feats = t_cls_feats.view(n_global, batch_size, -1)
        # The head acts per token, so gathering first is exact and skips the
        # unmasked patches the loss never reads.
        t_patch_feats = module.patch_head.forward_teacher(
            t_patches.flatten(0, 1)[mask_flat]
        )

    s_feats = _encode(student, global_imgs, module.mask_token, mask)
    s_cls, s_patches = _split_cls_patches(s_feats, has_cls, n_prefix)
    s_cls_feats = module.cls_head.forward_student(s_cls)
    s_cls_feats = s_cls_feats.view(n_global, batch_size, -1)
    s_patch_feats = module.patch_head.forward_student(
        s_patches.flatten(0, 1)[mask_flat]
    )

    if n_local > 0:
        local_imgs = torch.cat(local_views, dim=0)
        s_cls_l, _ = _split_cls_patches(_encode(student, local_imgs), has_cls, n_prefix)
        s_cls_feats_l = module.cls_head.forward_student(s_cls_l)
        s_cls_feats_l = s_cls_feats_l.view(n_local, batch_size, -1)
        # Globals first, in teacher order: the loss reads student[:n_global] as
        # the global views for the coding rate and the no_diag exclusion (paper
        # footnote 3; upstream ``ssl_meta_arch_sim.py``).
        s_cls_feats = torch.cat([s_cls_feats, s_cls_feats_l], dim=0)

    loss, metrics = loss_fn(
        student_cls_feats=s_cls_feats,
        teacher_cls_feats=t_cls_feats,
        student_patch_feats=s_patch_feats,
        teacher_patch_feats=t_patch_feats,
        patch_mask=mask,
    )

    return SimDINOv2Output(
        loss=loss,
        projection=s_cls_feats.flatten(0, 1),
        loss_cls=metrics["loss_cls"],
        loss_patch=metrics.get("loss_patch"),
        comp_loss=metrics["comp_loss"],
        expa_loss=metrics["expa_loss"],
        global_comp_loss=metrics["global_comp_loss"],
        # Teacher backbone CLS, matching DINO/DINOv2/iBOT: ``[n_global * B,
        # embed_dim]`` with no projection head and no per-sample slicing.
        embedding=t_cls.detach(),
    )


def _simdinov2_forward(
    module: Module,
    batch: dict[str, Any],
    stage: str,
    loss_fn: Optional[nn.Module],
    has_cls: bool,
    grid_size: Optional[Tuple[int, int]] = None,
) -> dict[str, torch.Tensor]:
    """Dispatch a named-view or single-image batch through SimDINOv2."""
    if "image" in batch:
        out = {
            "embedding": _teacher_embedding(module.backbone, batch["image"], has_cls)
        }
        if "label" in batch:
            out["label"] = batch["label"]
        return out

    views = batch.get("views", batch)
    if not isinstance(views, dict):
        raise ValueError("SimDINOv2 expects named views in a dict")
    global_views = [view for key, view in views.items() if key.startswith("global")]
    local_views = [view for key, view in views.items() if key.startswith("local")]
    if not global_views:
        raise ValueError(
            "SimDINOv2 requires named global views (e.g. 'global_0', 'global_1')"
        )

    labels = global_views[0].get("label")
    out: dict[str, torch.Tensor] = {}
    if labels is not None:
        out["label"] = torch.cat([view["label"] for view in global_views], dim=0)
    global_images = [view["image"] for view in global_views]

    if not module.training:
        out["embedding"] = _teacher_embedding(
            module.backbone, torch.cat(global_images, dim=0), has_cls
        )
        return out

    if loss_fn is None:
        raise ValueError(
            "SimDINOv2 training requires a loss. When using spt.Module, pass "
            "simdinov2_loss=spt.losses.SimDINOv2Loss()."
        )

    output = _simdinov2_step(
        module,
        global_images,
        [view["image"] for view in local_views],
        loss_fn=loss_fn,
        has_cls=has_cls,
        grid_size=grid_size,
    )
    out["embedding"] = output.embedding
    out["loss"] = output.loss
    module.log(
        f"{stage}/loss",
        output.loss,
        on_step=True,
        on_epoch=True,
        sync_dist=True,
        prog_bar=True,
    )
    for name in (
        "loss_cls",
        "loss_patch",
        "comp_loss",
        "expa_loss",
        "global_comp_loss",
    ):
        value = getattr(output, name)
        if value is not None:
            out[name] = value
            module.log(f"{stage}/simdinov2_{name}", value, on_step=True, sync_dist=True)
    return out


class SimDINOv2(Module):
    """SimDINOv2: cosine self-distillation with a coding rate and masked patches.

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
    :func:`_simdinov2_patch_masks`, whose ``True`` means masked.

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

        # eval: teacher CLS embedding only, loss zero
        features = model(images=torch.randn(8, 3, 224, 224)).embedding

        # spt.Module / Manager form: a batch of named views plus a stage
        out = model({"global_0": {"image": ...}, ...}, stage="fit")  # dict
    """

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

    def forward(
        self,
        global_views: Union[Sequence[torch.Tensor], torch.Tensor, dict, None] = None,
        local_views: Union[Sequence[torch.Tensor], str, None] = None,
        images: Optional[torch.Tensor] = None,
        stage: Optional[str] = None,
    ) -> Union[SimDINOv2Output, dict]:
        """Run SimDINOv2 on multi-crop views, on eval images, or on a batch dict.

        Called as ``model(batch, stage="fit")`` (how
        :class:`~stable_pretraining.Module` calls it), it runs the same dispatch
        as :func:`~stable_pretraining.forward.simdinov2` and returns its output
        dict, so the class trains with :class:`~stable_pretraining.Manager`. The
        stage may also be passed positionally, ``model(batch, "fit")``, as
        callbacks such as :class:`~stable_pretraining.callbacks.OnlineProbe` do.

        Called on tensors, it returns a :class:`SimDINOv2Output`: with
        ``global_views`` (and optional ``local_views``) it computes the loss;
        with ``images`` (or a single tensor as first argument) it only returns
        the detached teacher CLS embedding, with a zero loss.

        Args:
            global_views: Global crops, each ``[B, 3, H, W]``; or a batch dict.
            local_views: Local crops, each ``[B, 3, h, w]``; or the stage when
                ``global_views`` is a batch dict.
            images: Images ``[B, 3, H, W]`` to embed (eval).
            stage: Lightning stage for the batch-dict form.

        Returns:
            :class:`SimDINOv2Output` for tensor inputs, a dict for a batch dict.
        """
        if isinstance(global_views, dict):
            if stage is None and isinstance(local_views, str):
                stage = local_views
            if stage is None:
                raise ValueError(
                    "A batch dict needs a stage, e.g. model(batch, stage='fit')."
                )
            return _simdinov2_forward(
                self,
                global_views,
                stage,
                loss_fn=self.simdinov2_loss,
                has_cls=self._has_cls,
                grid_size=self.grid_size,
            )

        if isinstance(global_views, torch.Tensor) and images is None:
            images, global_views = global_views, None
        if images is not None:
            with torch.no_grad():
                embedding = _teacher_embedding(self.backbone, images, self._has_cls)
            return SimDINOv2Output(
                loss=torch.zeros((), device=embedding.device, dtype=embedding.dtype),
                embedding=embedding,
            )

        if not global_views:
            raise ValueError("SimDINOv2.forward needs global_views or images")
        return _simdinov2_step(
            self,
            global_views,
            list(local_views or []),
            loss_fn=self.simdinov2_loss,
            has_cls=self._has_cls,
            grid_size=self.grid_size,
        )
