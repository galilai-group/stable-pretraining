"""``PatchMask``: sparse ViT/JEPA/MAE patch masking, one primitive for 1D, 2D, video and 3D."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np

from ..regions import Regions
from .base import Op, _is_torch_tensor, _sizes, device_param


_MODALITIES = {1: ("series",), 2: ("image", "video"), 3: ("volume",)}


@dataclass(frozen=True)
class PatchMask(Op):
    """Sparse patch masking that narrows backward ``Regions`` to the kept patch boxes, for any number of spatial axes.

    The patch grid has one axis per spatial dimension (``dims``): ``(T,)`` series windows (1D), ``(H, W)`` images (2D,
    the default) and ``(D, H, W)`` volumes (3D). ``patch_size`` is an int (a cube / square) or one size per axis, and
    ``dims`` is inferred from a tuple ``patch_size`` or pinned by the aliases :class:`PatchMask1D`,
    :class:`PatchMask2D` and :class:`PatchMask3D`. ``S`` unique sorted patch indices in the raster grid are drawn per
    sample, from ``keep_ratio`` (a fraction of the patches) or ``num_keep``, and writes them ``(S,)`` int64 under
    ``mask_target`` (``"mask_visible"``, the name stable-pretraining's MAE reads; ``None`` writes nothing).

    **Overwrite or keep the source.** With ``target == source`` (the default) the mask *overwrites* ``source`` with the
    kept patch tokens, and ``regions()`` emits ``S`` patch boxes per sample (``kind="sparse_patches"``). They propagate
    backward through ``Normalize``, ``ColorJitter``, ``Flip``, crops and ``RandomResizedCrop`` (``token_footprints``) so
    codecs read and decode only the MCUs / chunks overlapping a kept patch (a 3D
    :class:`~stable_datasets.storage.VolumeStorage` reads only the chunks a kept cubelet touches); the pixels of the
    unkept patches are never decoded, so the loader logs that once at ``INFO``. With a separate ``target``
    (``PatchMask(target="patches")``) ``source`` survives whole next to the tokens, so the item is decoded in full, once,
    and the kept patches are gathered from it in memory: ``source`` holds the dense item and ``target`` the same
    tokens the overwriting mask would give for the same seed.

    ``apply()`` gathers the kept patches in ``PatchEmbed`` ``(c, *patch)`` order: ``(..., S, C * prod(patch))`` when
    ``flatten=True`` (matching ``stable_pretraining.data.pipeline.kernels.views.view_patches``) or ``(..., S, C, *patch)`` otherwise. 1D windows are
    ``(T, C)`` (``time_axis=0``) or ``(C, T)`` (``time_axis=-1``).

    **Block masking.** ``block_size=b`` (an int or one size per axis, in patches) keeps whole blocks of patches on the
    ``b``-aligned grid instead of single patches, the contiguous masks of I-JEPA / block-wise MAE: the patch grid must
    be divisible by ``b``, ``keep_ratio`` / ``num_keep`` count patches and ``S`` is a multiple of the block volume.

    **Video tubelets.** ``tubelet_size=t`` (2D only) switches to spatiotemporal masking over a clip ``(T, C, H, W)``:
    the grid is ``(T / t, H / ph, W / pw)`` and ``S`` unique sorted tubelet indices (``(g_t * Gh + row) * Gw + col``)
    are kept per sample, giving ``(S, C * t * ph * pw)`` tokens in Conv3d ``PatchEmbed`` ``(c, t, ph, pw)`` order
    (``(S, C, t, ph, pw)`` with ``flatten=False``). The clip length is only known at apply time, so the indices
    are drawn from a per-sample seed the first time they are needed (identical on CPU, CUDA and JAX); the Planner
    draws them before planning the reads, so a video store fetches and decodes only the frames and blocks the kept
    tubelets touch, and ``ColorJitter(contrast_pivot="view")`` is not supported in front of it.
    """

    patch_size: int | tuple[int, ...] = 16
    keep_ratio: float | None = 0.25
    num_keep: int | None = field(default=None, kw_only=True)
    flatten: bool = field(default=True, kw_only=True)
    tubelet_size: int | None = field(default=None, kw_only=True)
    block_size: int | tuple[int, ...] | None = field(default=None, kw_only=True)
    dims: int | None = field(default=None, kw_only=True)
    time_axis: int = field(default=0, kw_only=True)
    source: str | tuple[str, ...] | None = field(default=None, kw_only=True)
    target: str | tuple[str, ...] | None = field(default=None, kw_only=True)
    mask_target: str | None = field(default="mask_visible", kw_only=True)
    alias_dims: ClassVar[int | None] = None

    def __post_init__(self) -> None:
        self._validate_keys()
        dims = self.dims
        if self.alias_dims is not None:
            if dims is not None and dims != self.alias_dims:
                raise ValueError(
                    f"{type(self).__name__} masks {self.alias_dims}D data, got dims={dims}"
                )
            dims = self.alias_dims
        if dims is None:
            dims = (
                2 if isinstance(self.patch_size, int) else len(tuple(self.patch_size))
            )
        if dims not in _MODALITIES:
            raise ValueError(f"PatchMask masks 1D, 2D or 3D data, got dims={dims}")
        object.__setattr__(self, "dims", int(dims))
        ps = _sizes(self.patch_size, dims)
        if len(ps) != dims or any(p <= 0 for p in ps):
            raise ValueError(
                f"patch_size must be {dims} positive sizes, got {self.patch_size}"
            )
        object.__setattr__(
            self,
            "patch_size",
            ps if not isinstance(self.patch_size, int) else int(self.patch_size),
        )
        if self.num_keep is None and self.keep_ratio is None:
            raise ValueError(
                f"{type(self).__name__} requires either keep_ratio or num_keep"
            )
        if self.keep_ratio is not None and not (0.0 < self.keep_ratio <= 1.0):
            raise ValueError(f"keep_ratio must be in (0, 1], got {self.keep_ratio}")
        if self.num_keep is not None and self.num_keep <= 0:
            raise ValueError(f"num_keep must be positive, got {self.num_keep}")
        if self.tubelet_size is not None:
            if dims != 2:
                raise ValueError(
                    f"tubelet_size needs 2D patches over a clip, got dims={dims}"
                )
            if int(self.tubelet_size) != self.tubelet_size or self.tubelet_size < 1:
                raise ValueError(
                    f"tubelet_size must be a positive integer, got {self.tubelet_size}"
                )
            object.__setattr__(self, "tubelet_size", int(self.tubelet_size))
        if self.block_size is not None:
            if self.tubelet_size is not None:
                raise ValueError(
                    "block_size is not supported together with tubelet_size"
                )
            bs = _sizes(self.block_size, dims)
            if len(bs) != dims or any(b <= 0 for b in bs):
                raise ValueError(
                    f"block_size must be {dims} positive sizes, got {self.block_size}"
                )
            if self.num_keep is not None and self.num_keep % int(np.prod(bs)):
                raise ValueError(
                    f"num_keep={self.num_keep} must be a multiple of block_size={self.block_size}"
                )
            object.__setattr__(
                self,
                "block_size",
                bs if not isinstance(self.block_size, int) else int(self.block_size),
            )

    @property
    def ndim(self) -> int:  # type: ignore[override]
        return int(self.dims)

    @property
    def default_source(self) -> str:  # type: ignore[override]
        return "series" if self.dims == 1 else "image"

    @property
    def modalities(self) -> tuple[str, ...]:  # type: ignore[override]
        return _MODALITIES[int(self.dims)]

    @property
    def is_tubelet(self) -> bool:
        return self.tubelet_size is not None

    @property
    def overwrites(self) -> bool:
        """Return True when kept tokens overwrite ``source`` (``target == source``).

        When overwriting, unkept patches need never be decoded; with a separate
        ``target``, ``source`` stays whole in the batch and is decoded in full.
        """
        return self.targets == self.sources

    @property
    def extra_targets(self) -> tuple[str, ...]:
        return (self.mask_target,) if self.mask_target is not None else ()

    def _patch_shape(self) -> tuple[int, ...]:
        return _sizes(self.patch_size, self.ndim)

    def _patch_hw(self) -> tuple[int, int]:
        return _sizes(self.patch_size, 2)

    def _block_shape(self) -> tuple[int, ...]:
        return _sizes(1 if self.block_size is None else self.block_size, self.ndim)

    def _sample_shape(self, x: Any, *, key: str | None = None) -> np.ndarray:
        if self.ndim == 1:
            from ..timeseries import _extract_1d_sample_shape

            return _extract_1d_sample_shape(x, self.time_axis)
        return super()._sample_shape(x, key=key)

    def _batch_shapes(self, xs: Any, *, key: str | None = None) -> np.ndarray:
        if self.ndim == 1:
            from ..timeseries import _extract_1d_batch_shapes

            return _extract_1d_batch_shapes(xs, self.time_axis)
        return super()._batch_shapes(xs, key=key)

    def _keep_count(self, units: int, unit_patches: int = 1) -> int:
        """Units (single patches, blocks or tubelets) kept out of ``units``."""
        if self.num_keep is not None:
            keep = self.num_keep // unit_patches
            if keep > units:
                raise ValueError(
                    f"num_keep={self.num_keep} exceeds total patches {units * unit_patches}"
                )
            return keep
        assert self.keep_ratio is not None
        return max(1, min(units, int(round(units * self.keep_ratio))))

    def draw(
        self, rng: np.random.Generator, shapes: np.ndarray
    ) -> dict[str, np.ndarray]:
        shapes = np.atleast_2d(np.asarray(shapes, dtype=np.int64))
        d = self.ndim
        if shapes.shape[1] != d:
            raise ValueError(
                f"{type(self).__name__} masks {d} spatial axes, got input shapes {shapes.tolist()}"
            )
        patch = np.asarray(self._patch_shape(), dtype=np.int64)
        if np.any(shapes % patch != 0):
            raise ValueError(
                f"Input shapes {shapes.tolist()} must be divisible by patch_size {tuple(patch.tolist())}"
            )
        grid = shapes // patch
        totals = grid.prod(axis=1)
        if not np.all(totals == totals[0]):
            raise ValueError(
                f"{type(self).__name__} requires all samples in a batch to have the same patch count"
            )
        n = len(shapes)
        if self.is_tubelet:
            seeds = rng.integers(0, np.iinfo(np.int64).max, size=n, dtype=np.int64)
            return {
                "tube_seed": seeds,
                "_grid_hw": np.array(
                    [int(grid[0, 0]), int(grid[0, 1])], dtype=np.int64
                ),
            }
        block = np.asarray(self._block_shape(), dtype=np.int64)
        if np.any(grid[0] % block != 0):
            raise ValueError(
                f"patch grid {tuple(grid[0].tolist())} not divisible by block_size {tuple(block.tolist())}"
            )
        if self.block_size is not None and not np.all(grid == grid[0]):
            raise ValueError(
                "block masking requires all samples in a batch to have the same patch grid"
            )
        unit_grid = grid[0] // block
        units = int(unit_grid.prod())
        keep = self._keep_count(units, int(block.prod()))
        if keep == units:
            sel = np.broadcast_to(np.arange(units, dtype=np.int64), (n, units)).copy()
        else:
            # Vectorized without-replacement draw sorted ascending per sample.
            sel = np.argpartition(rng.random((n, units)), keep, axis=1)[
                :, :keep
            ].astype(np.int64)
            sel.sort(axis=1)
        if self.block_size is None:
            return {"patch_idx": sel}
        return {"patch_idx": _expand_blocks(sel, unit_grid, block, grid[0])}

    def tubelet_indices(self, params: dict[str, Any], frames: int) -> np.ndarray:
        """``(N, S)`` int64 kept tubelet indices for clips of ``frames`` frames, drawn once and cached in ``params``."""
        if params.get("_grid_t") == frames and "patch_idx" in params:
            return params["patch_idx"]
        tt = int(self.tubelet_size or 1)
        if frames % tt != 0:
            raise ValueError(f"Clip length {frames} not divisible by tubelet_size {tt}")
        gt = frames // tt
        gh, gw = (int(v) for v in params["_grid_hw"])
        total = gt * gh * gw
        s = self._keep_count(total)
        seeds = np.asarray(params["tube_seed"], dtype=np.int64)
        idx = np.empty((len(seeds), s), dtype=np.int64)
        for i, seed in enumerate(seeds):
            keys = np.random.default_rng(int(seed)).random(total)
            sel = np.arange(total) if s == total else np.argpartition(keys, s)[:s]
            idx[i] = np.sort(sel)
        params["patch_idx"] = idx
        params["_grid_t"] = frames
        return idx

    def out_shape(self, params: dict[str, Any], shapes: np.ndarray) -> np.ndarray:
        cells = int(np.prod(self._patch_shape()))
        if self.is_tubelet:
            return np.broadcast_to(
                np.array([1, int(self.tubelet_size) * cells], dtype=np.int64),
                (len(shapes), 2),
            ).copy()
        s = params["patch_idx"].shape[1]
        return np.broadcast_to(
            np.array([s, cells], dtype=np.int64), (len(shapes), 2)
        ).copy()

    def regions(
        self, params: dict[str, Any], downstream: Regions, shapes: np.ndarray
    ) -> Regions:
        if not self.overwrites or (self.is_tubelet and "patch_idx" not in params):
            return Regions.full(shapes)
        shapes = np.atleast_2d(np.asarray(shapes, dtype=np.int64))
        patch = np.asarray(self._patch_shape(), dtype=np.int64)
        idx = params["patch_idx"]
        n, s = idx.shape
        grid = shapes // patch
        if self.is_tubelet:
            idx = idx % (grid[:, 0] * grid[:, 1])[:, None]
        lo = np.stack(_unravel(idx, grid), axis=-1) * patch
        boxes = (
            np.concatenate([lo, lo + patch], axis=-1)
            .reshape(n * s, 2 * self.ndim)
            .astype(np.int64)
        )
        offsets = np.arange(0, (n + 1) * s, s, dtype=np.int64)
        return Regions(boxes, offsets, kind="sparse_patches").clip(shapes)

    def extra_outputs(self, params: dict[str, Any], i: int, x: Any) -> tuple[Any, ...]:
        if self.mask_target is None:
            return ()
        if self.is_tubelet and "patch_idx" not in params:
            raise RuntimeError(
                "tubelet indices are drawn on apply; run the op before reading its mask_target"
            )
        idx_i = params["patch_idx"][i]
        if hasattr(x, "device") and hasattr(x, "dtype"):
            import torch

            return (torch.as_tensor(idx_i, dtype=torch.int64, device=x.device),)
        return (idx_i.copy(),)

    def _tubelet_tokens(self, xs, idx, *, jax_array: bool = False):
        """Gather kept tubelets from clips ``(B, T, C, H, W)`` into ``(B, S, C * t * ph * pw)`` tokens."""
        ph, pw = self._patch_hw()
        tt = int(self.tubelet_size)
        b, t, c, h, w = xs.shape
        if h % ph != 0 or w % pw != 0:
            raise ValueError(
                f"Tensor spatial shape {(h, w)} not divisible by patch_size {(ph, pw)}"
            )
        if t % tt != 0:
            raise ValueError(f"Clip length {t} not divisible by tubelet_size {tt}")
        gt, gh, gw = t // tt, h // ph, w // pw
        grid = xs.reshape(b, gt, tt, c, gh, ph, gw, pw)
        if jax_array:
            import jax.numpy as jnp

            grid = jnp.transpose(grid, (0, 1, 4, 6, 3, 2, 5, 7))
            tokens = grid.reshape(b, gt * gh * gw, c * tt * ph * pw)
            idx_j = jnp.asarray(idx, dtype=jnp.int32)
            kept = jnp.take_along_axis(tokens, idx_j[:, :, None], axis=1)
        else:
            import torch

            grid = grid.permute(0, 1, 4, 6, 3, 2, 5, 7)
            tokens = grid.reshape(b, gt * gh * gw, c * tt * ph * pw)
            idx_t = torch.as_tensor(idx, dtype=torch.long, device=xs.device)
            kept = torch.gather(
                tokens, 1, idx_t[:, :, None].expand(b, idx_t.shape[1], tokens.shape[-1])
            )
        if self.flatten:
            return kept
        return kept.reshape(b, kept.shape[1], c, tt, ph, pw)

    def _series_tokens(self, xs, idx):
        """Batched windows ``(B, T[, C])`` (any ``time_axis``) -> kept tokens ``(B, S, C * patch)``."""
        import torch

        from ..timeseries import _resolve_time_axis

        b = xs.shape[0]
        t_ax = _resolve_time_axis(xs.ndim, self.time_axis, batched=True)
        x = xs.movedim(t_ax, 1)
        if x.ndim == 2:
            x = x.unsqueeze(-1)
        x = x.reshape(b, x.shape[1], -1)
        t, c = x.shape[1], x.shape[2]
        ps = self._patch_shape()[0]
        if t % ps:
            raise ValueError(f"Window length {t} not divisible by patch_size {ps}")
        patches = x.reshape(b, t // ps, ps, c).permute(0, 1, 3, 2)
        idx_t = torch.as_tensor(idx, dtype=torch.long, device=xs.device)
        kept = torch.gather(
            patches, 1, idx_t[:, :, None, None].expand(b, idx_t.shape[1], c, ps)
        )
        if self.flatten:
            return kept.reshape(b, idx_t.shape[1], c * ps)
        return kept

    def _patches(self, x, lead: int):
        """``x`` ``(*lead, C, *spatial)`` as ``(*lead, G, C * prod(patch))`` raster patches (``G`` patches)."""
        d = self.ndim
        p = self._patch_shape()
        sp = tuple(x.shape[-d:])
        if any(s % q for s, q in zip(sp, p)):
            raise ValueError(
                f"Tensor spatial shape {sp} not divisible by patch_size {p}"
            )
        c = x.shape[-(d + 1)]
        g = tuple(s // q for s, q in zip(sp, p))
        split = [v for pair in zip(g, p) for v in pair]
        grid = x.reshape(*x.shape[:lead], c, *split)
        grid_axes = [lead + 1 + 2 * k for k in range(d)]
        patch_axes = [lead + 2 + 2 * k for k in range(d)]
        grid = grid.permute(*range(lead), *grid_axes, lead, *patch_axes)
        return grid.reshape(*x.shape[:lead], int(np.prod(g)), c * int(np.prod(p))), c

    def apply(self, x, params, i, origin=None, *, key=None, interpolation=None):
        import torch

        if self.is_tubelet:
            if x.ndim != 4:
                raise ValueError(
                    f"tubelet PatchMask expects a clip (T, C, H, W), got shape {tuple(x.shape)}"
                )
            idx = self.tubelet_indices(params, int(x.shape[0]))
            return self._tubelet_tokens(x[None], idx[i : i + 1])[0]

        if self.ndim == 1:
            from ..timeseries import _as_torch, _restore_type, _unwrap_audio

            arr, _ = _unwrap_audio(x)
            t, was_np = _as_torch(arr)
            out = self._series_tokens(t[None], params["patch_idx"][i : i + 1])[0]
            return _restore_type(out, was_np)

        d = self.ndim
        # A mask that opens the chain is handed only the bounding box of the kept patches.
        # The indices address the full frame, so put that box back before gathering.
        if origin is not None:
            x = _restore_extent(x, params["_in"][i], origin)
        if x.ndim == d:
            x = x[None]
        lead = x.ndim - d - 1
        patches, c = self._patches(x, lead)
        idx = torch.as_tensor(params["patch_idx"][i], dtype=torch.long, device=x.device)
        kept = patches.index_select(lead, idx)
        if self.flatten:
            return kept
        return kept.reshape(*kept.shape[:-1], c, *self._patch_shape())

    def extra_outputs_batch(self, params: dict[str, Any], xs: Any) -> tuple[Any, ...]:
        if self.mask_target is None:
            return ()
        if self.is_tubelet and "patch_idx" not in params:
            raise RuntimeError(
                "tubelet indices are drawn on apply; run the op before reading its mask_target"
            )
        idx = params["patch_idx"]
        if _is_torch_tensor(xs):
            import torch

            return (
                device_param("patch_idx", idx, device=xs.device, dtype=torch.int64),
            )
        return (idx.copy(),)

    def apply_batch_tensor(
        self, xs, params, origins=None, *, key=None, interpolation=None
    ):
        if not _is_torch_tensor(xs) or xs.shape[0] == 0:
            return super().apply_batch_tensor(
                xs, params, origins=origins, key=key, interpolation=interpolation
            )
        import torch

        if self.is_tubelet:
            if xs.ndim != 5:
                raise ValueError(
                    f"tubelet PatchMask expects clips (B, T, C, H, W), got shape {tuple(xs.shape)}"
                )
            return self._tubelet_tokens(
                xs, self.tubelet_indices(params, int(xs.shape[1]))
            )

        if self.ndim == 1:
            return self._series_tokens(xs, params["patch_idx"])

        d = self.ndim
        if xs.ndim == d + 1:
            xs = xs.unsqueeze(1)
        b = xs.shape[0]
        lead = xs.ndim - d - 1
        patches, c = self._patches(xs, lead)  # (B, *mid, G, C * prod(patch))
        idx = device_param(
            "patch_idx", params["patch_idx"], dtype=torch.long, device=xs.device
        )  # (B, S)
        s = idx.shape[1]
        mid = xs.shape[1:lead]
        gather_idx = idx.view(b, *([1] * len(mid)), s, 1).expand(
            b, *mid, s, patches.shape[-1]
        )
        kept = torch.gather(patches, dim=lead, index=gather_idx)
        if self.flatten:
            return kept
        return kept.reshape(b, *mid, s, c, *self._patch_shape())

    def signature(self) -> tuple:
        block = None if self.block_size is None else self._block_shape()
        if self.ndim == 1:
            return (
                "PatchMask1D",
                self._patch_shape()[0],
                self.keep_ratio,
                self.num_keep,
                None if block is None else block[0],
                self.flatten,
            )
        if self.ndim == 3:
            return (
                "PatchMask3D",
                self._patch_shape(),
                self.keep_ratio,
                self.num_keep,
                block,
                self.flatten,
            )
        base = (
            "PatchMask",
            self._patch_hw(),
            self.keep_ratio,
            self.num_keep,
            self.flatten,
            self.tubelet_size,
        )
        return base if block is None else (*base, block)


class PatchMask1D(PatchMask):
    """:class:`PatchMask` over 1D windows ``(T, C)`` / ``(C, T)`` (series, waveforms): the same op with ``dims=1``."""

    alias_dims = 1


class PatchMask2D(PatchMask):
    """:class:`PatchMask` over images ``(C, H, W)`` and video clips (``tubelet_size``): the same op with ``dims=2``."""

    alias_dims = 2


class PatchMask3D(PatchMask):
    """:class:`PatchMask` over volumes ``(C, D, H, W)``: the same op with ``dims=3`` and cubelet ``patch_size``."""

    alias_dims = 3


def _restore_extent(x, full: np.ndarray, origin) -> Any:
    """``x``, a region of a base volume starting at ``origin``, placed in a zero volume of the base's size ``full``.

    A mask that opens the chain leaves the codec only the chunks of the kept patches: their bounding box is all
    that was decoded.
    """
    d = len(full)
    org = np.asarray(origin, dtype=np.int64)
    span = np.asarray(x.shape[-d:], dtype=np.int64)
    if not org.any() and np.array_equal(span, full):
        return x
    canvas = x.new_zeros((*x.shape[:-d], *(int(v) for v in full)))
    canvas[(..., *(slice(int(o), int(o + n)) for o, n in zip(org, span)))] = x
    return canvas


def _unravel(idx: np.ndarray, grid: np.ndarray) -> list[np.ndarray]:
    """Per-axis patch coordinates ``(N, S)`` of raster indices ``idx`` over each sample's ``grid`` ``(N, d)``."""
    coords, rem = [], idx
    for k in range(grid.shape[1] - 1, -1, -1):
        rem, c = np.divmod(rem, grid[:, k][:, None])
        coords.append(c)
    return coords[::-1]


def _expand_blocks(
    sel: np.ndarray, unit_grid: np.ndarray, block: np.ndarray, grid: np.ndarray
) -> np.ndarray:
    """Sorted raster patch indices ``(N, keep * prod(block))`` of the kept blocks ``sel`` ``(N, keep)``."""
    d = len(block)
    n, keep = sel.shape
    unit = np.stack(
        _unravel(sel, np.broadcast_to(unit_grid, (n, d))), axis=-1
    )  # (N, keep, d)
    within = np.stack(
        np.unravel_index(np.arange(int(block.prod())), tuple(int(b) for b in block)),
        axis=-1,
    )
    coords = (
        unit[:, :, None, :] * block + within[None, None, :, :]
    )  # (N, keep, prod(block), d)
    flat = np.ravel_multi_index(
        tuple(coords[..., k] for k in range(d)), tuple(int(g) for g in grid)
    )
    return np.sort(flat.reshape(n, -1), axis=1).astype(np.int64)
