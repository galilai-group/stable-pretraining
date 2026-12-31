"""Multi-box CSR regions and backward spatial propagation helpers.

``Regions`` represents zero or more N-D boxes per sample in compressed sparse row (CSR) form:
- ``boxes``: ``(M, 2 * ndim)`` int64 array of ``[start_0, ..., start_{d-1}, stop_0, ..., stop_{d-1}]``
- ``offsets``: ``(N + 1,)`` int64 array where sample ``i`` owns ``boxes[offsets[i] : offsets[i + 1]]``
- ``kind``: ``"box"`` | ``"union"`` | ``"sparse_patches"``

One primitive unifies single-crop regions, geometric commutation (``Flip -> Crop`` / ``Flip -> RRC``),
``MultiView`` union decoding, and ``PatchMask`` sparse patch decoding (``token_footprints``).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np


RegionKind = Literal["box", "union", "sparse_patches"]
_VALID_KINDS = ("box", "union", "sparse_patches")


@dataclass(frozen=True)
class Regions:
    """CSR array of zero or more N-D boxes per sample."""

    boxes: np.ndarray
    offsets: np.ndarray
    kind: RegionKind = "box"

    def __post_init__(self) -> None:
        boxes = np.asarray(self.boxes, dtype=np.int64)
        offsets = np.asarray(self.offsets, dtype=np.int64)
        if boxes.ndim != 2 or boxes.shape[1] == 0 or boxes.shape[1] % 2 != 0:
            raise ValueError(
                f"boxes must have shape (M, 2 * ndim) with ndim >= 1, got {boxes.shape}"
            )
        if offsets.ndim != 1 or len(offsets) < 1:
            raise ValueError(
                f"offsets must be 1D with length N + 1 >= 1, got {offsets.shape}"
            )
        if offsets[0] != 0 or offsets[-1] != len(boxes) or np.any(np.diff(offsets) < 0):
            raise ValueError(
                "offsets must start at 0, be non-decreasing, and end at len(boxes)"
            )
        if self.kind not in _VALID_KINDS:
            raise ValueError(f"kind must be one of {_VALID_KINDS}, got {self.kind!r}")
        object.__setattr__(self, "boxes", boxes)
        object.__setattr__(self, "offsets", offsets)

    def __len__(self) -> int:
        return len(self.offsets) - 1

    @property
    def ndim(self) -> int:
        return self.boxes.shape[1] // 2

    @property
    def num_boxes(self) -> int:
        return len(self.boxes)

    def of(self, i: int) -> np.ndarray:
        """Return ``(K_i, 2 * ndim)`` boxes belonging to sample ``i``."""
        return self.boxes[self.offsets[i] : self.offsets[i + 1]]

    def counts(self) -> np.ndarray:
        """Number of boxes per sample, shape ``(N,)``."""
        return np.diff(self.offsets)

    def sample_ids(self) -> np.ndarray:
        """Sample index for each box in ``boxes``, shape ``(M,)``."""
        return np.repeat(np.arange(len(self), dtype=np.int64), self.counts())

    def bounding_boxes(self, shapes: np.ndarray | None = None) -> np.ndarray:
        """Enclosing ``(N, 2 * ndim)`` bounding box per sample (zeros for samples with 0 boxes)."""
        n, nd = len(self), self.ndim
        out = np.zeros((n, 2 * nd), dtype=np.int64)
        if self.num_boxes == 0:
            return out
        counts = self.counts()
        nonempty = np.flatnonzero(counts > 0)
        starts = self.offsets[nonempty]
        # Reduce only over non-empty segments using segmented offsets.
        if len(nonempty) == n:
            lo = np.minimum.reduceat(self.boxes[:, :nd], starts, axis=0)
            hi = np.maximum.reduceat(self.boxes[:, nd:], starts, axis=0)
            out[:, :nd] = lo
            out[:, nd:] = hi
        else:
            # Build compact reduceat indices covering every non-empty sample.
            # When an empty sample exists, its offset equals the next sample's offset;
            # using only non-empty start positions directly works because empty samples own 0 boxes.
            lo = np.minimum.reduceat(self.boxes[:, :nd], starts, axis=0)
            hi = np.maximum.reduceat(self.boxes[:, nd:], starts, axis=0)
            out[nonempty, :nd] = lo
            out[nonempty, nd:] = hi
        if shapes is not None:
            shapes = np.asarray(shapes, dtype=np.int64)
            out[:, :nd] = np.clip(out[:, :nd], 0, shapes)
            out[:, nd:] = np.clip(out[:, nd:], out[:, :nd], shapes)
        return out

    def clip(self, shapes: np.ndarray) -> Regions:
        """Clip every box to its sample's ``[0, shapes[i]]`` bounds."""
        shapes = np.atleast_2d(np.asarray(shapes, dtype=np.int64))
        if len(shapes) != len(self):
            raise ValueError(
                f"shapes length {len(shapes)} does not match {len(self)} samples"
            )
        if self.num_boxes == 0:
            return self
        nd = self.ndim
        lim = shapes[self.sample_ids()]
        lo = np.clip(self.boxes[:, :nd], 0, lim)
        hi = np.clip(self.boxes[:, nd:], lo, lim)
        return Regions(np.concatenate([lo, hi], axis=1), self.offsets, self.kind)

    def translate(self, origins: np.ndarray) -> Regions:
        """Shift every box of sample ``i`` by ``origins[i]``."""
        origins = np.atleast_2d(np.asarray(origins, dtype=np.int64))
        if len(origins) != len(self):
            raise ValueError(
                f"origins length {len(origins)} does not match {len(self)} samples"
            )
        if self.num_boxes == 0:
            return self
        shift = np.tile(origins[self.sample_ids()], 2)
        return Regions(self.boxes + shift, self.offsets, self.kind)

    @staticmethod
    def full(shapes: np.ndarray, kind: RegionKind = "box") -> Regions:
        """One full-extent box ``[0, ..., shapes[i]]`` per sample."""
        shapes = np.atleast_2d(np.asarray(shapes, dtype=np.int64))
        n = len(shapes)
        boxes = np.concatenate([np.zeros_like(shapes), shapes], axis=1)
        offsets = np.arange(n + 1, dtype=np.int64)
        return Regions(boxes, offsets, kind=kind)

    @staticmethod
    def from_boxes(boxes: np.ndarray, kind: RegionKind = "box") -> Regions:
        """Wrap ``(N, 2 * ndim)`` single boxes (one per sample) into CSR ``Regions``."""
        boxes = np.atleast_2d(np.asarray(boxes, dtype=np.int64))
        offsets = np.arange(len(boxes) + 1, dtype=np.int64)
        return Regions(boxes, offsets, kind=kind)

    @staticmethod
    def from_lists(
        box_lists: Sequence[np.ndarray], ndim: int, kind: RegionKind = "union"
    ) -> Regions:
        """Build CSR ``Regions`` from a sequence of ``(K_i, 2 * ndim)`` arrays."""
        arrays = []
        counts = np.empty(len(box_lists), dtype=np.int64)
        for i, arr in enumerate(box_lists):
            a = np.asarray(arr, dtype=np.int64)
            if a.size == 0:
                a = np.zeros((0, 2 * ndim), dtype=np.int64)
            else:
                a = a.reshape(-1, 2 * ndim)
            arrays.append(a)
            counts[i] = len(a)
        offsets = np.empty(len(box_lists) + 1, dtype=np.int64)
        offsets[0] = 0
        np.cumsum(counts, out=offsets[1:])
        boxes = (
            np.concatenate(arrays, axis=0)
            if arrays
            else np.zeros((0, 2 * ndim), dtype=np.int64)
        )
        return Regions(boxes, offsets, kind=kind)

    @staticmethod
    def union(regions_list: Sequence[Regions]) -> Regions:
        """Concatenate per-sample boxes from multiple ``Regions`` into one multi-box CSR ``Regions``."""
        if not regions_list:
            raise ValueError("Regions.union requires at least one Regions object")
        if len(regions_list) == 1:
            return regions_list[0]
        n = len(regions_list[0])
        nd = regions_list[0].ndim
        for r in regions_list[1:]:
            if len(r) != n or r.ndim != nd:
                raise ValueError(
                    "All Regions in union must share sample count and ndim"
                )

        # Vectorized scatter by (sample, branch) order without per-sample Python loops.
        counts_nv = np.stack([r.counts() for r in regions_list], axis=1)  # (N, V)
        per_sample = counts_nv.sum(axis=1)
        offsets = np.empty(n + 1, dtype=np.int64)
        offsets[0] = 0
        np.cumsum(per_sample, out=offsets[1:])
        total = int(offsets[-1])
        if total == 0:
            return Regions(np.zeros((0, 2 * nd), dtype=np.int64), offsets, kind="union")

        branch_starts = np.empty_like(counts_nv)
        branch_starts[:, 0] = offsets[:-1]
        if counts_nv.shape[1] > 1:
            branch_starts[:, 1:] = offsets[:-1, None] + np.cumsum(
                counts_nv[:, :-1], axis=1
            )

        out = np.empty((total, 2 * nd), dtype=np.int64)
        for v, r in enumerate(regions_list):
            if r.num_boxes == 0:
                continue
            s_idx = r.sample_ids()
            local_pos = np.arange(r.num_boxes, dtype=np.int64) - np.repeat(
                r.offsets[:-1], counts_nv[:, v]
            )
            dst = branch_starts[s_idx, v] + local_pos
            out[dst] = r.boxes

        return Regions(out, offsets, kind="union")

    @staticmethod
    def select(
        mask: np.ndarray, true_regions: Regions, false_regions: Regions
    ) -> Regions:
        """Per-sample selection between ``true_regions`` (where mask[i] is True) and ``false_regions``."""
        mask = np.asarray(mask, dtype=bool)
        return Regions.choose(mask.astype(np.int64), [false_regions, true_regions])

    @staticmethod
    def choose(choice: np.ndarray, branches: Sequence[Regions]) -> Regions:
        """Per-sample selection from ``branches`` indexed by integer array ``choice`` of shape ``(N,)``."""
        choice = np.asarray(choice, dtype=np.int64)
        n = len(choice)
        if not branches:
            raise ValueError("Regions.choose requires at least one branch")
        nd = branches[0].ndim
        counts = np.zeros(n, dtype=np.int64)
        for k, b in enumerate(branches):
            if len(b) != n or b.ndim != nd:
                raise ValueError("All branch Regions must share sample count and ndim")
            sel = choice == k
            if np.any(sel):
                counts[sel] = b.counts()[sel]

        offsets = np.empty(n + 1, dtype=np.int64)
        offsets[0] = 0
        np.cumsum(counts, out=offsets[1:])
        total = int(offsets[-1])
        kind: RegionKind = "box"
        for b in branches:
            if b.kind == "sparse_patches":
                kind = "sparse_patches"
            elif b.kind == "union" and kind != "sparse_patches":
                kind = "union"

        if total == 0:
            return Regions(np.zeros((0, 2 * nd), dtype=np.int64), offsets, kind=kind)

        out = np.empty((total, 2 * nd), dtype=np.int64)
        for k, b in enumerate(branches):
            if b.num_boxes == 0:
                continue
            s_idx = b.sample_ids()
            keep = choice[s_idx] == k
            if not np.any(keep):
                continue
            kept_s = s_idx[keep]
            local_pos = (
                np.arange(b.num_boxes, dtype=np.int64)
                - np.repeat(b.offsets[:-1], b.counts())
            )[keep]
            dst = offsets[kept_s] + local_pos
            out[dst] = b.boxes[keep]

        return Regions(out, offsets, kind=kind)


def token_footprints(
    crop_boxes: np.ndarray,
    patch_idx: np.ndarray,
    out_size: int | tuple[int, int],
    patch_size: int | tuple[int, int],
    shapes: np.ndarray,
    *,
    flip: np.ndarray | None = None,
) -> Regions:
    """Compute exact input pixel footprint boxes for kept ViT patches through ``roi_align``.

    Matches ``levjepa_tokens`` / ``stable_pretraining.data.pipeline.kernels.views`` semantics:
    - ``crop_boxes``: ``(N, 4)`` float32 ``[y0, x0, y1, x1]`` in input pixel coordinates
    - ``patch_idx``: ``(N, S)`` int64 raster patch indices in ``[0, Gh * Gw)``
    - ``out_size``: ``size`` or ``(out_h, out_w)`` of the resampled view
    - ``patch_size``: ``p`` or ``(ph, pw)``
    - ``shapes``: ``(N, 2)`` input ``(H, W)``
    - ``flip``: optional ``(N,)`` bool horizontal flip applied after resampling
    """
    crop_boxes = np.atleast_2d(np.asarray(crop_boxes, dtype=np.float64))
    patch_idx = np.atleast_2d(np.asarray(patch_idx, dtype=np.int64))
    shapes = np.atleast_2d(np.asarray(shapes, dtype=np.int64))
    out_h, out_w = (
        (out_size, out_size) if isinstance(out_size, int) else tuple(out_size)
    )
    ph, pw = (
        (patch_size, patch_size) if isinstance(patch_size, int) else tuple(patch_size)
    )
    n, s = patch_idx.shape
    gw = out_w // pw

    prow = patch_idx // gw
    pcol = patch_idx % gw
    if flip is not None:
        fl = np.asarray(flip, dtype=bool)[:, None]
        pcol = np.where(fl, gw - 1 - pcol, pcol)

    by0 = crop_boxes[:, 0:1]
    bx0 = crop_boxes[:, 1:2]
    bh = (crop_boxes[:, 2:3] - by0) * (ph / out_h)
    bw = (crop_boxes[:, 3:4] - bx0) * (pw / out_w)

    fy0 = by0 + prow * bh
    fx0 = bx0 + pcol * bw
    fy1 = fy0 + bh
    fx1 = fx0 + bw

    # Same bilinear tap + border-rule margin as RandomResizedCrop.region() and stable_pretraining.data.pipeline.kernels.views._view_kernel.
    h_lim = shapes[:, 0:1]
    w_lim = shapes[:, 1:2]
    lo_y = np.clip(np.floor(fy0 - 0.5).astype(np.int64) - 1, 0, h_lim)
    lo_x = np.clip(np.floor(fx0 - 0.5).astype(np.int64) - 1, 0, w_lim)
    hi_y = np.clip(np.floor(fy1 - 0.5).astype(np.int64) + 3, lo_y, h_lim)
    hi_x = np.clip(np.floor(fx1 - 0.5).astype(np.int64) + 3, lo_x, w_lim)

    boxes = (
        np.stack([lo_y, lo_x, hi_y, hi_x], axis=-1).reshape(n * s, 4).astype(np.int64)
    )
    offsets = np.arange(0, (n + 1) * s, s, dtype=np.int64)
    return Regions(boxes, offsets, kind="sparse_patches")
