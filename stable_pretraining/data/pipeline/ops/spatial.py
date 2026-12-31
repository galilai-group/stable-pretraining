"""Spatial ops: crops, resize, flip."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .._optional import require_roi_align
from ..regions import Regions
from .base import (
    _VALID_INTERP,
    Op,
    _broadcast_batch_param,
    _is_torch_tensor,
    _normalize_interpolation,
    _sizes,
)


def _crop_region(x, start: np.ndarray, size: np.ndarray, origin) -> Any:
    """The crop ``[start, start + size)`` of the base volume cut from ``x``, a region of it starting at ``origin``.

    Voxels of the crop outside ``x`` (past the base's end, or in a part of the crop that was never decoded because no
    kept patch touches it) are zero.
    """
    import torch.nn.functional as F

    nd = len(size)
    rel = np.asarray(start, dtype=np.int64) - (
        0 if origin is None else np.asarray(origin, dtype=np.int64)
    )
    spatial = np.array(x.shape[-nd:], dtype=np.int64)
    lo = np.clip(rel, 0, spatial)
    hi = np.maximum(np.minimum(rel + size, spatial), lo)
    out = x[(..., *[slice(int(a), int(b)) for a, b in zip(lo, hi)])]
    before = lo - rel
    after = size - before - (hi - lo)
    if before.any() or after.any():
        out = F.pad(
            out,
            [
                p
                for b, a in zip(reversed(before.tolist()), reversed(after.tolist()))
                for p in (b, a)
            ],
        )
    return out


@dataclass(frozen=True)
class RandomCrop(Op):
    """Crop ``size`` at a uniform random position across N spatial axes.

    Inputs smaller than ``size`` along an axis are zero-padded at the end.
    """

    size: tuple[int, ...] | int
    source: str | tuple[str, ...] | None = field(default=None, kw_only=True)
    default_source = "image"
    modalities = ("image", "video", "volume")
    target: str | tuple[str, ...] | None = field(default=None, kw_only=True)
    crops = True

    def __post_init__(self) -> None:
        self._validate_keys()
        if not isinstance(self.size, int):
            object.__setattr__(self, "size", tuple(int(s) for s in self.size))

    @property
    def ndim(self) -> int:
        return 2 if isinstance(self.size, int) else len(self.size)

    def _size(self, ndim: int) -> np.ndarray:
        return np.array(_sizes(self.size, ndim), dtype=np.int64)

    def draw(
        self, rng: np.random.Generator, shapes: np.ndarray
    ) -> dict[str, np.ndarray]:
        size = self._size(shapes.shape[1])
        room = np.maximum(shapes - size, 0)
        return {
            "start": np.floor(rng.random(shapes.shape) * (room + 1)).astype(np.int64)
        }

    def out_shape(self, params: dict[str, Any], shapes: np.ndarray) -> np.ndarray:
        return np.broadcast_to(self._size(shapes.shape[1]), shapes.shape).copy()

    def regions(
        self, params: dict[str, Any], downstream: Regions, shapes: np.ndarray
    ) -> Regions:
        return downstream.translate(params["start"]).clip(shapes)

    def apply(self, x, params, i, origin=None, *, key=None, interpolation=None):
        return _crop_region(
            x, params["start"][i], self._size(len(params["start"][i])), origin
        )

    def signature(self) -> tuple:
        return ("RandomCrop", self.size)


@dataclass(frozen=True)
class CenterCrop(Op):
    """Deterministic center crop of ``size``; inputs smaller than ``size`` are zero-padded at the end. N-D."""

    size: tuple[int, ...] | int
    source: str | tuple[str, ...] | None = field(default=None, kw_only=True)
    default_source = "image"
    modalities = ("image", "video", "volume")
    target: str | tuple[str, ...] | None = field(default=None, kw_only=True)
    crops = True

    def __post_init__(self) -> None:
        self._validate_keys()
        if not isinstance(self.size, int):
            object.__setattr__(self, "size", tuple(int(s) for s in self.size))

    @property
    def ndim(self) -> int:
        return 2 if isinstance(self.size, int) else len(self.size)

    def _size(self, ndim: int) -> np.ndarray:
        return np.array(_sizes(self.size, ndim), dtype=np.int64)

    def draw(
        self, rng: np.random.Generator, shapes: np.ndarray
    ) -> dict[str, np.ndarray]:
        size = self._size(shapes.shape[1])
        start = np.maximum((shapes - size) // 2, 0).astype(np.int64)
        return {"start": start}

    def out_shape(self, params: dict[str, Any], shapes: np.ndarray) -> np.ndarray:
        return np.broadcast_to(self._size(shapes.shape[1]), shapes.shape).copy()

    def regions(
        self, params: dict[str, Any], downstream: Regions, shapes: np.ndarray
    ) -> Regions:
        return downstream.translate(params["start"]).clip(shapes)

    def apply(self, x, params, i, origin=None, *, key=None, interpolation=None):
        return _crop_region(
            x, params["start"][i], self._size(len(params["start"][i])), origin
        )

    def apply_batch_tensor(
        self, xs, params, origins=None, *, key=None, interpolation=None
    ):
        if _is_torch_tensor(xs) and origins is None and len(xs) > 0:
            starts = params["start"]
            if np.all(starts == starts[0]):
                import torch.nn.functional as F

                nd = starts.shape[1]
                size = self._size(nd)
                start = starts[0]
                spatial = np.array(xs.shape[-nd:], dtype=np.int64)
                stop = np.minimum(start + size, spatial)
                out = xs[(..., *[slice(int(a), int(b)) for a, b in zip(start, stop)])]
                pad = size - (stop - start)
                if pad.any():
                    out = F.pad(
                        out, [p for q in reversed(pad.tolist()) for p in (0, q)]
                    )
                return out
        return super().apply_batch_tensor(
            xs, params, origins=origins, key=key, interpolation=interpolation
        )

    def signature(self) -> tuple:
        return ("CenterCrop", self.size)


@dataclass(frozen=True)
class RandomResizedCrop(Op):
    """Crop a random area and aspect ratio box and resample it to ``size``.

    Resamples via ``roi_align`` (bilinear, aligned, mean of
    ``sampling_ratio**2`` samples per pixel; float in ``[0, 1]`` from uint8
    input) or exact grid-center nearest-neighbor indexing (preserving
    integer/bool mask dtypes).

    Supports per-field ``interpolation`` (e.g. ``interpolation={"image": "bilinear", "mask": "nearest"}``)
    when ``source`` lists paired fields. Backward ``regions()`` propagates both dense boxes and sparse
    ``PatchMask`` boxes (``token_footprints``).
    """

    size: int | tuple[int, int] = 224
    scale: tuple[float, float] = (0.08, 1.0)
    ratio: tuple[float, float] = (3 / 4, 4 / 3)
    interpolation: str | Mapping[str, str] | Sequence[str] = field(
        default="bilinear", kw_only=True
    )
    source: str | tuple[str, ...] | None = field(default=None, kw_only=True)
    default_source = "image"
    modalities = ("image", "video")
    target: str | tuple[str, ...] | None = field(default=None, kw_only=True)
    crops = True

    def __post_init__(self) -> None:
        self._validate_keys()
        if not isinstance(self.size, int):
            object.__setattr__(self, "size", tuple(int(s) for s in self.size))
        object.__setattr__(self, "scale", (float(self.scale[0]), float(self.scale[1])))
        object.__setattr__(self, "ratio", (float(self.ratio[0]), float(self.ratio[1])))
        modes = _normalize_interpolation(
            self.interpolation, self.sources, allowed=("bilinear", "nearest")
        )
        object.__setattr__(self, "_interp_modes", modes)

    def _out_hw(self) -> tuple[int, int]:
        return _sizes(self.size, 2)

    def interpolation_for(self, key: str | None = None, idx: int = 0) -> str:
        modes: tuple[str, ...] = self._interp_modes
        if key is not None:
            for k, m in zip(self.sources, modes):
                if k == key:
                    return m
        return modes[idx] if idx < len(modes) else modes[0]

    def draw(
        self, rng: np.random.Generator, shapes: np.ndarray
    ) -> dict[str, np.ndarray]:
        n = len(shapes)
        H, W = shapes[:, 0].astype(np.float64), shapes[:, 1].astype(np.float64)
        area = H * W * rng.uniform(*self.scale, n)
        r = np.exp(rng.uniform(math.log(self.ratio[0]), math.log(self.ratio[1]), n))
        w = np.minimum(np.sqrt(area * r), W)
        h = np.minimum(np.sqrt(area / r), H)
        x0 = rng.random(n) * (W - w)
        y0 = rng.random(n) * (H - h)
        # float32, the precision roi_align and the fused kernel compute in
        return {"box": np.stack([y0, x0, y0 + h, x0 + w], 1).astype(np.float32)}

    def sampling_ratio(self, shape) -> int:
        out_h, out_w = self._out_hw()
        max_side = math.sqrt(self.scale[1] * shape[0] * shape[1] * self.ratio[1])
        return max(1, math.ceil(max_side / min(out_h, out_w)))

    def sampling_ratios(self, shapes: np.ndarray) -> np.ndarray:
        """:meth:`sampling_ratio` of every row of ``shapes`` (``(B, >=2)`` ``h, w, ...``) as an int32 array."""
        out_h, out_w = self._out_hw()
        shapes = np.asarray(shapes, dtype=np.float64)
        max_side = np.sqrt(self.scale[1] * shapes[:, 0] * shapes[:, 1] * self.ratio[1])
        return np.maximum(1, np.ceil(max_side / min(out_h, out_w))).astype(np.int32)

    def out_shape(self, params: dict[str, Any], shapes: np.ndarray) -> np.ndarray:
        out_h, out_w = self._out_hw()
        return np.broadcast_to(
            np.array([out_h, out_w], dtype=np.int64), shapes.shape
        ).copy()

    def regions(
        self, params: dict[str, Any], downstream: Regions, shapes: np.ndarray
    ) -> Regions:
        """Map downstream output boxes (dense crop or sparse patch boxes) back through ``roi_align``."""
        if downstream.num_boxes == 0:
            return downstream
        out_h, out_w = self._out_hw()
        s_idx = downstream.sample_ids()
        b = params["box"][s_idx].astype(np.float64)
        by0, bx0, by1, bx1 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
        oy0, ox0, oy1, ox1 = (
            downstream.boxes[:, 0].astype(np.float64),
            downstream.boxes[:, 1].astype(np.float64),
            downstream.boxes[:, 2].astype(np.float64),
            downstream.boxes[:, 3].astype(np.float64),
        )
        fy0 = np.where(oy0 == 0.0, by0, by0 + (oy0 / out_h) * (by1 - by0))
        fx0 = np.where(ox0 == 0.0, bx0, bx0 + (ox0 / out_w) * (bx1 - bx0))
        fy1 = np.where(oy1 == out_h, by1, by0 + (oy1 / out_h) * (by1 - by0))
        fx1 = np.where(ox1 == out_w, bx1, bx0 + (ox1 / out_w) * (bx1 - bx0))

        # Every pixel a bilinear tap reaches, plus a 1px margin so roi_align's border rules see no false edge.
        lo_y = np.floor(fy0 - 0.5).astype(np.int64) - 1
        lo_x = np.floor(fx0 - 0.5).astype(np.int64) - 1
        hi_y = np.floor(fy1 - 0.5).astype(np.int64) + 3
        hi_x = np.floor(fx1 - 0.5).astype(np.int64) + 3
        boxes = np.stack([lo_y, lo_x, hi_y, hi_x], axis=1)
        return Regions(boxes, downstream.offsets, kind=downstream.kind).clip(shapes)

    def apply(self, x, params, i, origin=None, *, key=None, interpolation=None):
        import torch

        mode = (
            interpolation if interpolation is not None else self.interpolation_for(key)
        )
        out_h, out_w = self._out_hw()
        y0, x0, y1, x1 = (float(v) for v in params["box"][i])
        if origin is not None:
            y0, y1 = y0 - float(origin[0]), y1 - float(origin[0])
            x0, x1 = x0 - float(origin[1]), x1 - float(origin[1])

        if mode == "nearest":
            h_in, w_in = x.shape[-2], x.shape[-1]
            bin_h = (y1 - y0) / out_h
            bin_w = (x1 - x0) / out_w
            ys = (
                torch.floor(
                    y0
                    + (torch.arange(out_h, device=x.device, dtype=torch.float32) + 0.5)
                    * bin_h
                )
                .long()
                .clamp(0, h_in - 1)
            )
            xs = (
                torch.floor(
                    x0
                    + (torch.arange(out_w, device=x.device, dtype=torch.float32) + 0.5)
                    * bin_w
                )
                .long()
                .clamp(0, w_in - 1)
            )
            return x[..., ys[:, None], xs[None, :]]

        roi_align = require_roi_align()

        squeeze_ch = x.ndim == 2
        t = x[None] if squeeze_ch else x
        lead = t.shape[:-3]
        frames = t.reshape(-1, *t.shape[-3:])
        frames = (
            frames.float() if frames.is_floating_point() else frames.float().div(255)
        )
        rois = torch.tensor(
            [[k, x0, y0, x1, y1] for k in range(len(frames))],
            dtype=torch.float32,
            device=x.device,
        )
        out = roi_align(
            frames,
            rois,
            (out_h, out_w),
            1.0,
            self.sampling_ratio(params["_in"][i]),
            aligned=True,
        )
        out = out.reshape(*lead, *out.shape[-3:])
        return out[0] if squeeze_ch else out

    def apply_batch_tensor(
        self, xs, params, origins=None, *, key=None, interpolation=None
    ):
        if not _is_torch_tensor(xs) or xs.shape[0] == 0:
            return super().apply_batch_tensor(
                xs, params, origins=origins, key=key, interpolation=interpolation
            )
        import torch

        mode = (
            interpolation if interpolation is not None else self.interpolation_for(key)
        )
        out_h, out_w = self._out_hw()
        b = xs.shape[0]
        boxes = params["box"].astype(np.float32, copy=True)
        if origins is not None:
            orig_arr = np.asarray(origins, dtype=np.float32)
            boxes[:, 0] -= orig_arr[:, 0]
            boxes[:, 2] -= orig_arr[:, 0]
            boxes[:, 1] -= orig_arr[:, 1]
            boxes[:, 3] -= orig_arr[:, 1]

        if mode == "nearest":
            h_in, w_in = xs.shape[-2], xs.shape[-1]
            box_t = torch.as_tensor(boxes, dtype=torch.float32, device=xs.device)
            y0, x0, y1, x1 = box_t[:, 0:1], box_t[:, 1:2], box_t[:, 2:3], box_t[:, 3:4]
            bin_h = (y1 - y0) / out_h
            bin_w = (x1 - x0) / out_w
            ry = (
                torch.arange(out_h, device=xs.device, dtype=torch.float32).unsqueeze(0)
                + 0.5
            )
            rx = (
                torch.arange(out_w, device=xs.device, dtype=torch.float32).unsqueeze(0)
                + 0.5
            )
            ys = torch.floor(y0 + ry * bin_h).long().clamp(0, h_in - 1)  # (B, out_h)
            xs_idx = (
                torch.floor(x0 + rx * bin_w).long().clamp(0, w_in - 1)
            )  # (B, out_w)
            b_idx = torch.arange(b, device=xs.device, dtype=torch.long)
            if xs.ndim == 3:  # (B, H, W)
                return xs[b_idx[:, None, None], ys[:, :, None], xs_idx[:, None, :]]
            lead_mid = xs.shape[1:-2]
            flat = xs.reshape(b, -1, h_in, w_in)
            out = flat[
                b_idx[:, None, None, None],
                torch.arange(flat.shape[1], device=xs.device)[None, :, None, None],
                ys[:, None, :, None],
                xs_idx[:, None, None, :],
            ]
            return out.reshape(b, *lead_mid, out_h, out_w)

        sampling = self.sampling_ratios(params["_in"])
        if xs.device.type == "cpu" and xs.dtype == torch.uint8 and xs.ndim == 4:
            from ..kernels.views.cpu import dense_views

            zeros = np.zeros(b, np.int64)
            geometry = (zeros, zeros, np.full(b, xs.shape[2]), np.full(b, xs.shape[3]))
            info = {
                "out_h": out_h,
                "out_w": out_w,
                "boxes": boxes,
                "flip": np.zeros(b, np.bool_),
                "sr": sampling,
                "jitter": None,
                "hue": None,
                "solarize": None,
                "sol_thresh": None,
                "apply_norm": False,
                "mean": None,
                "std": None,
            }
            out = dense_views(xs, geometry, False, info)
            if out is not None:
                return out
        ratios = np.unique(sampling)
        if len(ratios) != 1:
            return super().apply_batch_tensor(
                xs, params, origins=origins, key=key, interpolation=interpolation
            )
        sampling_ratio = int(ratios[0])

        roi_align = require_roi_align()

        squeeze_ch = xs.ndim == 3  # (B, H, W)
        t = xs.unsqueeze(1) if squeeze_ch else xs  # (B, ..., C, H, W)
        lead_mid = t.shape[1:-3]
        frames_per_sample = int(np.prod(lead_mid)) if lead_mid else 1
        frames = t.reshape(b * frames_per_sample, *t.shape[-3:])
        frames = (
            frames.float() if frames.is_floating_point() else frames.float().div(255)
        )
        batch_ids = torch.arange(
            b * frames_per_sample, dtype=torch.float32, device=xs.device
        ).unsqueeze(1)
        box_t = torch.as_tensor(
            boxes[:, [1, 0, 3, 2]], dtype=torch.float32, device=xs.device
        )
        if frames_per_sample > 1:
            box_t = box_t.repeat_interleave(frames_per_sample, dim=0)
        rois = torch.cat([batch_ids, box_t], dim=1)
        out = roi_align(frames, rois, (out_h, out_w), 1.0, sampling_ratio, aligned=True)
        out = out.reshape(b, *lead_mid, *out.shape[-3:])
        return out.squeeze(1) if squeeze_ch else out

    def signature(self) -> tuple:
        interp_sig = (
            self._interp_modes[0]
            if len(set(self._interp_modes)) == 1
            else self._interp_modes
        )
        base = ("RandomResizedCrop", self.size, self.scale, self.ratio)
        return base if interp_sig == "bilinear" else (*base, interp_sig)


def _resized_shapes(size: int | tuple[int, int], shapes: np.ndarray) -> np.ndarray:
    """Output ``(height, width)`` per ``(N, 2)`` input shapes: ``size`` exactly, or the shorter edge set to ``size``.

    An integer ``size`` keeps the aspect ratio and truncates the longer edge, as ``torchvision`` does.
    """
    shapes = np.asarray(shapes, dtype=np.int64)
    if not isinstance(size, int):
        return np.broadcast_to(np.array(size, dtype=np.int64), shapes.shape).copy()
    height, width = shapes[:, 0], shapes[:, 1]
    longer = (size * np.maximum(height, width) / np.minimum(height, width)).astype(
        np.int64
    )
    return np.stack(
        [
            np.where(width <= height, longer, size),
            np.where(width <= height, size, longer),
        ],
        axis=1,
    )


@dataclass(frozen=True)
class Resize(Op):
    """Resize to ``size`` with per-field interpolation (``"bilinear"``, ``"nearest"``, or ``"bicubic"``).

    ``size=(h, w)`` gives exactly that shape. An integer ``size`` sets the *shorter* edge to ``size`` and scales the
    longer one to keep the aspect ratio (``Resize(256)`` turns 480x640 into 256x341, and a batch of images with
    different aspect ratios into outputs of different shapes, returned as a list), as ``torchvision``'s ``Resize`` does.
    Bilinear/bicubic converts uint8 input to float in [0, 1]; nearest preserves original dtype (for masks).
    """

    size: tuple[int, int] | int
    interpolation: str | Mapping[str, str] | Sequence[str] = field(
        default="bilinear", kw_only=True
    )
    source: str | tuple[str, ...] | None = field(default=None, kw_only=True)
    default_source = "image"
    modalities = ("image", "video")
    target: str | tuple[str, ...] | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        self._validate_keys()
        size = (
            int(self.size)
            if isinstance(self.size, int)
            else tuple(int(s) for s in self.size)
        )
        if isinstance(size, tuple) and len(size) == 1:
            size = size[0]
        if not isinstance(size, int) and len(size) != 2:
            raise ValueError(f"Resize size must be an int or (h, w), got {self.size!r}")
        if min(size if isinstance(size, tuple) else (size,)) < 1:
            raise ValueError(f"Resize size must be positive, got {self.size!r}")
        object.__setattr__(self, "size", size)
        modes = _normalize_interpolation(
            self.interpolation, self.sources, allowed=_VALID_INTERP
        )
        object.__setattr__(self, "_interp_modes", modes)

    def interpolation_for(self, key: str | None = None, idx: int = 0) -> str:
        modes: tuple[str, ...] = self._interp_modes
        if key is not None:
            for k, m in zip(self.sources, modes):
                if k == key:
                    return m
        return modes[idx] if idx < len(modes) else modes[0]

    def out_shape(self, params: dict[str, Any], shapes: np.ndarray) -> np.ndarray:
        return _resized_shapes(self.size, shapes)

    def _target(self, h: int, w: int) -> tuple[int, int]:
        out_h, out_w = _resized_shapes(self.size, np.array([[h, w]]))[0]
        return int(out_h), int(out_w)

    def apply(self, x, params, i, origin=None, *, key=None, interpolation=None):
        import torch
        import torch.nn.functional as F

        mode = (
            interpolation if interpolation is not None else self.interpolation_for(key)
        )
        out_h, out_w = self._target(x.shape[-2], x.shape[-1])

        if mode == "nearest":
            h_in, w_in = x.shape[-2], x.shape[-1]
            ys = (
                torch.floor(
                    (torch.arange(out_h, device=x.device, dtype=torch.float32) + 0.5)
                    * (h_in / out_h)
                )
                .long()
                .clamp(0, h_in - 1)
            )
            xs = (
                torch.floor(
                    (torch.arange(out_w, device=x.device, dtype=torch.float32) + 0.5)
                    * (w_in / out_w)
                )
                .long()
                .clamp(0, w_in - 1)
            )
            return x[..., ys[:, None], xs[None, :]]

        squeeze_ch = x.ndim == 2
        t = x[None] if squeeze_ch else x
        y = t.float().div(255) if not t.is_floating_point() else t.float()
        lead = y.shape[:-3]
        y = y.reshape(-1, *y.shape[-3:])
        y = F.interpolate(
            y, size=(out_h, out_w), mode=mode, antialias=True, align_corners=False
        )
        y = y.reshape(*lead, *y.shape[-3:])
        return y[0] if squeeze_ch else y

    def apply_batch_tensor(
        self, xs, params, origins=None, *, key=None, interpolation=None
    ):
        if not _is_torch_tensor(xs) or xs.shape[0] == 0:
            return super().apply_batch_tensor(
                xs, params, origins=origins, key=key, interpolation=interpolation
            )
        import torch
        import torch.nn.functional as F

        mode = (
            interpolation if interpolation is not None else self.interpolation_for(key)
        )
        out_h, out_w = self._target(xs.shape[-2], xs.shape[-1])
        if mode == "nearest":
            h_in, w_in = xs.shape[-2], xs.shape[-1]
            ys = (
                torch.floor(
                    (torch.arange(out_h, device=xs.device, dtype=torch.float32) + 0.5)
                    * (h_in / out_h)
                )
                .long()
                .clamp(0, h_in - 1)
            )
            xs_idx = (
                torch.floor(
                    (torch.arange(out_w, device=xs.device, dtype=torch.float32) + 0.5)
                    * (w_in / out_w)
                )
                .long()
                .clamp(0, w_in - 1)
            )
            return xs[..., ys[:, None], xs_idx[None, :]]

        squeeze_ch = xs.ndim == 3  # (B, H, W)
        t = xs.unsqueeze(1) if squeeze_ch else xs
        y = t.float().div(255) if not t.is_floating_point() else t.float()
        lead = y.shape[:-3]
        y = y.reshape(-1, *y.shape[-3:])
        y = F.interpolate(
            y, size=(out_h, out_w), mode=mode, antialias=True, align_corners=False
        )
        y = y.reshape(*lead, *y.shape[-3:])
        return y.squeeze(1) if squeeze_ch else y

    def signature(self) -> tuple:
        interp_sig = (
            self._interp_modes[0]
            if len(set(self._interp_modes)) == 1
            else self._interp_modes
        )
        base = ("Resize", self.size)
        return base if interp_sig == "bilinear" else (*base, interp_sig)


@dataclass(frozen=True)
class Flip(Op):
    """Mirror a spatial axis (default ``axis=-1``, horizontal flip) with probability ``p``.

    Commutes cleanly with downstream crops/resizes via backward ``regions()`` and forward ``out_origin()`` so
    ``Compose(Flip(), RandomResizedCrop(...))`` reads only the flipped crop.
    """

    p: float = 0.5
    axis: int = -1
    source: str | tuple[str, ...] | None = field(default=None, kw_only=True)
    default_source = "image"
    modalities = ("image", "video", "volume")
    target: str | tuple[str, ...] | None = field(default=None, kw_only=True)
    preserves_origin = True

    def __post_init__(self) -> None:
        self._validate_keys()

    def draw(
        self, rng: np.random.Generator, shapes: np.ndarray
    ) -> dict[str, np.ndarray]:
        return {"flip": rng.random(len(shapes)) < self.p}

    def regions(
        self, params: dict[str, Any], downstream: Regions, shapes: np.ndarray
    ) -> Regions:
        if downstream.num_boxes == 0:
            return downstream
        s_idx = downstream.sample_ids()
        flipped = params["flip"][s_idx]
        if not np.any(flipped):
            return downstream.clip(shapes)
        nd = downstream.ndim
        d = self.axis % nd
        boxes = downstream.boxes.copy()
        dim_size = shapes[s_idx[flipped], d]
        old_lo = boxes[flipped, d].copy()
        old_hi = boxes[flipped, nd + d].copy()
        boxes[flipped, d] = dim_size - old_hi
        boxes[flipped, nd + d] = dim_size - old_lo
        return Regions(boxes, downstream.offsets, kind=downstream.kind).clip(shapes)

    def out_origin(
        self,
        params: dict[str, Any],
        i: int,
        origin: np.ndarray | None,
        in_spatial: tuple[int, ...],
    ) -> np.ndarray | None:
        if origin is None or not params["flip"][i]:
            return origin
        orig = np.asarray(origin, dtype=np.int64).copy()
        nd = len(orig)
        d = self.axis % nd
        full_d = int(params["_in"][i, d])
        orig[d] = full_d - (orig[d] + int(in_spatial[d]))
        return orig

    def apply(self, x, params, i, origin=None, *, key=None, interpolation=None):
        return x.flip(self.axis) if params["flip"][i] else x

    def apply_batch_tensor(
        self, xs, params, origins=None, *, key=None, interpolation=None
    ):
        if not _is_torch_tensor(xs) or xs.shape[0] == 0:
            return super().apply_batch_tensor(
                xs, params, origins=origins, key=key, interpolation=interpolation
            )
        import torch

        flips = params["flip"]
        if not np.any(flips):
            return xs
        if np.all(flips):
            return xs.flip(self.axis)
        mask = _broadcast_batch_param(
            flips, xs.ndim, device=xs.device, dtype=torch.bool, name="flip"
        )
        return torch.where(mask, xs.flip(self.axis), xs)

    def signature(self) -> tuple:
        return ("Flip",) if self.axis == -1 else ("Flip", self.axis)
