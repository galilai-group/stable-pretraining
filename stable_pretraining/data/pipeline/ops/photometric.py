"""Photometric ops: color jitter, grayscale, solarize, blur, normalize."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Literal

import numpy as np

from ..regions import Regions
from .base import (
    Op,
    _broadcast_batch_param,
    _is_torch_tensor,
    _sizes,
    device_param,
    to_unit_float,
)


MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


@lru_cache(maxsize=64)
def _channel_constants(
    mean: tuple[float, ...], std: tuple[float, ...], dtype: Any, device: Any
):
    """``mean`` / ``std`` as 1D tensors on ``device``, built once: each fresh ``torch.tensor`` is a host-to-device copy."""
    import torch

    return torch.tensor(mean, dtype=dtype, device=device), torch.tensor(
        std, dtype=dtype, device=device
    )


@lru_cache(maxsize=64)
def _kernel_taps(size: int, dtype: Any, device: Any):
    """``arange(size)`` on ``device``, built once (a fill kernel launch per blur otherwise)."""
    import torch

    return torch.arange(size, dtype=dtype, device=device)


def _adjust_hue_torch(x, hue_factor: float | Any):
    """Pure-PyTorch RGB->HSV->RGB hue shift matching ``torchvision.transforms.functional.adjust_hue``."""
    import torch

    if isinstance(hue_factor, (int, float)) and hue_factor == 0.0:
        return x
    if x.shape[-3] != 3:
        return x
    r, g, b = x.unbind(dim=-3)
    maxc = torch.maximum(torch.maximum(r, g), b)
    minc = torch.minimum(torch.minimum(r, g), b)
    eqc = maxc == minc
    cr = maxc - minc
    ones = torch.ones_like(maxc)
    s = cr / torch.where(eqc, ones, maxc)
    cr_divisor = torch.where(eqc, ones, cr)
    rc = (maxc - r) / cr_divisor
    gc = (maxc - g) / cr_divisor
    bc = (maxc - b) / cr_divisor
    hr = (maxc == r) * (bc - gc)
    hg = ((maxc == g) & (maxc != r)) * (2.0 + rc - bc)
    hb = ((maxc != g) & (maxc != r)) * (4.0 + gc - rc)
    h = ((hr + hg + hb) / 6.0 + 1.0) % 1.0
    h = (h + hue_factor) % 1.0

    # HSV -> RGB
    i = torch.floor(h * 6.0)
    f = (h * 6.0) - i
    i = i.to(dtype=torch.int32)
    p = torch.clamp(maxc * (1.0 - s), 0.0, 1.0)
    q = torch.clamp(maxc * (1.0 - s * f), 0.0, 1.0)
    t = torch.clamp(maxc * (1.0 - s * (1.0 - f)), 0.0, 1.0)
    i = i % 6
    mask = i.unsqueeze(-3) == torch.arange(6, device=x.device, dtype=torch.int32).view(
        6, 1, 1
    )
    a1 = torch.stack((maxc, q, p, p, t, maxc), dim=-3)
    a2 = torch.stack((t, maxc, maxc, q, p, p), dim=-3)
    a3 = torch.stack((p, p, t, maxc, maxc, q), dim=-3)
    a4 = torch.stack((a1, a2, a3), dim=-4)
    return torch.einsum("...ijk, ...xijk -> ...xjk", mask.to(dtype=x.dtype), a4)


@dataclass(frozen=True)
class ColorJitter(Op):
    """Apply random brightness, contrast, saturation, hue, and optional grayscale.

    Applied with probability ``p`` (contrast pivoted on Rec.601 grayscale luma
    mean), followed by optional grayscale with probability ``gray_p``. Expects
    float inputs in ``[0, 1]``.

    ``contrast_pivot`` controls how the Rec.601 luma contrast mean is computed:

    - ``"image"`` (default, exact): mean over each full image / frame ``(H, W)``.
    - ``"view"`` (an approximation for sparse patches / multi-frame clips): mean over the visible view
      (kept patches when combined with ``PatchMask``, or all frames ``(T, H, W)`` for dense clips), enabling
      sparse partial MCU decoding even when ``contrast > 0``.
    """

    brightness: float = 0.4
    contrast: float = 0.4
    saturation: float = 0.2
    hue: float = 0.0
    p: float = 1.0
    gray_p: float = 0.0
    contrast_pivot: Literal["image", "view"] = field(default="image", kw_only=True)
    source: str | tuple[str, ...] | None = field(default=None, kw_only=True)
    default_source = "image"
    modalities = ("image", "video")
    target: str | tuple[str, ...] | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        self._validate_keys()
        if self.contrast_pivot not in ("image", "view"):
            raise ValueError(
                f"contrast_pivot must be 'image' or 'view', got {self.contrast_pivot!r}"
            )

    @property
    def pointwise(self) -> bool:
        return self.contrast == 0.0

    @property
    def preserves_origin(self) -> bool:
        return self.contrast == 0.0

    def draw(
        self, rng: np.random.Generator, shapes: np.ndarray
    ) -> dict[str, np.ndarray]:
        n = len(shapes)
        on = rng.random(n) < self.p
        f = [
            np.where(on, rng.uniform(1 - s, 1 + s, n), 1.0)
            for s in (self.brightness, self.contrast, self.saturation)
        ]
        out = {
            "jitter": np.stack(
                f + [(rng.random(n) < self.gray_p).astype(np.float64)], 1
            )
        }
        if self.hue > 0.0:
            out["hue"] = np.where(on, rng.uniform(-self.hue, self.hue, n), 0.0).astype(
                np.float64
            )
        return out

    def regions(
        self, params: dict[str, Any], downstream: Regions, shapes: np.ndarray
    ) -> Regions:
        # Zero-contrast jitter is strictly pointwise; contrast_pivot="view" only reads kept patches.
        if self.contrast == 0.0 or (
            self.contrast_pivot == "view" and downstream.kind == "sparse_patches"
        ):
            return downstream.clip(shapes)
        return Regions.full(shapes)

    def out_origin(self, params, i, origin, in_spatial):
        return origin if self.contrast == 0.0 else None

    def _contrast_mean(self, x, *, is_batched: bool, contrast_mask=None):
        luma = (
            0.299 * x[..., 0:1, :, :]
            + 0.587 * x[..., 1:2, :, :]
            + 0.114 * x[..., 2:3, :, :]
            if x.shape[-3] == 3
            else x.mean(dim=-3, keepdim=True)
        )
        if contrast_mask is not None:
            m = contrast_mask.to(device=luma.device, dtype=luma.dtype)
            while m.ndim < luma.ndim:
                m = m.unsqueeze(-3)
            reduce_dims = tuple(range(1 if is_batched else 0, luma.ndim))
            denom = (
                (m * (1.0 + 0.0 * luma))
                .sum(dim=reduce_dims, keepdim=True)
                .clamp(min=1.0)
            )
            return (luma * m).sum(dim=reduce_dims, keepdim=True) / denom
        if self.contrast_pivot == "view":
            reduce_dims = tuple(range(1 if is_batched else 0, luma.ndim))
            return luma.mean(dim=reduce_dims, keepdim=True)
        return luma.mean(dim=(-2, -1), keepdim=True)

    def apply(
        self,
        x,
        params,
        i,
        origin=None,
        *,
        key=None,
        interpolation=None,
        contrast_mask=None,
    ):
        j = params["jitter"][i]
        if not x.is_floating_point():
            x = x.float().div(255)

        def lum(y):
            return (
                0.299 * y[..., 0:1, :, :]
                + 0.587 * y[..., 1:2, :, :]
                + 0.114 * y[..., 2:3, :, :]
            )

        if j[0] != 1:
            x = (x * float(j[0])).clamp(0, 1)
        if j[1] != 1:
            mu = self._contrast_mean(x, is_batched=False, contrast_mask=contrast_mask)
            x = ((x - mu) * float(j[1]) + mu).clamp(0, 1)
        if j[2] != 1:
            lu = lum(x)
            x = ((x - lu) * float(j[2]) + lu).clamp(0, 1)
        if "hue" in params and params["hue"][i] != 0.0:
            x = _adjust_hue_torch(x, float(params["hue"][i]))
        return lum(x).expand_as(x) if j[3] else x

    def apply_batch_tensor(
        self,
        xs,
        params,
        origins=None,
        *,
        key=None,
        interpolation=None,
        contrast_mask=None,
    ):
        if not _is_torch_tensor(xs) or xs.shape[0] == 0:
            return super().apply_batch_tensor(
                xs, params, origins=origins, key=key, interpolation=interpolation
            )
        import torch

        x = xs if xs.is_floating_point() else xs.float().div(255)
        j = params["jitter"]
        jd = None

        def jit():
            nonlocal jd
            if jd is None:
                jd = device_param("jitter", j, device=x.device)
            return jd

        def lum(y):
            return (
                0.299 * y[..., 0:1, :, :]
                + 0.587 * y[..., 1:2, :, :]
                + 0.114 * y[..., 2:3, :, :]
            )

        def col(k, nd=x.ndim):
            return jit()[:, k].to(x.dtype).view(-1, *([1] * (nd - 1)))

        b_fac = j[:, 0]
        if np.any(b_fac != 1.0):
            bf = col(0)
            x = torch.where(bf != 1.0, (x * bf).clamp(0, 1), x)
        c_fac = j[:, 1]
        if np.any(c_fac != 1.0):
            cf = col(1)
            mu = self._contrast_mean(x, is_batched=True, contrast_mask=contrast_mask)
            x = torch.where(cf != 1.0, ((x - mu) * cf + mu).clamp(0, 1), x)
        s_fac = j[:, 2]
        if np.any(s_fac != 1.0):
            sf = col(2)
            lu = lum(x)
            x = torch.where(sf != 1.0, ((x - lu) * sf + lu).clamp(0, 1), x)
        if "hue" in params and np.any(params["hue"] != 0.0) and x.shape[-3] == 3:
            hue = params["hue"]
            hf = _broadcast_batch_param(
                hue, x.ndim - 1, device=x.device, dtype=x.dtype, name="hue"
            )
            nz = _broadcast_batch_param(hue, x.ndim, device=x.device, name="hue") != 0.0
            x = torch.where(nz, _adjust_hue_torch(x, hf), x)
        g_fac = j[:, 3]
        if np.any(g_fac != 0.0):
            gm = jit()[:, 3].view(-1, *([1] * (x.ndim - 1))) != 0.0
            x = torch.where(gm, lum(x).expand_as(x), x)
        return x

    def signature(self) -> tuple:
        base = (
            "ColorJitter",
            self.brightness,
            self.contrast,
            self.saturation,
            self.p,
            self.gray_p,
        )
        if self.hue != 0.0:
            base = (*base, self.hue)
        if self.contrast_pivot != "image":
            base = (*base, ("pivot", self.contrast_pivot))
        return base


@dataclass(frozen=True)
class Grayscale(Op):
    """Convert RGB to Rec.601 grayscale (preserving 3 channels) with probability ``p``."""

    p: float = 1.0
    source: str | tuple[str, ...] | None = field(default=None, kw_only=True)
    default_source = "image"
    modalities = ("image", "video")
    target: str | tuple[str, ...] | None = field(default=None, kw_only=True)
    pointwise = True
    preserves_origin = True

    def __post_init__(self) -> None:
        self._validate_keys()

    def draw(
        self, rng: np.random.Generator, shapes: np.ndarray
    ) -> dict[str, np.ndarray]:
        return {"gray": rng.random(len(shapes)) < self.p}

    def apply(self, x, params, i, origin=None, *, key=None, interpolation=None):
        if not params["gray"][i] or x.shape[-3] != 3:
            return x
        t = x if x.is_floating_point() else x.float()
        lum = (
            0.299 * t[..., 0:1, :, :]
            + 0.587 * t[..., 1:2, :, :]
            + 0.114 * t[..., 2:3, :, :]
        )
        out = lum.expand_as(t)
        return out if x.is_floating_point() else out.round().clamp(0, 255).to(x.dtype)

    def apply_batch_tensor(
        self, xs, params, origins=None, *, key=None, interpolation=None
    ):
        if not _is_torch_tensor(xs) or xs.shape[0] == 0 or xs.shape[-3] != 3:
            return (
                xs
                if _is_torch_tensor(xs)
                else super().apply_batch_tensor(
                    xs, params, origins=origins, key=key, interpolation=interpolation
                )
            )
        import torch

        gray = params["gray"]
        if not np.any(gray):
            return xs
        t = xs if xs.is_floating_point() else xs.float()
        lum = (
            0.299 * t[..., 0:1, :, :]
            + 0.587 * t[..., 1:2, :, :]
            + 0.114 * t[..., 2:3, :, :]
        )
        out = lum.expand_as(t)
        if not xs.is_floating_point():
            out = out.round().clamp(0, 255).to(xs.dtype)
        if np.all(gray):
            return out
        mask = _broadcast_batch_param(
            gray, xs.ndim, device=xs.device, dtype=torch.bool, name="gray"
        )
        return torch.where(mask, out, xs)

    def signature(self) -> tuple:
        return ("Grayscale", self.p)


def _uint8_level(threshold: float) -> int:
    """The smallest uint8 level whose ``level / 255`` is ``>= threshold``."""
    return math.ceil(threshold * 255 - 1e-6)


@dataclass(frozen=True)
class Solarize(Op):
    """Invert pixels ``>= threshold`` with probability ``p`` (``1 - x`` for float, ``255 - x`` for uint8).

    ``threshold`` is a fraction of the full range, in ``[0, 1]``, whatever the dtype: ``0.5`` inverts float pixels
    ``>= 0.5`` and uint8 pixels ``>= 128``, and uint8 level ``t`` is ``t / 255``. Every path (reference, batched, fused
    views on CPU / CUDA, JAX) reads it this way, so a threshold never turns into a no-op once an earlier op has
    converted uint8 to float.
    """

    threshold: float = 0.5
    p: float = 0.2
    source: str | tuple[str, ...] | None = field(default=None, kw_only=True)
    default_source = "image"
    modalities = ("image", "video")
    target: str | tuple[str, ...] | None = field(default=None, kw_only=True)
    pointwise = True
    preserves_origin = True

    def __post_init__(self) -> None:
        self._validate_keys()
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError(
                f"Solarize threshold is a fraction of the full range in [0, 1], got {self.threshold!r}; "
                "for a uint8 level such as 128 pass 128 / 255"
            )

    def draw(
        self, rng: np.random.Generator, shapes: np.ndarray
    ) -> dict[str, np.ndarray]:
        return {"solarize": rng.random(len(shapes)) < self.p}

    def apply(self, x, params, i, origin=None, *, key=None, interpolation=None):
        import torch

        if not params["solarize"][i]:
            return x
        if x.is_floating_point():
            return torch.where(x >= self.threshold, 1.0 - x, x)
        return torch.where(x >= _uint8_level(self.threshold), 255 - x, x)

    def apply_batch_jax(self, xs, params):
        from ..kernels.jax import require_jax

        _, jnp = require_jax()
        sol = params["solarize"]
        if not np.any(sol):
            return xs
        on = jnp.asarray(sol).reshape((-1,) + (1,) * (xs.ndim - 1))
        if jnp.issubdtype(xs.dtype, jnp.floating):
            return jnp.where(on & (xs >= self.threshold), 1.0 - xs, xs)
        return jnp.where(on & (xs >= _uint8_level(self.threshold)), 255 - xs, xs)

    def apply_batch_tensor(
        self, xs, params, origins=None, *, key=None, interpolation=None
    ):
        if not _is_torch_tensor(xs) or xs.shape[0] == 0:
            return super().apply_batch_tensor(
                xs, params, origins=origins, key=key, interpolation=interpolation
            )
        from ..kernels.trailing import array_kind

        if array_kind(xs) == "jax":
            return self.apply_batch_jax(xs, params)
        import torch

        sol = params["solarize"]
        if not np.any(sol):
            return xs
        if self.threshold == 0.0 and (
            xs.is_floating_point() or xs.dtype == torch.uint8
        ):
            from . import _pixel

            return _pixel.invert(xs, sol, "solarize")
        mask = _broadcast_batch_param(
            sol, xs.ndim, device=xs.device, dtype=torch.bool, name="solarize"
        )
        if xs.is_floating_point():
            return torch.where(mask & (xs >= self.threshold), 1.0 - xs, xs)
        return torch.where(mask & (xs >= _uint8_level(self.threshold)), 255 - xs, xs)

    def signature(self) -> tuple:
        return ("Solarize", self.threshold, self.p)


def _blur_active_idx(sigmas: np.ndarray) -> np.ndarray:
    return np.flatnonzero(sigmas > 0.0)


@dataclass(frozen=True)
class GaussianBlur(Op):
    """Separable 2D Gaussian blur (two 1D ``F.conv2d`` passes) with probability ``p``."""

    kernel_size: int | tuple[int, int] = 23
    sigma: float | tuple[float, float] = (0.1, 2.0)
    p: float = 1.0
    source: str | tuple[str, ...] | None = field(default=None, kw_only=True)
    default_source = "image"
    modalities = ("image", "video")
    target: str | tuple[str, ...] | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        self._validate_keys()
        ks = _sizes(self.kernel_size, 2)
        if any(k <= 0 or k % 2 == 0 for k in ks):
            raise ValueError(
                f"kernel_size must be positive odd integer(s), got {self.kernel_size}"
            )
        object.__setattr__(
            self,
            "kernel_size",
            ks if not isinstance(self.kernel_size, int) else int(self.kernel_size),
        )
        if isinstance(self.sigma, (int, float)):
            object.__setattr__(self, "sigma", float(self.sigma))
        else:
            object.__setattr__(
                self, "sigma", (float(self.sigma[0]), float(self.sigma[1]))
            )

    def draw(
        self, rng: np.random.Generator, shapes: np.ndarray
    ) -> dict[str, np.ndarray]:
        n = len(shapes)
        on = rng.random(n) < self.p
        if isinstance(self.sigma, float):
            sig = np.full(n, self.sigma, dtype=np.float32)
        else:
            sig = rng.uniform(self.sigma[0], self.sigma[1], n).astype(np.float32)
        return {"sigma": np.where(on, sig, 0.0).astype(np.float32)}

    def apply(self, x, params, i, origin=None, *, key=None, interpolation=None):
        import torch
        import torch.nn.functional as F

        sig = float(params["sigma"][i])
        if sig <= 0.0:
            return x
        kh, kw = _sizes(self.kernel_size, 2)
        lead = x.shape[:-3]
        t = x.reshape(-1, *x.shape[-3:])
        t = t.float() if t.is_floating_point() else t.float().div(255)
        c, h, w = t.shape[-3:]

        def _kernel_1d(k: int) -> torch.Tensor:
            coords = torch.arange(k, dtype=t.dtype, device=t.device) - (k - 1) / 2.0
            g = torch.exp(-0.5 * (coords / sig) ** 2)
            return g / g.sum()

        ky = _kernel_1d(kh).view(1, 1, kh, 1).expand(c, 1, kh, 1)
        kx = _kernel_1d(kw).view(1, 1, 1, kw).expand(c, 1, 1, kw)
        py, px = kh // 2, kw // 2
        pad_mode = "reflect" if (h > py and w > px) else "replicate"
        y = F.pad(t, (px, px, py, py), mode=pad_mode)
        y = F.conv2d(y, ky, groups=c)
        y = F.conv2d(y, kx, groups=c)
        return y.reshape(*lead, *y.shape[-3:])

    def device_arrays(self, params):
        arrays = super().device_arrays(params)
        sigmas = params["sigma"]
        if np.any(sigmas > 0.0) and not np.all(sigmas > 0.0):
            arrays["active_idx"] = _blur_active_idx(sigmas)
        return arrays

    def apply_batch_tensor(
        self, xs, params, origins=None, *, key=None, interpolation=None
    ):
        if not _is_torch_tensor(xs) or xs.shape[0] == 0:
            return super().apply_batch_tensor(
                xs, params, origins=origins, key=key, interpolation=interpolation
            )
        import torch
        import torch.nn.functional as F

        sigmas = params["sigma"]
        active = sigmas > 0.0
        if not np.any(active):
            return xs
        kh, kw = _sizes(self.kernel_size, 2)
        lead_mid = xs.shape[1:-3]
        frames_per_sample = int(np.prod(lead_mid)) if lead_mid else 1
        c, h, w = xs.shape[-3:]
        t = xs.float() if xs.is_floating_point() else xs.float().div(255)

        if xs.device.type == "cpu":
            from ..kernels.views.cpu import gaussian_blur

            y = gaussian_blur(
                t.reshape(-1, c, h, w), np.repeat(sigmas, frames_per_sample), (kh, kw)
            )
            if y is not None:
                return y.reshape(xs.shape)

        all_active = bool(np.all(active))
        sig_all = device_param("sigma", sigmas, device=xs.device, dtype=t.dtype)
        if all_active:
            sub = t
            sig_t = sig_all
        else:
            active_idx = device_param(
                "active_idx",
                _blur_active_idx(sigmas),
                device=xs.device,
                dtype=torch.long,
            )
            sub = t.index_select(0, active_idx)
            sig_t = sig_all.index_select(0, active_idx)

        b_act = sub.shape[0]
        flat = sub.reshape(b_act * frames_per_sample, c, h, w)
        if frames_per_sample > 1:
            sig_t = sig_t.repeat_interleave(frames_per_sample)
        n_f = len(sig_t)

        cy = _kernel_taps(kh, t.dtype, xs.device).unsqueeze(0) - (kh - 1) / 2.0
        gy = torch.exp(-0.5 * (cy / sig_t.unsqueeze(1)) ** 2)
        gy = gy / gy.sum(dim=1, keepdim=True)
        ky = gy.unsqueeze(1).expand(n_f, c, kh).reshape(n_f * c, 1, kh, 1)

        cx = _kernel_taps(kw, t.dtype, xs.device).unsqueeze(0) - (kw - 1) / 2.0
        gx = torch.exp(-0.5 * (cx / sig_t.unsqueeze(1)) ** 2)
        gx = gx / gx.sum(dim=1, keepdim=True)
        kx = gx.unsqueeze(1).expand(n_f, c, kw).reshape(n_f * c, 1, 1, kw)

        py, px = kh // 2, kw // 2
        pad_mode = "reflect" if (h > py and w > px) else "replicate"
        y = F.pad(flat, (px, px, py, py), mode=pad_mode).reshape(
            1, n_f * c, h + 2 * py, w + 2 * px
        )
        y = F.conv2d(y, ky, groups=n_f * c)
        y = F.conv2d(y, kx, groups=n_f * c)
        y = y.reshape(b_act, *lead_mid, c, h, w)
        if all_active:
            return y
        out = t.clone()
        out.index_copy_(0, active_idx, y)
        return out

    def signature(self) -> tuple:
        return ("GaussianBlur", _sizes(self.kernel_size, 2), self.sigma, self.p)


@dataclass(frozen=True)
class Normalize(Op):
    """``(x - mean) / std`` per channel (or scalar across all elements for 1-channel/volumetric data).

    ``uint8`` input is 8-bit image data and is scaled to ``[0, 1]`` first, as every resampling op and the fused view
    kernels do, so ``Normalize(0.5, 0.5)`` maps a uint8 image to ``[-1, 1]``; other integer dtypes are cast unscaled.
    """

    mean: tuple[float, ...] | float = field(default=MEAN)
    std: tuple[float, ...] | float = field(default=STD)
    channel_axis: int = field(default=-3, kw_only=True)
    source: str | tuple[str, ...] | None = field(default=None, kw_only=True)
    default_source = "image"
    modalities = ("image", "video", "volume")
    target: str | tuple[str, ...] | None = field(default=None, kw_only=True)
    pointwise = True
    preserves_origin = True

    def __post_init__(self) -> None:
        self._validate_keys()
        m = (
            (float(self.mean),)
            if isinstance(self.mean, (int, float))
            else tuple(float(v) for v in self.mean)
        )
        s = (
            (float(self.std),)
            if isinstance(self.std, (int, float))
            else tuple(float(v) for v in self.std)
        )
        if len(m) != len(s):
            raise ValueError(f"mean length {len(m)} must match std length {len(s)}")
        object.__setattr__(self, "mean", m)
        object.__setattr__(self, "std", s)

    def apply(self, x, params, i, origin=None, *, key=None, interpolation=None):
        t = to_unit_float(x)
        if len(self.mean) == 1:
            return (t - self.mean[0]).div_(self.std[0])
        shape = [1] * t.ndim
        ax = self.channel_axis % t.ndim
        shape[ax] = len(self.mean)
        m, s = _channel_constants(self.mean, self.std, t.dtype, t.device)
        return (t - m.view(*shape)).div_(s.view(*shape))

    def apply_batch_tensor(
        self, xs, params, origins=None, *, key=None, interpolation=None
    ):
        if _is_torch_tensor(xs):
            return self.apply(xs, params, 0)
        return super().apply_batch_tensor(
            xs, params, origins=origins, key=key, interpolation=interpolation
        )

    def signature(self) -> tuple:
        return ("Normalize", self.mean, self.std)
