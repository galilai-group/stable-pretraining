"""Torch kernels of the image augmentations, on batched ``(B, C, H, W)`` tensors on any device.

``kernels.jax.augment`` has the same functions with the same signatures, so each op in :mod:`.augment` is written once
against either module. Per-sample parameters arrive as NumPy arrays drawn before decode; ``rows`` / ``device_param``
move them to the device, reusing a staged copy when a batch stager provided one.

Pixels are ``uint8`` (levels ``0..255``) or floating point (``[0, 1]``) and keep their dtype. As in
``torchvision.transforms.v2.functional``, integer results are truncated by the dtype cast, resampling rounds, and
float images are binned to 8 bits for equalization.
"""

from __future__ import annotations

import functools
import math

import numpy as np
import torch
import torch.nn.functional as F

from .base import _broadcast_batch_param, device_param


def _bound(x) -> float:
    return 1.0 if x.is_floating_point() else 255.0


def _levels(x):
    """``x`` as floats in its own scale (``uint8`` stays ``0..255``)."""
    return x if x.is_floating_point() else x.float()


def _cast(y, like):
    return y if like.is_floating_point() else y.to(like.dtype)


def rows(arr, x, name: str | None = None, dtype=None):
    """A per-sample ``(B,)`` array as a ``(B, 1, 1, 1)`` tensor on ``x``'s device."""
    arr = arr if isinstance(arr, torch.Tensor) else np.asarray(arr)
    return _broadcast_batch_param(arr, x.ndim, device=x.device, dtype=dtype, name=name)


def select(on, new, old, name: str | None = "on"):
    """``new`` for the samples with ``on`` set, ``old`` for the rest."""
    return torch.where(rows(on, old, name, torch.bool), new, old)


def take(x, idx):
    return x.index_select(0, device_param(None, idx, device=x.device, dtype=torch.long))


def put(x, idx, values, *, inplace: bool = False):
    """``x`` with the samples ``idx`` replaced by ``values``; written into ``x`` itself when ``inplace``."""
    idx = device_param(None, idx, device=x.device, dtype=torch.long)
    return (x.index_copy_ if inplace else x.index_copy)(0, idx, values.to(x.dtype))


def copy(x):
    return x.clone()


def lift(arr, like):
    """The host array ``arr`` on ``like``'s device, in one upload."""
    return device_param(None, arr, device=like.device)


def fuses_randaugment(x) -> bool:
    """Whether :func:`fused_randaugment` takes ``x``."""
    from ..kernels import image_triton

    return x.shape[1] in (1, 3) and image_triton.usable(x)


def fused_randaugment(x, meta, interpolation: str, fill, bits: int, threshold: float):
    """Run each ``RandAugment`` round as two Triton launches.

    ``meta`` is the host ``(B, rounds, 8)`` array of ``(op, factor, 2x3 matrix)``
    uploaded once to the device unless already staged. See
    ``kernels.image_triton.randaugment``.
    """
    from ..kernels import image_triton

    device_meta = device_param("meta", meta, device=x.device, dtype=torch.float32)
    return image_triton.randaugment(
        x, device_meta, meta[..., 0], interpolation, fill, bits, threshold
    )


def block_images(x, block_bytes: int | None) -> int:
    """Choose how many images of ``x`` to process per cache-resident chunk.

    Returns the full batch on device; on CPU returns enough images to fit roughly
    ``block_bytes`` of float32 pixels so multi-step ops stay in cache and avoid
    repeated large allocations.
    """
    if block_bytes is None or x.device.type != "cpu":
        return len(x)
    return max(1, block_bytes // (math.prod(x.shape[1:]) * 4))


def chunk_params(params, a: int, b: int, n: int):
    """``params`` of a batch of ``n`` images cut to the images ``a:b``: every per-sample array is sliced."""
    return {
        k: v[a:b] if isinstance(v, np.ndarray) and v.ndim and len(v) == n else v
        for k, v in params.items()
    }


def blocked(xs, params, run, block_bytes: int | None):
    """``run(images, params)`` on a CPU batch in chunks of about ``block_bytes`` of float32 pixels, joined into one batch.

    Devices keep the whole batch, which is what they want.
    """
    n = len(xs)
    step = block_images(xs, block_bytes)
    if n <= step:
        return run(xs, params)
    chunks, outs = [], []
    for a in range(0, n, step):
        chunks.append(xs[a : a + step])
        outs.append(run(chunks[-1], chunk_params(params, a, a + step, n)))
    return xs if all(o is c for o, c in zip(outs, chunks)) else torch.cat(outs)


def _factor(f, x):
    return (
        float(f)
        if np.ndim(f) == 0
        else rows(
            f, x, dtype=torch.float64 if x.dtype == torch.float64 else torch.float32
        )
    )


def _gray(x):
    if x.shape[1] == 3:
        r, g, b = x.unbind(1)
        return (0.2989 * r + 0.587 * g + 0.114 * b).unsqueeze(1)
    return x.mean(1, keepdim=True)


def _blend(a, b, ratio, bound):
    return (a * ratio + b * (1.0 - ratio)).clamp(0, bound)


def brightness(x, f):
    return _cast((_levels(x) * _factor(f, x)).clamp(0, _bound(x)), x)


def contrast(x, f):
    xf = _levels(x)
    gray = _gray(xf)
    gray = gray if x.is_floating_point() else gray.floor()
    return _cast(
        _blend(xf, gray.mean((1, 2, 3), keepdim=True), _factor(f, x), _bound(x)), x
    )


def saturation(x, f):
    xf = _levels(x)
    gray = _gray(xf)
    gray = gray if x.is_floating_point() else gray.floor()
    return _cast(_blend(xf, gray, _factor(f, x), _bound(x)), x)


@functools.lru_cache(maxsize=16)
def _blur_kernel(dtype, device):
    kernel = torch.full((3, 3), 1.0 / 13.0, dtype=dtype, device=device)
    kernel[1, 1] = 5.0 / 13.0
    return kernel


def sharpness(x, f):
    """Blend with the 3x3 ``[[1, 1, 1], [1, 5, 1], [1, 1, 1]] / 13`` blur; the one-pixel border keeps its value."""
    c, h, w = x.shape[1:]
    if h <= 2 or w <= 2:
        return x
    xf = _levels(x)
    inner = xf[..., 1:-1, 1:-1]
    if (
        x.device.type == "cpu"
    ):  # shifted sums are 3x faster than a grouped conv on CPU, cuDNN is faster on CUDA
        rowsum = xf[..., :-2] + xf[..., 1:-1] + xf[..., 2:]
        blur = (
            (rowsum[..., :-2, :] + rowsum[..., 1:-1, :] + rowsum[..., 2:, :])
            .add_(inner, alpha=4.0)
            .mul_(1.0 / 13.0)
        )
    else:
        blur = F.conv2d(
            xf, _blur_kernel(xf.dtype, x.device).expand(c, 1, 3, 3), groups=c
        )
    blur = blur if x.is_floating_point() else blur.round_()
    out = xf.clone()
    out[..., 1:-1, 1:-1] = torch.lerp(blur, inner, _factor(f, x))
    return _cast(out.clamp_(0, _bound(x)), x)


def autocontrast(x):
    """Stretch each channel of each image to the full range; a constant channel is left as it is."""
    lo, hi = (
        _levels(x.amin((2, 3), keepdim=True)),
        _levels(x.amax((2, 3), keepdim=True)),
    )
    flat = hi == lo
    scale = torch.where(flat, torch.ones_like(hi), (hi - lo) * (1.0 / _bound(x)))
    out = _levels(x) - torch.where(flat, torch.zeros_like(lo), lo)
    return _cast(out.div_(scale).clamp_(0, _bound(x)), x)


def solarize(x, threshold: float):
    """Invert the pixels at or above ``threshold``, a fraction of the full range."""
    return torch.where(
        x >= threshold * _bound(x), (1.0 - x) if x.is_floating_point() else (255 - x), x
    )


def invert(x, on, name: str | None = None):
    """The samples with ``on`` set inverted (``1 - x`` / ``255 - x``), in one pass over the batch."""
    flip = rows(on, x, name, torch.bool)
    if x.is_floating_point():
        flip = flip.to(x.dtype)
        return torch.addcmul(flip, x, 1 - 2 * flip)
    return x ^ (flip.to(torch.uint8) * 255)


def posterize(x, bits: int):
    """Keep the ``bits`` most significant bits of each pixel."""
    if x.is_floating_point():
        levels = 1 << bits
        return (x * levels).floor().clamp(0, levels - 1) / levels
    return x if bits >= 8 else x & (((1 << bits) - 1) << (8 - bits))


def equalize(x):
    """Histogram equalization of every channel of every image, with PIL's lookup table."""
    b, c, h, w = x.shape
    planes = b * c
    levels = x if not x.is_floating_point() else (x * 255.999).to(torch.uint8)
    cpu = x.device.type == "cpu"
    wide = (
        torch.int32 if cpu else torch.long
    )  # CPU bincount takes int32; CUDA scatter_add_ takes int64 only
    offset = torch.arange(0, planes * 256, 256, dtype=wide, device=x.device)
    index = levels.reshape(planes, h * w).to(wide).add_(offset[:, None]).view(-1)
    if cpu:
        hist = torch.bincount(index, minlength=planes * 256)
    else:  # on CUDA bincount reads back the largest bin to size its output, a host sync
        hist = torch.zeros(planes * 256, dtype=torch.long, device=x.device)
        hist.scatter_add_(
            0,
            index,
            torch.ones(1, dtype=torch.long, device=x.device).expand(index.numel()),
        )
    hist = hist.view(planes, 256)
    cum = hist.cumsum(1)
    step = (h * w - hist.gather(1, cum.argmax(1, keepdim=True))) // 255
    lut = F.pad(((cum[:, :-1] + step // 2) // step.clamp(min=1)).clamp(0, 255), (1, 0))
    identity = torch.arange(256, device=x.device).expand(planes, 256)
    lut = torch.where(step != 0, lut, identity).to(torch.uint8)
    out = lut.view(-1).index_select(0, index).view(b, c, h, w)
    return out if not x.is_floating_point() else out.to(x.dtype) / 255.0


@functools.lru_cache(maxsize=64)
def _constant(values: tuple, device, dtype):
    """A small constant tensor, kept per ``(values, device, dtype)``: building one on a GPU is a blocking copy."""
    return torch.tensor(values, device=device, dtype=dtype)


_WARP_DTYPES = ("uint8", "float16", "bfloat16", "float32")


def warp(
    x,
    matrix,
    interpolation: str = "bilinear",
    fill=(0.0,),
    name: str | None = "matrix",
    projective=False,
):
    """Resample every image through its ``(3, 3)`` ``matrix``, which maps output pixel coordinates to input ones.

    Coordinates are pixel-centre units with the origin at the image centre. Pixels sampled from outside the image take
    ``fill`` (a fraction of full range, one value or one per channel), blended in by coverage when bilinear. The last
    row of an affine ``matrix`` is ``(0, 0, 1)``; set ``projective`` when it is not. With Triton the whole warp is one
    kernel (see ``kernels.image_triton.warp``); otherwise, and whenever the warp must be differentiable or traced by
    ``torch.compile``, it is ``grid_sample`` and a coverage blend.
    """
    from ..kernels import image_triton

    differentiable = x.requires_grad and torch.is_grad_enabled()
    if not (differentiable or torch.compiler.is_compiling()) and image_triton.usable(
        x, _WARP_DTYPES
    ):
        return image_triton.warp(
            x,
            device_param(
                name, matrix, device=x.device, dtype=torch.float32
            ).contiguous(),
            _constant(tuple(fill), x.device, torch.float32),
            interpolation == "nearest",
            projective,
        )
    b, c, h, w = x.shape
    dt = x.dtype if x.dtype in (torch.float32, torch.float64) else torch.float32
    dev = x.device
    m = device_param(name, matrix, device=dev, dtype=dt)
    if projective:
        ys = torch.arange(h, device=dev, dtype=dt) - (h - 1) / 2
        xs = torch.arange(w, device=dev, dtype=dt) - (w - 1) / 2
        base = torch.stack(
            (
                xs.expand(h, w),
                ys[:, None].expand(h, w),
                torch.ones(h, w, device=dev, dtype=dt),
            ),
            -1,
        )
        pts = base.reshape(1, h * w, 3) @ m.transpose(1, 2)
        scale = _constant((w / 2, h / 2), dev, dt)
        grid = (pts[..., :2] / pts[..., 2:] / scale).reshape(b, h, w, 2)
    else:
        to_unit = _constant(((1, h / w, 2 / w), (w / h, 1, 2 / h)), dev, dt)
        grid = F.affine_grid(m[:, :2] * to_unit, (b, c, h, w), align_corners=False)
    out = F.grid_sample(
        _levels(x).to(dt),
        grid,
        mode=interpolation,
        padding_mode="zeros",
        align_corners=False,
    )
    cover = F.grid_sample(
        torch.ones(b, 1, h, w, device=dev, dtype=dt),
        grid,
        mode=interpolation,
        align_corners=False,
    )
    fill_t = _constant(tuple(fill), dev, dt).view(1, -1, 1, 1) * _bound(x)
    inside = (cover >= 0.5).to(dt) if interpolation == "nearest" else cover
    out = torch.lerp(fill_t, out, inside) if any(fill) else out.mul_(inside)
    if x.is_floating_point():
        return out.to(x.dtype)
    return out.round_().clamp_(0, 255).to(x.dtype)


def erase(x, box, value, seed=None):
    """Replace each image's ``(top, left, height, width)`` ``box`` with ``value``.

    ``value`` is a fraction of full range (scalar or per-channel), or ``None``
    for standard-normal noise drawn from the per-sample ``seed``.
    """
    from ..timeseries import _stateless_randn

    b, c, h, w = x.shape
    if b == 1 and value is not None:
        top, left, height, width = (int(v) for v in box[0])
        fill = torch.tensor(value, device=x.device, dtype=torch.float32).view(
            1, -1, 1, 1
        ) * _bound(x)
        out = x.clone()
        out[..., top : top + height, left : left + width] = (
            fill if x.is_floating_point() else fill.round()
        ).to(x.dtype)
        return out
    bx = device_param("box", box, device=x.device, dtype=torch.long)
    row = torch.arange(h, device=x.device).view(1, h, 1)
    col = torch.arange(w, device=x.device).view(1, 1, w)
    top, left = bx[:, 0].view(b, 1, 1), bx[:, 1].view(b, 1, 1)
    mask = (
        (row >= top)
        & (row < top + bx[:, 2].view(b, 1, 1))
        & (col >= left)
        & (col < left + bx[:, 3].view(b, 1, 1))
    )
    if value is None:
        noise = _stateless_randn(
            tuple(x.shape),
            device_param("seed", seed, device=x.device, dtype=torch.long),
            device=x.device,
            dtype=torch.float32,
        )
        new = noise if x.is_floating_point() else (noise.clamp(0, 1) * 255).round()
    else:
        new = torch.tensor(value, device=x.device, dtype=torch.float32).view(
            1, -1, 1, 1
        ) * _bound(x)
        new = new if x.is_floating_point() else new.round()
    return torch.where(mask.unsqueeze(1), new.to(x.dtype), x)


def permute_channels(x, seed, on=None):
    """Reorder the channels of the images with ``on`` set (all when ``None``) by a random permutation derived from their ``seed``.

    The permutation of an image is the stable argsort of the stateless uniform hashes of its seed. With Triton it is one
    kernel that hashes, ranks and copies. Without, the permutations are worked out on the host (a ``(B, C)`` tensor of
    hashes) and the pixels move in one row gather with a single small upload: no per-pixel index tensor, no device-side
    hashing or sorting.
    """
    from ..kernels import image_triton
    from ..timeseries import _stateless_uniform

    b, c = x.shape[:2]
    if c <= 16 and image_triton.usable(x):
        seeds = device_param("seed", seed, device=x.device, dtype=torch.long)
        flags = None if on is None else device_param("on", on, device=x.device)
        if flags is not None and flags.dtype == torch.bool:
            flags = flags.view(torch.uint8)
        return image_triton.permute_channels(x, seeds, flags)
    cpu = torch.device("cpu")
    u = _stateless_uniform(
        (b, c),
        torch.as_tensor(np.asarray(seed), dtype=torch.long),
        device=cpu,
        dtype=torch.float32,
    )
    order = u.argsort(dim=1, stable=True)
    if on is not None:
        order = torch.where(
            torch.as_tensor(np.asarray(on)).view(b, 1), order, torch.arange(c)
        )
    rows = (order + torch.arange(0, b * c, c).view(b, 1)).view(-1)
    picked = x.reshape(b * c, -1).index_select(
        0, device_param(None, rows, device=x.device, dtype=torch.long)
    )
    return picked.view(x.shape)
