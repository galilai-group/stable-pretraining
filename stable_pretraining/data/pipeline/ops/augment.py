"""Image augmentations matching ``torchvision.transforms.v2``.

Covers erasing, inversion, posterize, equalize, autocontrast, sharpness, and
channel permutation.

Every op is one class. It draws its per-sample parameters with NumPy before any pixel is touched, then runs on a batch of
``(B, C, H, W)`` ``uint8`` or float ``[0, 1]`` tensors on CPU or CUDA (``_pixel``) or on a ``jax.Array``
(``kernels.jax.augment``); one sample goes through the same code as a batch of one.

Values that are pixel levels in ``torchvision`` (``fill``, erasing ``value``) are fractions of the full range in
``[0, 1]`` here, on every dtype, as in :class:`~stable_pretraining.data.pipeline.Solarize`: ``128 / 255`` is mid-grey whether
an earlier op has turned the ``uint8`` pixels into floats or not.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, fields
from typing import Any, Literal

import numpy as np

from .base import CPU_BLOCK_BYTES, Op
from .photometric import Solarize


def unit_fraction(value: Any, name: str) -> tuple[float, ...]:
    """``value`` (one number or one per channel) as a tuple of fractions of the full pixel range."""
    vals = (float(value),) if np.ndim(value) == 0 else tuple(float(v) for v in value)
    if not vals or any(not 0.0 <= v <= 1.0 for v in vals):
        raise ValueError(
            f"{name} is a fraction of the full pixel range in [0, 1], got {value!r}; for a uint8 level such as 128 "
            "pass 128 / 255"
        )
    return vals


def probability(p: float) -> float:
    if not 0.0 <= float(p) <= 1.0:
        raise ValueError(f"p must be in [0, 1], got {p}")
    return float(p)


def pair(value: Any, name: str, *, symmetric: bool = False) -> tuple[float, float]:
    """``(low, high)`` from a number (``(-v, v)`` when ``symmetric``) or a 2-sequence."""
    if np.ndim(value) == 0:
        if not symmetric or value < 0:
            raise ValueError(
                f"{name} must be a (min, max) pair{' or a non-negative number' if symmetric else ''}"
            )
        return (-float(value), float(value))
    if len(value) != 2 or value[0] > value[1]:
        raise ValueError(f"{name} must be (min, max) with min <= max, got {value!r}")
    return (float(value[0]), float(value[1]))


@dataclass(frozen=True)
class _ImageOp(Op):
    """An image op that is written once against ``_pixel`` (torch) and ``kernels.jax.augment`` (JAX).

    Subclasses define ``draw`` and ``_run(ns, xs, params)``, where ``ns`` is either module. A sample is a ``(C, H, W)``
    tensor and a batch ``(B, C, H, W)``; the JAX layout is channels-first as well.
    """

    source: str | tuple[str, ...] | None = field(default=None, kw_only=True)
    target: str | tuple[str, ...] | None = field(default=None, kw_only=True)
    default_source = "image"
    modalities = ("image",)
    block_bytes = CPU_BLOCK_BYTES

    def __post_init__(self) -> None:
        self._validate_keys()

    def _run(self, ns, xs, params):
        raise NotImplementedError

    def _channel_values(self) -> tuple[float, ...]:
        """Per-channel constants the op carries (a fill or erase value); more than one must match the channel count."""
        return ()

    def apply(self, x, params, i, origin=None, *, key=None, interpolation=None):
        if _kind(x) is None:
            raise TypeError(
                f"{type(self).__name__} takes a torch.Tensor or jax.Array, got {type(x).__name__}"
            )
        row = {
            k: v[i : i + 1] if isinstance(v, np.ndarray) and v.ndim >= 1 else v
            for k, v in params.items()
        }
        return self.apply_batch_tensor(x[None], row)[0]

    def apply_batch_tensor(
        self, xs, params, origins=None, *, key=None, interpolation=None
    ):
        kind = _kind(xs)
        if kind is None:
            return super().apply_batch_tensor(
                xs, params, origins=origins, key=key, interpolation=interpolation
            )
        if xs.ndim != 4:
            raise ValueError(
                f"{type(self).__name__} takes (B, C, H, W) images, got shape {tuple(xs.shape)}"
            )
        if len(xs) == 0:
            return xs
        values = self._channel_values()
        if len(values) > 1 and len(values) != xs.shape[1]:
            raise ValueError(
                f"{type(self).__name__} got {len(values)} per-channel values for {xs.shape[1]} channels"
            )
        if kind == "jax":
            return self.apply_batch_jax(xs, params)
        import torch

        from . import _pixel

        if not (xs.is_floating_point() or xs.dtype == torch.uint8):
            raise TypeError(
                f"{type(self).__name__} takes uint8 or floating-point pixels, got {xs.dtype}"
            )
        return _pixel.blocked(
            xs, params, lambda part, sub: self._run(_pixel, part, sub), self.block_bytes
        )

    def apply_batch_jax(self, xs, params):
        from ..kernels.jax import augment

        return self._run(augment, xs, params)

    def signature(self) -> tuple:
        return (
            type(self).__name__,
            *(
                getattr(self, f.name)
                for f in fields(self)
                if f.name not in ("source", "target")
            ),
        )


def _kind(x: Any) -> str | None:
    from ..kernels.trailing import array_kind

    return array_kind(x)


def apply_to(ns, xs, on, fn):
    """``fn(sub_batch, rows)`` on the samples with ``on`` set, the rest unchanged; ``rows`` is ``None`` for all of them.

    Costly ops go through here so a sample that is not drawn costs nothing.
    """
    if on.all():
        return fn(xs, None)
    if not on.any():
        return xs
    rows = np.flatnonzero(on)
    return ns.put(xs, rows, fn(ns.take(xs, rows), rows))


@dataclass(frozen=True)
class RandomErasing(_ImageOp):
    """With probability ``p``, replace a random rectangle by ``value``.

    The rectangle covers a fraction of the image drawn from ``scale`` with an aspect ratio drawn log-uniformly from
    ``ratio`` (``torchvision``'s ten attempts; an image where none fits is left alone). ``value`` is a fraction of the
    full range (see the module docstring), a tuple with one per channel, or ``"random"`` for standard-normal noise.
    """

    p: float = 0.5
    scale: tuple[float, float] = (0.02, 0.33)
    ratio: tuple[float, float] = (0.3, 3.3)
    value: float | tuple[float, ...] | Literal["random"] = 0

    def __post_init__(self) -> None:
        super().__post_init__()
        object.__setattr__(self, "p", probability(self.p))
        object.__setattr__(self, "scale", pair(self.scale, "scale"))
        object.__setattr__(self, "ratio", pair(self.ratio, "ratio"))
        if self.ratio[0] <= 0 or not 0 <= self.scale[0] <= self.scale[1] <= 1:
            raise ValueError(
                f"scale must be within [0, 1] and ratio positive, got {self.scale}, {self.ratio}"
            )
        if self.value != "random":
            object.__setattr__(self, "value", unit_fraction(self.value, "value"))

    def draw(
        self, rng: np.random.Generator, shapes: np.ndarray
    ) -> dict[str, np.ndarray]:
        n, tries = len(shapes), 10
        h, w = shapes[:, 0], shapes[:, 1]
        on = rng.random(n) < self.p
        area = (h * w)[:, None] * rng.uniform(*self.scale, (n, tries))
        aspect = np.exp(
            rng.uniform(math.log(self.ratio[0]), math.log(self.ratio[1]), (n, tries))
        )
        eh, ew = (
            np.round(np.sqrt(area * aspect)).astype(np.int64),
            np.round(np.sqrt(area / aspect)).astype(np.int64),
        )
        fits = (eh < h[:, None]) & (ew < w[:, None])
        first = fits.argmax(1)
        at = np.arange(n)
        eh, ew = eh[at, first], ew[at, first]
        erased = on & fits.any(1)
        top = np.floor(rng.random(n) * (h - eh + 1)).astype(np.int64)
        left = np.floor(rng.random(n) * (w - ew + 1)).astype(np.int64)
        box = np.stack((top, left, np.where(erased, eh, 0), np.where(erased, ew, 0)), 1)
        params = {"box": box}
        if self.value == "random":
            params["seed"] = rng.integers(0, (1 << 31) - 1, size=n, dtype=np.int64)
        return params

    def _channel_values(self):
        return () if self.value == "random" else self.value

    def _run(self, ns, xs, params):
        if not (params["box"][:, 2] * params["box"][:, 3]).any():
            return xs
        return ns.erase(
            xs,
            params["box"],
            None if self.value == "random" else self.value,
            params.get("seed"),
        )


@dataclass(frozen=True)
class RandomInvert(Solarize):
    """Invert every pixel (``1 - x`` for float, ``255 - x`` for ``uint8``) with probability ``p``.

    ``Solarize`` with ``threshold=0``, so it takes the fused view-kernel paths of ``Solarize`` too.
    """

    threshold: float = field(default=0.0, init=False)
    p: float = 0.5


@dataclass(frozen=True)
class RandomPosterize(_ImageOp):
    """Keep only the ``bits`` most significant bits of each pixel, with probability ``p``.

    ``uint8`` pixels have their low bits cleared; float ``[0, 1]`` pixels are floored to ``2 ** bits`` levels.
    """

    bits: int
    p: float = 0.5
    pointwise = True
    preserves_origin = True

    def __post_init__(self) -> None:
        super().__post_init__()
        if not isinstance(self.bits, int) or not 0 <= self.bits <= 8:
            raise ValueError(f"bits must be an integer in [0, 8], got {self.bits!r}")
        object.__setattr__(self, "p", probability(self.p))

    def draw(
        self, rng: np.random.Generator, shapes: np.ndarray
    ) -> dict[str, np.ndarray]:
        return {"on": rng.random(len(shapes)) < self.p}

    def _run(self, ns, xs, params):
        return apply_to(
            ns, xs, params["on"], lambda sub, rows: ns.posterize(sub, self.bits)
        )


class _Switch(_ImageOp):
    """An op that runs on the samples an on/off draw with probability ``p`` selects; subclasses define ``_transform``."""

    def __post_init__(self) -> None:
        super().__post_init__()
        object.__setattr__(self, "p", probability(self.p))

    def draw(
        self, rng: np.random.Generator, shapes: np.ndarray
    ) -> dict[str, np.ndarray]:
        return {"on": rng.random(len(shapes)) < self.p}

    def _transform(self, ns, xs):
        raise NotImplementedError

    def _run(self, ns, xs, params):
        return apply_to(
            ns, xs, params["on"], lambda sub, rows: self._transform(ns, sub)
        )


@dataclass(frozen=True)
class RandomEqualize(_Switch):
    """Equalize the histogram of every channel with probability ``p`` (float images are binned to 8 bits first)."""

    p: float = 0.5

    def _transform(self, ns, xs):
        return ns.equalize(xs)


@dataclass(frozen=True)
class RandomAutocontrast(_Switch):
    """Stretch every channel to the full range with probability ``p``; a constant channel is left as it is."""

    p: float = 0.5

    def _transform(self, ns, xs):
        return ns.autocontrast(xs)


@dataclass(frozen=True)
class RandomAdjustSharpness(_Switch):
    """Blend each image with its 3x3 blur by ``sharpness_factor`` with probability ``p``.

    A factor of ``2`` sharpens, ``0`` blurs, and ``1`` leaves the image unchanged.
    """

    sharpness_factor: float
    p: float = 0.5

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.sharpness_factor < 0:
            raise ValueError(
                f"sharpness_factor must be non-negative, got {self.sharpness_factor}"
            )

    def _transform(self, ns, xs):
        return ns.sharpness(xs, self.sharpness_factor)


@dataclass(frozen=True)
class RandomChannelPermutation(_ImageOp):
    """Reorder the channels of each image by a uniformly random permutation, with probability ``p``."""

    p: float = 0.5
    pointwise = True
    preserves_origin = True
    block_bytes = None

    def __post_init__(self) -> None:
        super().__post_init__()
        object.__setattr__(self, "p", probability(self.p))

    def draw(
        self, rng: np.random.Generator, shapes: np.ndarray
    ) -> dict[str, np.ndarray]:
        word = rng.integers(
            0, 1 << 52, size=len(shapes), dtype=np.int64
        )  # one draw: 31 bits of seed, 21 of the coin
        return {"on": (word >> 31) < int(self.p * (1 << 21)), "seed": word & 0x7FFFFFFF}

    def _run(self, ns, xs, params):
        on = params["on"]
        if not on.any():
            return xs
        return ns.permute_channels(xs, params["seed"], None if on.all() else on)
