"""Conversion ops: ``ToImage`` (decoded pixels to a float ``[0, 1]`` CHW tensor) and ``RGB`` (any pixel layout to 3 channels)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .base import Op, _is_torch_tensor


def _is_pil(x) -> bool:
    return hasattr(x, "convert") and hasattr(x, "size") and not hasattr(x, "shape")


def _hw(x) -> tuple[int, int]:
    """``(height, width)`` of one image: a CHW tensor, a PIL image, or an HWC / HW array."""
    if _is_torch_tensor(x):
        return int(x.shape[-2]), int(x.shape[-1])
    if _is_pil(x):
        width, height = x.size
        return height, width
    shape = np.shape(x)
    return int(shape[0]), int(shape[1])


class _Conversion(Op):
    """Shape bookkeeping shared by the conversion ops: their inputs may be PIL images or HWC arrays, not just tensors."""

    def _sample_shape(self, x, *, key=None) -> np.ndarray:
        return np.array([_hw(x)], dtype=np.int64)

    def _batch_shapes(self, xs, *, key=None) -> np.ndarray:
        if _is_torch_tensor(xs):
            return super()._batch_shapes(xs, key=key)
        return np.array([_hw(v) for v in xs], dtype=np.int64).reshape(len(xs), 2)


@dataclass(frozen=True)
class ToImage(_Conversion):
    """Decoded pixels to a ``float32`` CHW tensor in ``[0, 1]``.

    A PIL image or an ``HWC`` / ``HW`` array becomes ``CHW``; a tensor is already ``CHW``. ``uint8`` is divided by 255
    and floating dtypes are cast to ``float32`` unchanged, so float input is taken to be in ``[0, 1]`` already. Any other
    dtype is an error. This is ``torchvision.transforms.ToTensor``, or ``v2.ToImage`` followed by
    ``v2.ToDtype(torch.float32, scale=True)``. Follow it with ``Normalize`` for mean / std.
    """

    source: str | tuple[str, ...] | None = field(default=None, kw_only=True)
    default_source = "image"
    modalities = ("image", "video")
    target: str | tuple[str, ...] | None = field(default=None, kw_only=True)
    pointwise = True
    preserves_origin = True

    def __post_init__(self) -> None:
        self._validate_keys()

    def apply(self, x, params, i, origin=None, *, key=None, interpolation=None):
        import torch

        if not _is_torch_tensor(x):
            arr = np.asarray(x)
            if arr.ndim == 2:
                arr = arr[:, :, None]
            if arr.ndim != 3:
                raise ValueError(
                    f"ToImage takes an HW or HWC image, got shape {arr.shape}"
                )
            x = torch.from_numpy(np.array(arr.transpose(2, 0, 1)))
        elif x.ndim == 2:
            x = x.unsqueeze(0)
        return self._scale(x)

    def apply_batch_tensor(
        self, xs, params, origins=None, *, key=None, interpolation=None
    ):
        if _is_torch_tensor(xs) and xs.ndim >= 3:
            return self._scale(xs)
        return super().apply_batch_tensor(
            xs, params, origins=origins, key=key, interpolation=interpolation
        )

    @staticmethod
    def _scale(x):
        import torch

        if x.dtype == torch.uint8:
            return x.float().div(255)
        if x.is_floating_point():
            return x.to(torch.float32)
        raise TypeError(f"ToImage takes uint8 or floating-point pixels, got {x.dtype}")

    def signature(self) -> tuple:
        return ("ToImage",)


@dataclass(frozen=True)
class RGB(_Conversion):
    """Make an image 3-channel: grayscale (1 channel) is repeated, RGBA (4 channels) drops the alpha channel.

    Tensors are channels-first, ``(..., C, H, W)`` with ``C`` in ``1, 3, 4``; a PIL image is ``convert("RGB")``-ed.
    A 3-channel image passes through. Any other channel count is an error.
    """

    source: str | tuple[str, ...] | None = field(default=None, kw_only=True)
    default_source = "image"
    modalities = ("image", "video")
    target: str | tuple[str, ...] | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        self._validate_keys()

    def apply(self, x, params, i, origin=None, *, key=None, interpolation=None):
        if _is_pil(x):
            return x.convert("RGB")
        if not _is_torch_tensor(x):
            raise TypeError(
                f"RGB takes a channels-first tensor or a PIL image, got {type(x).__name__}"
            )
        return self._to_three_channels(x)

    def apply_batch_tensor(
        self, xs, params, origins=None, *, key=None, interpolation=None
    ):
        if _is_torch_tensor(xs):
            return self._to_three_channels(xs)
        return super().apply_batch_tensor(
            xs, params, origins=origins, key=key, interpolation=interpolation
        )

    @staticmethod
    def _to_three_channels(x):
        if x.ndim < 3:
            raise ValueError(
                f"RGB takes (..., C, H, W) pixels, got shape {tuple(x.shape)}"
            )
        channels = x.shape[-3]
        if channels == 3:
            return x
        if channels == 1:
            return x.expand(*x.shape[:-3], 3, *x.shape[-2:]).contiguous()
        if channels == 4:
            return x[..., :3, :, :]
        raise ValueError(f"RGB takes 1, 3 or 4 channels, got {channels}")

    def signature(self) -> tuple:
        return ("RGB",)
