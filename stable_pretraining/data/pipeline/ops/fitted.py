"""Fitted (data-dependent) scalers: ``FittedOp``, ``ZScoreScaler``, ``PercentileScaler``."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import numpy as np

from .._paths import get_path, set_path
from .base import Op


def _to_fit_numpy(val: Any) -> np.ndarray:
    if isinstance(val, Mapping) and "array" in val and "sample_rate" in val:
        val = val["array"]
    if hasattr(val, "detach") and hasattr(val, "cpu"):
        val = val.detach().cpu().numpy()
    return np.asarray(val, dtype=np.float64)


def _extract_fit_array(
    data: Any,
    column: str | None,
    *,
    channel_axis: int | None = None,
) -> np.ndarray:
    """Collect a float64 numpy array from an array, tensor, mapping, dataset, or iterable of sample dicts.

    When ``channel_axis`` is set, reshapes samples into ``(-1, C)`` so multi-channel fixed or ragged
    1D/ND series fit cleanly per channel. When ``channel_axis is None`` and iterable items have variable
    leading lengths with matching trailing dims (e.g. ``(T_i, C)``), concatenates along axis 0.
    """
    if isinstance(data, np.ndarray):
        arr = data.astype(np.float64, copy=False)
        if channel_axis is not None:
            ax = channel_axis % arr.ndim
            return np.moveaxis(arr, ax, -1).reshape(-1, arr.shape[ax])
        return arr
    if hasattr(data, "detach") and hasattr(data, "cpu"):
        arr = data.detach().cpu().numpy().astype(np.float64, copy=False)
        if channel_axis is not None:
            ax = channel_axis % arr.ndim
            return np.moveaxis(arr, ax, -1).reshape(-1, arr.shape[ax])
        return arr
    if isinstance(data, Mapping):
        if "array" in data and "sample_rate" in data and column is None:
            return _extract_fit_array(data["array"], None, channel_axis=channel_axis)
        if column is None:
            raise ValueError("column must be specified when fitting from a mapping")
        return _extract_fit_array(
            get_path(data, column), None, channel_axis=channel_axis
        )
    if isinstance(data, Iterable):
        items: list[np.ndarray] = []
        for row in data:
            val = (
                get_path(row, column)
                if (column is not None and isinstance(row, Mapping))
                else row
            )
            items.append(_to_fit_numpy(val))
        if not items:
            raise ValueError("Cannot fit FittedOp on empty data")
        if channel_axis is not None:
            flat_items = []
            for it in items:
                if it.ndim == 0:
                    flat_items.append(it.reshape(1, 1))
                else:
                    ax = channel_axis % it.ndim
                    flat_items.append(np.moveaxis(it, ax, -1).reshape(-1, it.shape[ax]))
            return np.concatenate(flat_items, axis=0)
        shapes = {it.shape for it in items}
        if len(shapes) == 1:
            return np.stack(items, axis=0)
        if (
            all(it.ndim >= 1 for it in items)
            and len({it.shape[1:] for it in items}) == 1
        ):
            return np.concatenate(items, axis=0)
        raise ValueError(f"Incompatible shapes for FittedOp.fit(): {sorted(shapes)}")
    raise TypeError(f"Unsupported data type for FittedOp.fit(): {type(data).__name__}")


def _reshape_channel_stat(
    stat: np.ndarray,
    shape_or_ndim: int | tuple[int, ...],
    channel_axis: int | None,
    *,
    batched: bool = False,
) -> np.ndarray:
    """Reshape a 1D ``(C,)`` channel statistic to broadcast against an array/tensor at ``channel_axis``."""
    ndim = shape_or_ndim if isinstance(shape_or_ndim, int) else len(shape_or_ndim)
    if channel_axis is None or stat.ndim != 1 or ndim == 0:
        return stat
    if batched:
        ax = (channel_axis + 1) if channel_axis >= 0 else (ndim + channel_axis)
    else:
        ax = channel_axis % ndim
        if (
            channel_axis >= 0
            and isinstance(shape_or_ndim, tuple)
            and shape_or_ndim[ax] != stat.shape[0]
            and ax + 1 < ndim
            and shape_or_ndim[ax + 1] == stat.shape[0]
        ):
            ax = ax + 1
    shape = [1] * ndim
    shape[ax % ndim] = stat.shape[0]
    return stat.reshape(shape)


class FittedOp(Op):
    """Stateful, invertible transform fitted from dataset statistics (e.g. world-model action/state scalers)."""

    pointwise = True
    preserves_origin = True
    ndim = 1
    modalities = ("series", "audio")

    def __init__(
        self,
        *,
        source: str | Sequence[str] | None = None,
        target: str | Sequence[str] | None = None,
    ):
        self.source = source  # type: ignore[assignment]
        self.target = target  # type: ignore[assignment]
        self._validate_keys()
        self._fitted = False

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    def _require_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError(
                f"{type(self).__name__} must be fitted via .fit(...) before apply() or inverse()"
            )

    def fit(self, data: Any, *, column: str | None = None) -> FittedOp:
        raise NotImplementedError

    def _fit_column(self, column: str | None) -> str:
        """The column to fit on; naming one on an op without a ``source`` also makes it that op's ``source``."""
        if column is not None and self.source is None:
            self.source = column  # type: ignore[assignment]
            self._validate_keys()
        return column if column is not None else self.sources[0]

    def inverse(self, x: Any) -> Any:
        raise NotImplementedError

    def state_dict(self) -> dict[str, Any]:
        raise NotImplementedError

    def load_state_dict(self, state: Mapping[str, Any]) -> FittedOp:
        raise NotImplementedError

    def _spatial_ndim(self, x: Any) -> int:
        if isinstance(x, Mapping) and "array" in x and "sample_rate" in x:
            x = x["array"]
        if hasattr(x, "shape"):
            return max(1, min(self.ndim, len(x.shape))) if len(x.shape) > 0 else 1
        return 1

    def _sample_shape(self, x: Any, *, key: str | None = None) -> np.ndarray:
        del key
        if isinstance(x, Mapping) and "array" in x and "sample_rate" in x:
            x = x["array"]
        if not hasattr(x, "shape"):
            arr = np.asarray(x)
            return (
                np.ones((1, 1), dtype=np.int64)
                if arr.ndim == 0
                else np.array([[arr.shape[0]]], dtype=np.int64)
            )
        if len(x.shape) == 0:
            return np.ones((1, 1), dtype=np.int64)
        return np.array([[int(x.shape[0])]], dtype=np.int64)

    def _batch_shapes(self, xs: Any, *, key: str | None = None) -> np.ndarray:
        del key
        b = len(xs)
        if hasattr(xs, "shape"):
            t = int(xs.shape[1]) if len(xs.shape) > 1 else 1
            return np.full((b, 1), t, dtype=np.int64)
        return (
            np.concatenate([self._sample_shape(v) for v in xs], axis=0)
            if b > 0
            else np.zeros((0, 1), np.int64)
        )

    def __call__(
        self,
        sample: Any,
        *,
        rng: np.random.Generator | None = None,
        record_params: bool = False,
    ) -> Any:
        self._require_fitted()
        if isinstance(sample, Mapping) and not (
            "array" in sample and "sample_rate" in sample
        ):
            return self.apply_sample(sample, {}, 0, record_params=record_params)
        return self.apply(sample, {}, 0)


class ZScoreScaler(FittedOp):
    """Invertible feature-wise or per-channel z-score scaler: ``y = (x - mean) / scale``.

    NaN-safe during ``fit()`` (uses ``nanmean``/``nanstd``, falling back to ``mean=0, scale=1`` for all-NaN
    channels). Supports multi-channel 1D/ND tensors via ``channel_axis`` (e.g. ``channel_axis=-1`` for
    ``(T, C)`` or ``channel_axis=-2`` for ``(C, T)``), datasets/iterables of variable-length series, and
    exact ``inverse(scaler(x))`` round-trip within ``atol=1e-5`` on both dict and tensor forms.
    """

    def __init__(
        self,
        *,
        eps: float = 1e-6,
        axis: int | tuple[int, ...] = 0,
        channel_axis: int | None = None,
        source: str | Sequence[str] | None = None,
        target: str | Sequence[str] | None = None,
    ):
        super().__init__(source=source, target=target)
        self.eps = float(eps)
        self.axis = axis
        self.channel_axis = channel_axis
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def fit(self, data: Any, *, column: str | None = None) -> ZScoreScaler:
        import warnings

        col = self._fit_column(column)
        arr = _extract_fit_array(data, col, channel_axis=self.channel_axis)
        reduce_axis = 0 if self.channel_axis is not None else self.axis
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mean = np.nanmean(arr, axis=reduce_axis)
            std = np.nanstd(arr, axis=reduce_axis)
        mean_arr = np.asarray(mean, dtype=np.float64)
        std_arr = np.asarray(std, dtype=np.float64)
        all_nan = ~np.isfinite(mean_arr) | ~np.isfinite(std_arr)
        self.mean_ = np.where(all_nan, 0.0, mean_arr).astype(np.float64)
        self.scale_ = np.where(all_nan, 1.0, np.maximum(std_arr, self.eps)).astype(
            np.float64
        )
        self._fitted = True
        return self

    def _transform_tensor(self, x: Any, invert: bool, *, batched: bool = False) -> Any:
        self._require_fitted()
        assert self.mean_ is not None and self.scale_ is not None
        if isinstance(x, Mapping) and "array" in x and "sample_rate" in x:
            return {
                "array": self._transform_tensor(
                    x["array"], invert=invert, batched=batched
                ),
                "sample_rate": x["sample_rate"],
            }
        if isinstance(x, (int, float, np.number)):
            m_val = float(self.mean_.reshape(-1)[0])
            s_val = float(self.scale_.reshape(-1)[0])
            v = float(x)
            return v * s_val + m_val if invert else (v - m_val) / s_val
        if isinstance(x, np.ndarray):
            t = (
                x.astype(np.float32, copy=False)
                if not np.issubdtype(x.dtype, np.floating)
                else x
            )
            m = _reshape_channel_stat(
                self.mean_, tuple(t.shape), self.channel_axis, batched=batched
            ).astype(t.dtype, copy=False)
            s = _reshape_channel_stat(
                self.scale_, tuple(t.shape), self.channel_axis, batched=batched
            ).astype(t.dtype, copy=False)
            return t * s + m if invert else (t - m) / s
        import torch

        t = x if x.is_floating_point() else x.float()
        m_np = _reshape_channel_stat(
            self.mean_, tuple(t.shape), self.channel_axis, batched=batched
        )
        s_np = _reshape_channel_stat(
            self.scale_, tuple(t.shape), self.channel_axis, batched=batched
        )
        m = torch.as_tensor(m_np, dtype=t.dtype, device=t.device)
        s = torch.as_tensor(s_np, dtype=t.dtype, device=t.device)
        return t * s + m if invert else (t - m) / s

    def apply(self, x, params, i, origin=None, *, key=None, interpolation=None):
        return self._transform_tensor(x, invert=False, batched=False)

    def apply_batch_tensor(
        self, xs, params, origins=None, *, key=None, interpolation=None
    ):
        return self._transform_tensor(xs, invert=False, batched=True)

    def inverse(self, x: Any) -> Any:
        self._require_fitted()
        if isinstance(x, Mapping) and not ("array" in x and "sample_rate" in x):
            out = dict(x)
            for tgt in self.targets:
                out = set_path(
                    out, tgt, self._transform_tensor(get_path(x, tgt), invert=True)
                )
            return out
        return self._transform_tensor(x, invert=True)

    def state_dict(self) -> dict[str, Any]:
        self._require_fitted()
        assert self.mean_ is not None and self.scale_ is not None
        return {
            "mean": self.mean_.tolist(),
            "scale": self.scale_.tolist(),
            "eps": self.eps,
            "axis": list(self.axis) if isinstance(self.axis, tuple) else self.axis,
            "channel_axis": self.channel_axis,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> ZScoreScaler:
        self.mean_ = np.asarray(state["mean"], dtype=np.float64).copy()
        self.scale_ = np.asarray(state["scale"], dtype=np.float64).copy()
        self.eps = float(state.get("eps", self.eps))
        if "axis" in state:
            ax = state["axis"]
            self.axis = (
                tuple(int(v) for v in ax) if isinstance(ax, (list, tuple)) else int(ax)
            )
        if "channel_axis" in state:
            ca = state["channel_axis"]
            self.channel_axis = None if ca is None else int(ca)
        self._fitted = True
        return self

    def signature(self) -> tuple:
        return ("ZScoreScaler", self.eps, self.channel_axis)

    def __repr__(self) -> str:
        return f"ZScoreScaler(source={self.source!r}, channel_axis={self.channel_axis!r}, fitted={self._fitted})"


class PercentileScaler(FittedOp):
    """Invertible percentile scaler mapping ``[q_low, q_high]`` linearly to ``out_range`` (default ``(-1, 1)``).

    NaN-safe during ``fit()`` (uses ``nanpercentile``, falling back to ``q_low=0, scale=1`` for all-NaN
    channels). Supports multi-channel 1D/ND tensors via ``channel_axis`` and exact ``inverse(scaler(x))``
    round-trip within ``atol=1e-5`` on both dict and tensor forms (when ``clip=False`` or within range).
    """

    def __init__(
        self,
        low: float = 2.0,
        high: float = 98.0,
        *,
        out_range: tuple[float, float] = (-1.0, 1.0),
        clip: bool = False,
        eps: float = 1e-6,
        axis: int | tuple[int, ...] = 0,
        channel_axis: int | None = None,
        source: str | Sequence[str] | None = None,
        target: str | Sequence[str] | None = None,
    ):
        super().__init__(source=source, target=target)
        if not (0.0 <= low < high <= 100.0):
            raise ValueError(f"Expected 0 <= low < high <= 100, got ({low}, {high})")
        self.low = float(low)
        self.high = float(high)
        self.out_range = (float(out_range[0]), float(out_range[1]))
        self.clip = bool(clip)
        self.eps = float(eps)
        self.axis = axis
        self.channel_axis = channel_axis
        self.q_low_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def fit(self, data: Any, *, column: str | None = None) -> PercentileScaler:
        import warnings

        col = self._fit_column(column)
        arr = _extract_fit_array(data, col, channel_axis=self.channel_axis)
        reduce_axis = 0 if self.channel_axis is not None else self.axis
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            ql = np.nanpercentile(arr, self.low, axis=reduce_axis)
            qh = np.nanpercentile(arr, self.high, axis=reduce_axis)
        ql_arr = np.asarray(ql, dtype=np.float64)
        qh_arr = np.asarray(qh, dtype=np.float64)
        all_nan = ~np.isfinite(ql_arr) | ~np.isfinite(qh_arr)
        self.q_low_ = np.where(all_nan, 0.0, ql_arr).astype(np.float64)
        self.scale_ = np.where(
            all_nan, 1.0, np.maximum(qh_arr - ql_arr, self.eps)
        ).astype(np.float64)
        self._fitted = True
        return self

    def _transform_tensor(self, x: Any, invert: bool, *, batched: bool = False) -> Any:
        self._require_fitted()
        assert self.q_low_ is not None and self.scale_ is not None
        if isinstance(x, Mapping) and "array" in x and "sample_rate" in x:
            return {
                "array": self._transform_tensor(
                    x["array"], invert=invert, batched=batched
                ),
                "sample_rate": x["sample_rate"],
            }
        lo_out, hi_out = self.out_range
        span = hi_out - lo_out
        if isinstance(x, (int, float, np.number)):
            ql_val = float(self.q_low_.reshape(-1)[0])
            sc_val = float(self.scale_.reshape(-1)[0])
            v = float(x)
            if invert:
                return (v - lo_out) / span * sc_val + ql_val
            y = (v - ql_val) / sc_val * span + lo_out
            return float(np.clip(y, lo_out, hi_out)) if self.clip else y
        if isinstance(x, np.ndarray):
            t = (
                x.astype(np.float32, copy=False)
                if not np.issubdtype(x.dtype, np.floating)
                else x
            )
            ql = _reshape_channel_stat(
                self.q_low_, tuple(t.shape), self.channel_axis, batched=batched
            ).astype(t.dtype, copy=False)
            sc = _reshape_channel_stat(
                self.scale_, tuple(t.shape), self.channel_axis, batched=batched
            ).astype(t.dtype, copy=False)
            if invert:
                return (t - lo_out) / span * sc + ql
            y = (t - ql) / sc * span + lo_out
            return np.clip(y, lo_out, hi_out) if self.clip else y
        import torch

        t = x if x.is_floating_point() else x.float()
        ql_np = _reshape_channel_stat(
            self.q_low_, tuple(t.shape), self.channel_axis, batched=batched
        )
        sc_np = _reshape_channel_stat(
            self.scale_, tuple(t.shape), self.channel_axis, batched=batched
        )
        ql = torch.as_tensor(ql_np, dtype=t.dtype, device=t.device)
        sc = torch.as_tensor(sc_np, dtype=t.dtype, device=t.device)
        if invert:
            return (t - lo_out) / span * sc + ql
        y = (t - ql) / sc * span + lo_out
        return y.clamp(lo_out, hi_out) if self.clip else y

    def apply(self, x, params, i, origin=None, *, key=None, interpolation=None):
        return self._transform_tensor(x, invert=False, batched=False)

    def apply_batch_tensor(
        self, xs, params, origins=None, *, key=None, interpolation=None
    ):
        return self._transform_tensor(xs, invert=False, batched=True)

    def inverse(self, x: Any) -> Any:
        self._require_fitted()
        if isinstance(x, Mapping) and not ("array" in x and "sample_rate" in x):
            out = dict(x)
            for tgt in self.targets:
                out = set_path(
                    out, tgt, self._transform_tensor(get_path(x, tgt), invert=True)
                )
            return out
        return self._transform_tensor(x, invert=True)

    def state_dict(self) -> dict[str, Any]:
        self._require_fitted()
        assert self.q_low_ is not None and self.scale_ is not None
        return {
            "q_low": self.q_low_.tolist(),
            "scale": self.scale_.tolist(),
            "low": self.low,
            "high": self.high,
            "out_range": list(self.out_range),
            "clip": self.clip,
            "eps": self.eps,
            "axis": list(self.axis) if isinstance(self.axis, tuple) else self.axis,
            "channel_axis": self.channel_axis,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> PercentileScaler:
        self.q_low_ = np.asarray(state["q_low"], dtype=np.float64).copy()
        self.scale_ = np.asarray(state["scale"], dtype=np.float64).copy()
        self.low = float(state.get("low", self.low))
        self.high = float(state.get("high", self.high))
        self.out_range = tuple(float(v) for v in state.get("out_range", self.out_range))  # type: ignore[assignment]
        self.clip = bool(state.get("clip", self.clip))
        self.eps = float(state.get("eps", self.eps))
        if "axis" in state:
            ax = state["axis"]
            self.axis = (
                tuple(int(v) for v in ax) if isinstance(ax, (list, tuple)) else int(ax)
            )
        if "channel_axis" in state:
            ca = state["channel_axis"]
            self.channel_axis = None if ca is None else int(ca)
        self._fitted = True
        return self

    def signature(self) -> tuple:
        return (
            "PercentileScaler",
            self.low,
            self.high,
            self.out_range,
            self.clip,
            self.channel_axis,
        )

    def __repr__(self) -> str:
        return (
            f"PercentileScaler(low={self.low}, high={self.high}, source={self.source!r}, "
            f"channel_axis={self.channel_axis!r}, fitted={self._fitted})"
        )
