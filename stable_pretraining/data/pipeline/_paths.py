"""Internal helpers for dict key paths (flat and dotted) and parameter extraction."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np


def normalize_keys(
    keys: str | Sequence[str] | None, default: tuple[str, ...] = ("image",)
) -> tuple[str, ...]:
    """Normalize a string or sequence of key strings into a non-empty tuple of strings."""
    if keys is None:
        return default
    if isinstance(keys, str):
        if not keys:
            raise ValueError("Transform key cannot be empty")
        return (keys,)
    out = tuple(keys)
    if not out:
        raise ValueError("Transform key sequence cannot be empty")
    for k in out:
        if not isinstance(k, str) or not k:
            raise ValueError(f"Transform keys must be non-empty strings, got {k!r}")
    return out


def parse_path(key: str) -> tuple[str, ...]:
    """Split a flat or dotted key path into path segments."""
    return tuple(key.split(".")) if "." in key else (key,)


def has_path(sample: Mapping[str, Any], key: str) -> bool:
    """Return True if ``key`` (flat or dotted) exists in ``sample``."""
    if "." not in key:
        return key in sample
    cur: Any = sample
    for seg in key.split("."):
        if isinstance(cur, Mapping):
            if seg in cur:
                cur = cur[seg]
            elif seg.isdigit() and int(seg) in cur:
                cur = cur[int(seg)]
            else:
                return False
        elif isinstance(cur, (list, tuple)) and seg.isdigit():
            idx = int(seg)
            if 0 <= idx < len(cur):
                cur = cur[idx]
            else:
                return False
        else:
            return False
    return True


def get_path(sample: Mapping[str, Any], key: str) -> Any:
    """Read a flat key or dotted path (e.g. ``'views.0.image'``) from a nested mapping/sequence."""
    if "." not in key:
        return sample[key]
    return get_segments(sample, tuple(key.split(".")))


def get_segments(sample: Any, segments: tuple[str, ...]) -> Any:
    """Read pre-split path segments from a nested mapping/sequence."""
    cur = sample
    for seg in segments:
        if isinstance(cur, Mapping):
            try:
                cur = cur[seg]
            except KeyError:
                if seg.isdigit():
                    try:
                        cur = cur[int(seg)]
                        continue
                    except KeyError:
                        pass
                raise KeyError(
                    f"Missing path segment {seg!r} in {'.'.join(segments)!r}"
                ) from None
        elif isinstance(cur, (list, tuple)) and seg.isdigit():
            idx = int(seg)
            if 0 <= idx < len(cur):
                cur = cur[idx]
            else:
                raise KeyError(
                    f"Index {idx} out of range for segment {seg!r} in {'.'.join(segments)!r}"
                )
        else:
            raise KeyError(f"Cannot traverse segment {seg!r} on {type(cur).__name__}")
    return cur


def set_path(sample: Mapping[str, Any], key: str, value: Any) -> dict[str, Any]:
    """Return a shallow-copied dict with ``key`` (flat or dotted) set to ``value`` (copy-on-write)."""
    out = dict(sample)
    if "." not in key:
        out[key] = value
        return out
    return _set_segments(out, tuple(key.split(".")), value)


def _set_segments(container: Any, segments: tuple[str, ...], value: Any) -> Any:
    seg = segments[0]
    if len(segments) == 1:
        if isinstance(container, list) and seg.isdigit():
            idx = int(seg)
            res = list(container)
            if idx >= len(res):
                res.extend([None] * (idx - len(res) + 1))
            res[idx] = value
            return res
        res_d = dict(container) if isinstance(container, Mapping) else {}
        res_d[seg] = value
        return res_d

    rest = segments[1:]
    if isinstance(container, list) and seg.isdigit():
        idx = int(seg)
        res_l = list(container)
        if idx >= len(res_l):
            res_l.extend([None] * (idx - len(res_l) + 1))
        child = res_l[idx] if res_l[idx] is not None else {}
        res_l[idx] = _set_segments(child, rest, value)
        return res_l

    res_d = dict(container) if isinstance(container, Mapping) else {}
    if seg in res_d:
        child = res_d[seg]
    elif seg.isdigit() and int(seg) in res_d:
        seg_key = int(seg)
        res_d[seg_key] = _set_segments(res_d[seg_key], rest, value)
        return res_d
    else:
        child = {}
    res_d[seg] = _set_segments(child, rest, value)
    return res_d


def spatial_shape_of(x: Any, ndim: int) -> np.ndarray:
    """Extract the trailing ``ndim`` spatial dimensions of a tensor or array as ``(1, ndim)`` int64."""
    if not hasattr(x, "shape"):
        x = np.asarray(x)
    shape = x.shape
    if len(shape) < ndim:
        raise ValueError(
            f"Expected tensor/array with at least {ndim} dims, got shape {shape}"
        )
    return np.array([shape[-ndim:]], dtype=np.int64)


ROW_KEYS = ("label", "sample_idx")


def reject_batched_sample(
    owner: Any, sample: Mapping[str, Any], sources: Sequence[str]
) -> None:
    """Raise when ``sample`` is a collated batch handed to a single-sample ``__call__``.

    A tensor's rank cannot tell one 4D video clip from a batch of images, so this reads the dict: ``label`` and
    ``sample_idx`` are scalars on one sample and ``(B,)`` vectors on a batch. A source of rank 2 or more whose leading
    length equals that ``B > 1`` means one random draw would be shared by every row, so it is an error
    (``apply_batch`` draws per sample). A single sample whose ``label`` is a vector exactly as long as its source's
    first dimension is read as a batch too: keep such a vector under another key.
    """
    for src in sources:
        if not has_path(sample, src):
            continue
        x = get_path(sample, src)
        shape = getattr(x, "shape", None)
        if shape is None or len(shape) < 2:
            continue
        for key in ROW_KEYS:
            row = sample.get(key)
            row_shape = getattr(row, "shape", None)
            if (
                row_shape is not None
                and len(row_shape) == 1
                and row_shape[0] > 1
                and row_shape[0] == shape[0]
            ):
                raise ValueError(
                    f"{type(owner).__name__}(...) takes one sample, but {src!r} {tuple(shape)} and {key!r} "
                    f"{tuple(row_shape)} look like a batch of {row_shape[0]}: one call would draw a single random "
                    f"parameter for every row. Call .apply_batch(batch) for per-sample draws (or loop over the rows)."
                )


def extract_sample_params(
    op_name: str,
    params: dict[str, Any],
    i: int,
    sources: tuple[str, ...],
    targets: tuple[str, ...],
) -> dict[str, Any]:
    """Slice batch parameter arrays for sample ``i`` into a clean, user-facing record dict."""
    entry: dict[str, Any] = {
        "op": op_name,
        "source": sources if len(sources) > 1 else sources[0],
    }
    if targets != sources:
        entry["target"] = targets if len(targets) > 1 else targets[0]
    for k, v in params.items():
        if k.startswith("_"):
            continue
        if isinstance(v, np.ndarray) and v.ndim >= 1:
            val = v[i]
            entry[k] = val.item() if val.ndim == 0 else val.copy()
        else:
            entry[k] = v
    return entry
