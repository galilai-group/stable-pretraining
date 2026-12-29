"""Base transform ``Op`` contract with pre-decode drawing and region pushdown.

Ops draw random parameters before disk decode, propagate multi-box ``Regions``
backward, and run on plain Python dicts (``Mapping``) or raw tensors.

Drawing first lets a reader fetch and decode only the input regions the ops need (``regions``), and lets
fused GPU kernels take the exact same parameters as the reference ``apply``.

A spatial tensor has shape ``(..., C, *spatial)`` (or ``(*spatial)`` for channel-less masks/volumes):
- ``(C, H, W)`` for an image
- ``(T, C, H, W)`` for a clip (every frame shares drawn parameters)
- ``(C, D, H, W)`` for a 3D volume
"""

from __future__ import annotations

import copy
import dataclasses
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

import numpy as np

from .._paths import (
    extract_sample_params,
    get_path,
    normalize_keys,
    reject_batched_sample,
    set_path,
    spatial_shape_of,
)
from ..node import Node
from ..regions import Regions


_NATIVE_PREFIX = __name__.rsplit(".", 2)[0] + "."
_VALID_INTERP = ("bilinear", "nearest", "bicubic")
_MAX_STAGED_ELEMS = 1 << 20


def _sizes(size: int | Sequence[int], ndim: int) -> tuple[int, ...]:
    return (size,) * ndim if isinstance(size, int) else tuple(int(s) for s in size)


def _normalize_interpolation(
    interpolation: str | Mapping[str, str] | Sequence[str],
    sources: tuple[str, ...],
    allowed: tuple[str, ...] = ("bilinear", "nearest"),
) -> tuple[str, ...]:
    """Resolve per-field interpolation modes into a tuple aligned with ``sources``."""
    if isinstance(interpolation, str):
        if interpolation not in allowed:
            raise ValueError(
                f"interpolation must be one of {allowed}, got {interpolation!r}"
            )
        return (interpolation,) * len(sources)
    if isinstance(interpolation, Mapping):
        modes = []
        for s in sources:
            m = interpolation.get(s, "bilinear")
            if m not in allowed:
                raise ValueError(
                    f"interpolation for {s!r} must be one of {allowed}, got {m!r}"
                )
            modes.append(m)
        return tuple(modes)
    modes = tuple(interpolation)
    if len(modes) != len(sources):
        raise ValueError(
            f"interpolation sequence length {len(modes)} != sources length {len(sources)}"
        )
    for m in modes:
        if m not in allowed:
            raise ValueError(f"interpolation must be one of {allowed}, got {m!r}")
    return modes


_STAGED: ContextVar[Mapping[str, Any] | None] = ContextVar(
    "staged_op_params", default=None
)


@contextmanager
def staged_params(tensors: Mapping[str, Any] | None) -> Iterator[None]:
    """Make ``tensors`` (name -> device tensor, one op's pre-staged parameters) visible to :func:`device_param`."""
    token = _STAGED.set(tensors)
    try:
        yield
    finally:
        _STAGED.reset(token)


# Float32 bytes of the pixels an image op works on at a time on CPU (~one L2; see _pixel.blocked).
CPU_BLOCK_BYTES = 1 << 20


def device_param(name: str | None, arr: Any, *, device: Any, dtype=None):
    """Return ``arr`` as a tensor on ``device``, reusing a pre-staged slice if present.

    Falls back to a fresh ``torch.as_tensor`` upload when no batch stager
    provided ``name``. A staged batch ships every trailing op's numeric
    parameters in one buffer and one host-to-device copy
    (:func:`stable_pretraining.data.pipeline.kernels.trailing.stage_trailing`),
    so ops never upload small arrays one at a time. The staged value must match
    the host array declared by :meth:`Op.device_arrays`.
    """
    import torch

    staged = _STAGED.get()
    t = None if staged is None or name is None else staged.get(name)
    if t is None or t.device != torch.device(device) or tuple(t.shape) != np.shape(arr):
        return upload_param(arr, device, dtype)
    return t if dtype is None or t.dtype == dtype else t.to(dtype)


def upload_param(arr: Any, device: Any, dtype=None):
    """Upload ``arr`` to ``device`` using non-blocking pinned memory on CUDA.

    A plain ``torch.as_tensor(arr, device="cuda")`` performs a blocking copy
    from pageable memory and synchronizes the stream.
    """
    import torch

    dev = torch.device(device)
    t = torch.as_tensor(arr, dtype=dtype)
    if dev.type != "cuda" or t.device == dev:
        return t.to(dev)
    return (t if t.is_pinned() else t.pin_memory()).to(dev, non_blocking=True)


def _broadcast_batch_param(
    arr: np.ndarray, ndim: int, *, device, dtype=None, name: str | None = None
):
    """Convert a ``(B,)`` numpy array into a ``(B, 1, ..., 1)`` torch tensor matching ``ndim``."""
    t = device_param(name, arr, device=device, dtype=dtype)
    return t.view(t.shape[0], *([1] * (ndim - 1)))


def to_unit_float(x):
    """``x`` as floats for arithmetic: uint8 (8-bit image data) is scaled to ``[0, 1]``, other dtypes are cast as is."""
    import torch

    if x.is_floating_point():
        return x
    return x.float().div_(255) if x.dtype == torch.uint8 else x.float()


def _is_torch_tensor(x: Any) -> bool:
    return (
        hasattr(x, "device")
        and hasattr(x, "dtype")
        and hasattr(x, "shape")
        and not isinstance(x, np.ndarray)
    )


class Op(Node):
    """Base transform primitive.

    Every ``Op`` implements:
    - ``draw(rng, shapes)``: draw per-sample random parameters before decoding bytes from disk.
    - ``out_shape(params, shapes)``: output spatial shape for every sample.
    - ``regions(params, downstream, shapes) -> Regions``: backward CSR multi-box region propagation.
    - ``apply(x, params, i, origin=None)``: reference execution for sample ``i`` on one tensor.

    Dict-in/dict-out routing via ``source`` and ``target`` supports flat keys (``"image"``), dotted paths
    (``"views.0.image"``), and list-valued shared keys (``source=["image", "mask"]``).
    """

    ndim: int = 2
    crops: bool = False
    pointwise: bool = False
    preserves_origin: bool = False
    is_recognized: bool = True

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if "is_recognized" not in cls.__dict__:
            cls.is_recognized = cls.__module__.startswith(_NATIVE_PREFIX)

    def sample_params(self, params: dict[str, Any], i: int) -> dict[str, Any]:
        return extract_sample_params(
            type(self).__name__, params, i, self.sources, self.targets
        )

    source: str | tuple[str, ...] | None = None
    target: str | tuple[str, ...] | None = None
    default_source: str | tuple[str, ...] = "image"
    modalities: tuple[str, ...] = ()

    def _validate_keys(self) -> None:
        if self.source is None:
            if self.target is not None:
                tgts = normalize_keys(self.target)
                object.__setattr__(self, "target", tgts[0] if len(tgts) == 1 else tgts)
            return
        srcs = normalize_keys(self.source)
        tgts = srcs if self.target is None else normalize_keys(self.target)
        if len(tgts) != len(srcs):
            raise ValueError(
                f"target length {len(tgts)} must match source length {len(srcs)}"
            )
        object.__setattr__(self, "source", srcs[0] if len(srcs) == 1 else srcs)
        object.__setattr__(
            self,
            "target",
            None if tgts == srcs else (tgts[0] if len(tgts) == 1 else tgts),
        )

    @property
    def has_source(self) -> bool:
        """True once ``source`` was named explicitly (or bound by an enclosing ``Compose`` / ``{col: ...}`` / dataset).

        An op without a source reads ``default_source`` when run on a plain dict, and is bound to a dataset column
        by :func:`~stable_pretraining.data.pipeline.resolve_sources` when a loader or ``compile_pipeline`` attaches it.
        """
        return self.source is not None

    @property
    def sources(self) -> tuple[str, ...]:
        src = self.default_source if self.source is None else self.source
        return (src,) if isinstance(src, str) else tuple(src)

    @property
    def targets(self) -> tuple[str, ...]:
        if self.target is None:
            return self.sources
        return (self.target,) if isinstance(self.target, str) else tuple(self.target)

    def bind_source(self, col: str) -> Op:
        """A copy of this op reading (and, unless it has its own ``target``, writing) ``col``; ``self`` if it has a source."""
        if self.source is not None:
            return self
        if dataclasses.is_dataclass(self):
            return dataclasses.replace(self, source=col)
        bound = copy.copy(self)
        object.__setattr__(bound, "source", col)
        bound._validate_keys()
        return bound

    @property
    def extra_targets(self) -> tuple[str, ...]:
        """Additional output keys written by this op (e.g. ``mask_target`` on ``PatchMask``)."""
        return ()

    def draw(
        self, rng: np.random.Generator, shapes: np.ndarray
    ) -> dict[str, np.ndarray]:
        return {}

    def out_shape(self, params: dict[str, Any], shapes: np.ndarray) -> np.ndarray:
        return shapes

    def regions(
        self, params: dict[str, Any], downstream: Regions, shapes: np.ndarray
    ) -> Regions:
        """Map ``downstream`` output boxes backward into this op's input coordinate space."""
        if self.pointwise:
            return downstream.clip(shapes)
        return Regions.full(shapes)

    def region(self, params: dict[str, Any], shapes: np.ndarray) -> np.ndarray:
        """``(N, 2 * ndim)`` enclosing input bounding box per sample."""
        out_s = np.asarray(self.out_shape(params, shapes), dtype=np.int64)
        return self.regions(params, Regions.full(out_s), shapes).bounding_boxes(shapes)

    def out_origin(
        self,
        params: dict[str, Any],
        i: int,
        origin: np.ndarray | None,
        in_spatial: tuple[int, ...],
    ) -> np.ndarray | None:
        """Transform ``origin`` forward when executing on a cropped input region."""
        if self.pointwise:
            return origin
        return None

    def interpolation_for(self, key: str | None = None, idx: int = 0) -> str | None:
        return None

    def apply(
        self,
        x: Any,
        params: dict[str, Any],
        i: int,
        origin: np.ndarray | None = None,
        *,
        key: str | None = None,
        interpolation: str | None = None,
    ) -> Any:
        """Apply this op to sample ``i``'s tensor ``x``."""
        raise NotImplementedError

    def device_arrays(self, params: Any) -> dict[str, np.ndarray]:
        """The host arrays :meth:`apply_batch_tensor` copies to its device, by the name it asks :func:`device_param` for.

        A batch stager packs them for every op of a trailing chain into one buffer built in a CPU worker and copies it once.
        The default is every numeric array in ``params`` (bar internal ``_``-prefixed bookkeeping); an op that uploads a *derived* array (not a parameter itself)
        overrides this to add it, computed by the same function the op calls.
        """
        if not isinstance(params, Mapping):
            return {}
        return {
            k: v
            for k, v in params.items()
            if not k.startswith("_")
            and isinstance(v, np.ndarray)
            and v.dtype.kind in "biuf"
            and v.ndim >= 1
            and 0 < v.size <= _MAX_STAGED_ELEMS
        }

    def extra_outputs(self, params: dict[str, Any], i: int, x: Any) -> tuple[Any, ...]:
        """Values corresponding to ``extra_targets`` for sample ``i``."""
        return ()

    def extra_outputs_batch(self, params: dict[str, Any], xs: Any) -> tuple[Any, ...]:
        """Batched values corresponding to ``extra_targets`` for a batched tensor ``xs``."""
        if not self.extra_targets:
            return ()
        n = len(xs)
        per_sample = [self.extra_outputs(params, i, xs[i]) for i in range(n)]
        out = []
        for k in range(len(self.extra_targets)):
            vals = [row[k] for row in per_sample]
            if _is_torch_tensor(vals[0]):
                import torch

                out.append(torch.stack(vals, dim=0))
            elif isinstance(vals[0], np.ndarray):
                out.append(np.stack(vals, axis=0))
            else:
                out.append(vals)
        return tuple(out)

    def apply_batch_tensor(
        self,
        xs: Any,
        params: dict[str, Any],
        origins: np.ndarray | None = None,
        *,
        key: str | None = None,
        interpolation: str | None = None,
    ) -> Any:
        """Apply this op to a batched tensor ``xs`` of shape ``(B, ...)`` on its current device (CPU or GPU).

        Built-in ops override this with vectorized PyTorch kernels so GPU batches run without CPU round-trips. This
        default applies ``apply`` per sample and stacks equal-shaped outputs; outputs of different shapes stay a list.
        """
        n = len(xs)
        items = [
            self.apply(
                xs[i],
                params,
                i,
                origin=None if origins is None else origins[i],
                key=key,
                interpolation=interpolation,
            )
            for i in range(n)
        ]
        if not items:
            return xs
        if all(
            getattr(v, "shape", None) == getattr(items[0], "shape", 0) for v in items
        ):
            if _is_torch_tensor(items[0]):
                import torch

                return torch.stack(items, dim=0)
            if isinstance(items[0], np.ndarray):
                return np.stack(items, axis=0)
        return items

    def apply_batch(
        self,
        xs: Any,
        params: dict[str, Any] | None = None,
        origins: Any = None,
        *,
        rng: np.random.Generator | None = None,
        record_params: bool = False,
    ) -> Any:
        """Apply this op to a batched dict of tensors or a batched tensor (CPU or GPU) with zero disk decode."""
        if isinstance(xs, Mapping):
            first = get_path(xs, self.sources[0])
            b = len(first)
            if params is None:
                rng = np.random.default_rng() if rng is None else rng
                shapes = self._batch_shapes(first, key=self.sources[0])
                params = self.draw(rng, shapes)
                params["_in"] = shapes
            out = dict(xs)
            first_val = None
            for idx, (src, tgt) in enumerate(zip(self.sources, self.targets)):
                val = get_path(xs, src)
                orig = origins.get(src) if isinstance(origins, Mapping) else origins
                interp = self.interpolation_for(src, idx)
                res = self.apply_batch_tensor(
                    val, params, origins=orig, key=src, interpolation=interp
                )
                if first_val is None:
                    first_val = val
                out = set_path(out, tgt, res)
            if self.extra_targets:
                for ek, ev in zip(
                    self.extra_targets, self.extra_outputs_batch(params, first_val)
                ):
                    out = set_path(out, ek, ev)
            if record_params:
                out["_params"] = [[self.sample_params(params, i)] for i in range(b)]
            return out

        if params is None:
            rng = np.random.default_rng() if rng is None else rng
            shapes = self._batch_shapes(xs)
            params = self.draw(rng, shapes)
            params["_in"] = shapes
        return self.apply_batch_tensor(xs, params, origins=origins)

    def apply_sample(
        self,
        sample: Mapping[str, Any],
        params: dict[str, Any],
        i: int,
        origin: np.ndarray | None = None,
        *,
        record_params: bool = False,
    ) -> dict[str, Any]:
        """Dict-in/dict-out application on a single sample without mutating ``sample``."""
        out = dict(sample)
        first_val = None
        for idx, (src, tgt) in enumerate(zip(self.sources, self.targets)):
            val = get_path(sample, src)
            interp = self.interpolation_for(src, idx)
            res = self.apply(
                val, params, i, origin=origin, key=src, interpolation=interp
            )
            if first_val is None:
                first_val = val
            out = set_path(out, tgt, res)
        if self.extra_targets:
            for extra_key, extra_val in zip(
                self.extra_targets, self.extra_outputs(params, i, first_val)
            ):
                out = set_path(out, extra_key, extra_val)
        if record_params:
            rec = list(out.get("_params", []))
            rec.append(self.sample_params(params, i))
            out["_params"] = rec
        return out

    def __call__(
        self,
        sample: Any,
        *,
        rng: np.random.Generator | None = None,
        record_params: bool = False,
    ) -> Any:
        """Single-sample execution on a plain Python dict (``Mapping``) or raw tensor; a batch dict raises ``ValueError``."""
        rng = np.random.default_rng() if rng is None else rng
        if isinstance(sample, Mapping):
            reject_batched_sample(self, sample, self.sources)
            first = get_path(sample, self.sources[0])
            shapes = self._sample_shape(first, key=self.sources[0])
            params = self.draw(rng, shapes)
            params["_in"] = shapes
            return self.apply_sample(sample, params, 0, record_params=record_params)
        shapes = self._sample_shape(sample)
        params = self.draw(rng, shapes)
        params["_in"] = shapes
        return self.apply(sample, params, 0)

    def _spatial_ndim(self, x: Any) -> int:
        if hasattr(x, "shape"):
            return min(self.ndim, len(x.shape))
        return self.ndim

    def _sample_shape(self, x: Any, *, key: str | None = None) -> np.ndarray:
        """Extract ``(1, ndim)`` spatial/temporal shape for one unbatched sample ``x``."""
        del key
        return spatial_shape_of(x, self._spatial_ndim(x))

    def _batch_shapes(self, xs: Any, *, key: str | None = None) -> np.ndarray:
        """Extract ``(B, ndim)`` spatial/temporal shapes for a batched tensor, array, or sequence ``xs``."""
        b = len(xs)
        nd = self._spatial_ndim(xs[0] if b > 0 else xs)
        if hasattr(xs, "shape") and len(xs.shape) > nd:
            sp = tuple(int(d) for d in xs.shape[-nd:])
            return np.broadcast_to(np.array(sp, dtype=np.int64), (b, nd)).copy()
        if isinstance(xs, (list, tuple)) and b > 0:
            return np.concatenate([self._sample_shape(v, key=key) for v in xs], axis=0)
        return np.ones((b, nd), dtype=np.int64)

    def signature(self) -> tuple:
        return (type(self).__name__,)
