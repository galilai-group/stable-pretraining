"""``Node``: the common base of ops and combinators, plus the single tree-walk primitive ``walk()``.

Every transform in a pipeline is a ``Node``: a leaf ``Op`` (no children) or a combinator (``Compose``,
``MultiView``, ``RandomApply``, ``RandomChoice``) whose ``children()`` are the nodes it contains. ``walk(node)`` visits a
tree depth-first, so analyzers, compilers and loaders never hand-roll ``isinstance`` ladders over combinator types.
``Combinator`` additionally holds the ``__call__`` / ``apply_batch`` / ``compile`` / ``explain`` entry points the four
combinators share; each subclass only supplies ``draw``, ``apply`` and its vectorized batch kernels.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any

import numpy as np

from ._paths import get_path, has_path, reject_batched_sample, spatial_shape_of


class Node:
    """A transform tree node: an ``Op`` leaf or a combinator with ``children()``."""

    record_params: bool = False
    fans_out: bool = False
    cpu_only: bool = False
    requires_cuda: bool = False

    def children(self) -> tuple[Node, ...]:
        """Direct child nodes (empty for a leaf ``Op``)."""
        return ()

    def _with_children(self, children: tuple[Node, ...]) -> Node:
        """A shallow copy of this combinator holding ``children`` in place of its own."""
        raise NotImplementedError

    def map_ops(self, fn: Callable[[Node], Node]) -> Node:
        """Rebuild this tree with ``fn`` applied to every leaf ``Op`` (untouched subtrees are shared, not copied)."""
        kids = self.children()
        if not kids:
            return fn(self)
        new = tuple(k.map_ops(fn) for k in kids)
        if all(a is b for a, b in zip(new, kids)):
            return self
        return self._with_children(new)

    def rewrite(self, fn: Callable[[Node], Node]) -> Node:
        """Rebuild this tree bottom-up, applying ``fn`` to every node (children first); unchanged subtrees are shared."""
        kids = self.children()
        node = self
        if kids:
            new = tuple(k.rewrite(fn) for k in kids)
            if not all(a is b for a, b in zip(new, kids)):
                node = self._with_children(new)
        return fn(node)

    def bound_to(self, col: str) -> Node:
        """This tree with every op that has no ``source`` bound to ``col`` (ops that name one are untouched)."""
        return self.map_ops(
            lambda op: op.bind_source(col) if hasattr(op, "bind_source") else op
        )

    def keeps_origin(self) -> bool:
        """True if every path through this node leaves a crop origin valid (it preserves origins or is pointwise)."""
        kids = self.children()
        if kids:
            return all(k.keeps_origin() for k in kids)
        return bool(
            getattr(self, "preserves_origin", False)
            or getattr(self, "pointwise", False)
        )

    def _region_step(self, source: str | None) -> bool | None:
        """One step of ``Compose.can_accept_region``: ``True``/``False`` decides it, ``None`` keeps scanning."""
        if getattr(self, "crops", False):
            return True
        if self.keeps_origin():
            return None
        return False

    def sample_params(self, params: Any, i: int) -> Any:
        """Sample ``i``'s drawn parameters as a plain (JSON-friendly) tree for ``_params`` recording."""
        raise NotImplementedError

    def compile(
        self,
        *,
        input_keys: Sequence[str] | None = None,
        features: Mapping[str, Any] | None = None,
        record_params: bool | None = None,
        warn_fusion_breaks: bool = True,
    ):
        """Compile this node into an integer-slot pipeline (zero dict lookups in the hot loop)."""
        from .compiler import compile_pipeline

        rec = self.record_params if record_params is None else bool(record_params)
        return compile_pipeline(
            self,
            input_keys=input_keys,
            features=features,
            record_params=rec,
            warn_fusion_breaks=warn_fusion_breaks,
        )

    def explain(self, *, emit_warnings: bool = True):
        """Static explanation of decode pushdown, fusion sites, and any fusion breaks."""
        from .explain import explain

        return explain(self, emit_warnings=emit_warnings)


def walk(node: Node) -> Iterator[Node]:
    """Yield ``node`` and every descendant, depth-first (pre-order)."""
    yield node
    for child in node.children():
        yield from walk(child)


def node_of(transform: Any) -> Any:
    """Return the underlying ``Node`` for ``transform`` (unwrapping ``CompiledPipeline``).

    Non-node objects (such as plain callables) are returned unchanged.
    """
    return (
        transform
        if isinstance(transform, Node)
        else getattr(transform, "transform", transform)
    )


def _external_origin(fn: Any) -> str | None:
    """``module.QualName`` of a class instance from another library, or ``None`` for a plain function or lambda."""
    cls = type(fn)
    if cls.__module__ in {"builtins", "__main__"} or cls.__name__ == "function":
        return None
    module = cls.__module__ or ""
    if module.startswith("stable_pretraining"):
        return None
    name = getattr(cls, "__qualname__", None) or cls.__name__
    return f"{module}.{name}" if module else name


def coerce_op(op: Any) -> Node:
    """Turn ``op`` into a native node.

    A ``{col: ...}`` mapping becomes a ``Compose`` bound to each column. A callable that is not already a node,
    including torchvision and other library ops, runs untouched inside an ``_UnmarkedCallable`` (one
    ``FusionBreakWarning``; ops before it still fuse).
    """
    if isinstance(op, Node):
        return op
    if isinstance(op, Mapping):
        from .compose import Compose

        return Compose(op)
    if callable(op):
        from .ops import _UnmarkedCallable

        return _UnmarkedCallable(op, external=_external_origin(op))
    raise TypeError(f"Expected an Op, combinator, or callable, got {type(op).__name__}")


def enable_compile_custom_ops(node: Node) -> None:
    """Opt every plain-callable wrapper inside ``node`` into ``torch.compile`` / ``jax.jit``."""
    from .ops import _UnmarkedCallable

    for sub in walk(node):
        if isinstance(sub, _UnmarkedCallable):
            sub.compile_custom_ops = True


def first_ops_by_key(transform: Any, value: Mapping[str, Any]) -> dict[str, Any]:
    """Map each external source key in ``value`` to the ``Op`` describing its shape.

    A ``FittedOp`` yields to any other op reading the same key.
    """
    from .ops import FittedOp, Op

    op_by_key: dict[str, Op] = {}
    for node in walk(transform):
        if isinstance(node, Op):
            for src in node.sources:
                if has_path(value, src):
                    prev = op_by_key.get(src)
                    if prev is None or (
                        isinstance(prev, FittedOp) and not isinstance(node, FittedOp)
                    ):
                        op_by_key[src] = node
    return op_by_key


def shapes_from_sample(
    transform: Any, sample: Mapping[str, Any]
) -> dict[str, np.ndarray]:
    """Infer ``(1, ndim)`` spatial/temporal shapes for every external source key read by ``transform``."""
    return {
        k: op._sample_shape(get_path(sample, k), key=k)
        for k, op in first_ops_by_key(transform, sample).items()
    }


def shapes_from_batch(
    transform: Any, batch: Mapping[str, Any]
) -> dict[str, np.ndarray]:
    """Infer ``(B, ndim)`` spatial/temporal shapes for every external source key in a batched tensor dict."""
    return {
        k: op._batch_shapes(get_path(batch, k), key=k)
        for k, op in first_ops_by_key(transform, batch).items()
    }


def batch_size_of(batch: Mapping[str, Any]) -> int:
    for v in batch.values():
        if isinstance(v, Mapping):
            return batch_size_of(v)
        if hasattr(v, "__len__"):
            return len(v)
    return 0


def is_batched_tensor_mapping(xs: Mapping[str, Any], sources: Sequence[str]) -> bool:
    """Return True when every present source value in ``xs`` is a batched tensor/array (not a ragged list)."""
    for s in sources:
        if has_path(xs, s):
            v = get_path(xs, s)
            if not (hasattr(v, "shape") and len(v.shape) >= 1):
                return False
    return True


def stack_batch_outputs(items: list[Any]) -> Any:
    """Stack a list of per-sample outputs (tensors, dicts, or lists of dicts/tensors)."""
    if not items:
        return items
    first = items[0]
    if isinstance(first, Mapping):
        out: dict[str, Any] = {}
        for k in first:
            if k == "_params":
                out[k] = [it[k] for it in items]
            else:
                out[k] = stack_batch_outputs([it[k] for it in items])
        return out
    if isinstance(first, list):
        return [stack_batch_outputs([it[j] for it in items]) for j in range(len(first))]
    if hasattr(first, "shape") and hasattr(first, "device"):
        import torch

        if isinstance(first, torch.Tensor):
            if all(
                isinstance(it, torch.Tensor) and it.shape == first.shape for it in items
            ):
                return torch.stack(items, dim=0)
            return items
    if isinstance(first, np.ndarray):
        if all(isinstance(it, np.ndarray) and it.shape == first.shape for it in items):
            return np.stack(items, axis=0)
        return items
    return items


def take_rows(value: Any, rows: np.ndarray, n: int) -> Any:
    """The ``rows`` of a batched ``value`` of ``n`` rows: tensors and arrays by index, lists per element, dicts per key.

    Anything that is not ``n`` rows long (scalars, strings, lists of dicts such as ``MultiView`` views) is kept whole.
    """
    import torch

    if isinstance(value, Mapping):
        return {k: take_rows(v, rows, n) for k, v in value.items()}
    if isinstance(value, torch.Tensor):
        return (
            value[torch.as_tensor(rows, device=value.device)]
            if value.ndim and value.shape[0] == n
            else value
        )
    if isinstance(value, np.ndarray):
        return value[rows] if value.ndim and value.shape[0] == n else value
    if isinstance(value, (list, tuple)):
        if len(value) == n and not any(isinstance(v, Mapping) for v in value):
            return [value[i] for i in rows.tolist()]
        return type(value)(take_rows(v, rows, n) for v in value)
    return value


def slice_params(params: Any, rows: np.ndarray, n: int) -> Any:
    """Drawn parameters of ``n`` samples cut down to ``rows``: every array of ``n`` rows, at any depth, is indexed.

    Parameters are per-sample arrays by convention (``extract_sample_params`` reads ``v[i]`` of every array), so a
    branch run on the rows it was chosen for sees exactly the values the per-sample ``apply`` reads.
    """
    return take_rows(params, rows, n)


def merge_rows(n: int, parts: Sequence[tuple[np.ndarray, Any]]) -> Any:
    """Reassemble ``n`` rows from ``parts`` of ``(rows, values)`` that together cover every row exactly once.

    Tensors of one trailing shape are scattered into one tensor of their promoted dtype; outputs of different shapes
    stay a list of per-row values (tensors of one shape are re-stacked by ``stack_batch_outputs``).
    """
    import torch

    if len(parts) == 1:
        return parts[0][1]
    values = [v for _, v in parts]
    if (
        all(isinstance(v, torch.Tensor) and v.ndim >= 1 for v in values)
        and len({tuple(v.shape[1:]) for v in values}) == 1
    ):
        dtype = values[0].dtype
        for v in values[1:]:
            dtype = torch.promote_types(dtype, v.dtype)
        out = torch.empty(
            (n, *values[0].shape[1:]), dtype=dtype, device=values[0].device
        )
        for rows, v in parts:
            out[torch.as_tensor(rows, device=out.device)] = v.to(dtype)
        return out
    items: list[Any] = [None] * n
    for rows, v in parts:
        for j, i in enumerate(rows.tolist()):
            items[i] = v[j]
    return stack_batch_outputs(items)


class Combinator(Node):
    """Shared entry points of ``Compose``, ``MultiView``, ``RandomApply`` and ``RandomChoice``.

    Subclasses provide ``draw``, ``apply`` and the vectorized ``_apply_batch_dict`` (batched tensor dicts) and, when
    they have one, ``_apply_batch_tensor`` (a raw batched tensor). Everything else, from parameter drawing to the
    per-sample fallback, lives here once.
    """

    def _head_op(self) -> Any | None:
        """The leaf ``Op`` whose shape helpers describe a raw (non-dict) input, if any."""
        return None

    def _raw_sample_shape(self, sample: Any) -> np.ndarray:
        head = self._head_op()
        return (
            head._sample_shape(sample)
            if head is not None
            else spatial_shape_of(sample, 2)
        )

    def _raw_batch_shapes(self, xs: Any) -> np.ndarray:
        head = self._head_op()
        if head is not None:
            return head._batch_shapes(xs)
        if hasattr(xs, "shape") and len(xs.shape) > 2:
            sp = tuple(int(d) for d in xs.shape[-2:])
            return np.broadcast_to(np.array(sp, dtype=np.int64), (len(xs), 2)).copy()
        return np.concatenate([spatial_shape_of(x, 2) for x in xs], axis=0)

    def _apply_batch_dict(
        self, xs: Mapping[str, Any], params: Any, n: int, rec: bool
    ) -> dict[str, Any]:
        raise NotImplementedError

    def _apply_batch_tensor(self, xs: Any, params: Any) -> Any:
        """Vectorized raw-tensor batch path; ``NotImplemented`` selects the per-sample fallback."""
        return NotImplemented

    def __call__(
        self,
        sample: Any,
        *,
        rng: np.random.Generator | None = None,
        record_params: bool | None = None,
    ) -> Any:
        """Single-sample execution on a plain Python dict or raw tensor (matches batched reference).

        A collated batch dict raises ``ValueError``: one call draws one random parameter, so use ``apply_batch``.
        """
        from .explain import check_fusion_breaks_once

        rng = np.random.default_rng() if rng is None else rng
        check_fusion_breaks_once(self)
        if isinstance(sample, Mapping):
            reject_batched_sample(self, sample, tuple(first_ops_by_key(self, sample)))
        shapes = (
            shapes_from_sample(self, sample)
            if isinstance(sample, Mapping)
            else self._raw_sample_shape(sample)
        )
        params = self.draw(rng, shapes)  # type: ignore[attr-defined]
        return self.apply(sample, params, 0, record_params=record_params)  # type: ignore[attr-defined]

    def apply_batch(
        self,
        xs: Any,
        params: Any = None,
        origins: Any = None,
        *,
        rng: np.random.Generator | None = None,
        record_params: bool | None = None,
    ) -> Any:
        """Apply every sample in a batch (dict of batched CPU/GPU tensors, list of dicts, or list of tensors).

        When ``params is None``, parameters are drawn from ``rng``. Batched tensor dicts run vectorized PyTorch
        kernels on their current device (CPU or GPU) with zero disk decode or CPU transfers.
        """
        from .explain import check_fusion_breaks_once

        rec = self.record_params if record_params is None else bool(record_params)
        check_fusion_breaks_once(self)
        if isinstance(xs, Mapping):
            n = batch_size_of(xs)
            if params is None:
                rng = np.random.default_rng() if rng is None else rng
                params = self.draw(rng, shapes_from_batch(self, xs))  # type: ignore[attr-defined]
            if origins is None and is_batched_tensor_mapping(xs, self.sources):  # type: ignore[attr-defined]
                return self._apply_batch_dict(xs, params, n, rec)
            items = [
                self.apply(  # type: ignore[attr-defined]
                    {k: v[i] for k, v in xs.items()},
                    params,
                    i,
                    origin=None
                    if origins is None
                    else (
                        origins[i]
                        if not isinstance(origins, Mapping)
                        else {k: v[i] for k, v in origins.items()}
                    ),
                    record_params=rec,
                )
                for i in range(n)
            ]
            return stack_batch_outputs(items)

        if params is None:
            rng = np.random.default_rng() if rng is None else rng
            params = self.draw(rng, self._raw_batch_shapes(xs))  # type: ignore[attr-defined]
        if origins is None and hasattr(xs, "shape") and hasattr(xs, "device"):
            out = self._apply_batch_tensor(xs, params)
            if out is not NotImplemented:
                return out
        items = [
            self.apply(
                x,
                params,
                i,
                origin=None if origins is None else origins[i],
                record_params=rec,
            )  # type: ignore[attr-defined]
            for i, x in enumerate(xs)
        ]
        return stack_batch_outputs(items)
