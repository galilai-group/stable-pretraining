"""Stochastic combinators: ``RandomApply`` (probabilistic gate) and ``RandomChoice`` (one-of-N)."""

from __future__ import annotations

import copy
import dataclasses
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ._paths import get_path, has_path, set_path
from .compose import Compose
from .node import Combinator, Node, coerce_op, merge_rows, slice_params, take_rows
from .ops import Op
from .regions import Regions


def _branch_draw_args(
    op: Node, shapes: Any, in_s: np.ndarray
) -> tuple[Any, np.ndarray]:
    """``(draw_arg, op_in)`` for one branch: combinators see the whole shape map, leaf ops their own source's shape."""
    if not isinstance(shapes, Mapping):
        return in_s, in_s
    op_in = np.atleast_2d(np.asarray(shapes.get(op.sources[0], in_s), dtype=np.int64))
    return (shapes if isinstance(op, Combinator) else op_in), op_in


def _leading_in_shape(node: Node, shapes: Any) -> np.ndarray:
    if isinstance(shapes, Mapping):
        ref = next(iter(shapes.values()))
        return np.atleast_2d(
            np.asarray(shapes.get(node.sources[0], ref), dtype=np.int64)
        )
    return np.atleast_2d(np.asarray(shapes, dtype=np.int64))


def _apply_inner(op: Node, x: Any, p: Any, i: int, origin: Any) -> Any:
    if isinstance(x, Mapping):
        if isinstance(op, Op):
            return op.apply_sample(x, p, i, origin=origin, record_params=False)
        return op.apply(x, p, i, origin=origin, record_params=False)
    return op.apply(x, p, i, origin=origin)


def _fold_apply(node: Node) -> Node:
    if not isinstance(node, RandomApply) or node.record_params:
        return node
    inner = node.op
    while (
        isinstance(inner, Compose) and len(inner.ops) == 1 and not inner.record_params
    ):
        inner = inner.ops[0]
    if not isinstance(inner, Op) or not dataclasses.is_dataclass(inner):
        return node
    if "p" not in {f.name for f in dataclasses.fields(inner)}:
        return node
    return dataclasses.replace(inner, p=node.p * float(inner.p))


def fold_random_apply(node: Node) -> Node:
    """``node`` with every ``RandomApply`` around a single op that has its own ``p`` folded into that op.

    ``RandomApply(ColorJitter(...), p=0.8)`` becomes ``ColorJitter(..., p=0.8 * child.p)``: the same marginal
    probability from one gate draw, and the op stays native (fusable). A ``RandomApply`` around several ops keeps its
    shared gate, since all of them must fire together.
    """
    return node.rewrite(_fold_apply)


class RandomApply(Combinator):
    """Apply ``op`` (or a sequence of ops) with probability ``p`` per sample."""

    def __init__(
        self,
        op: Any,
        p: float = 0.5,
        *,
        source: str | None = None,
        record_params: bool = False,
    ):
        if isinstance(op, (list, tuple)):
            op = Compose(op)
        self.op = coerce_op(op)
        if source is not None:
            self.op = self.op.bound_to(str(source))
        if not (0.0 <= p <= 1.0):
            raise ValueError(f"p must be in [0, 1], got {p}")
        self.p = float(p)
        self.record_params = bool(record_params)

    def __repr__(self) -> str:
        return f"RandomApply({self.op!r}, p={self.p})"

    def children(self) -> tuple[Node, ...]:
        return (self.op,)

    def _with_children(self, children: tuple[Node, ...]) -> RandomApply:
        new = copy.copy(self)
        new.op = children[0]
        return new

    def _head_op(self) -> Op | None:
        return self.op if isinstance(self.op, Op) else None

    @property
    def sources(self) -> tuple[str, ...]:
        return self.op.sources

    @property
    def targets(self) -> tuple[str, ...]:
        return self.op.targets

    @property
    def extra_targets(self) -> tuple[str, ...]:
        return getattr(self.op, "extra_targets", ())

    def signature(self) -> tuple:
        return ("RandomApply", self.p, self.op.signature())

    def draw(self, rng: np.random.Generator, shapes: Any) -> dict[str, Any]:
        in_s = _leading_in_shape(self, shapes)
        draw_arg = (
            shapes
            if isinstance(shapes, Mapping) and isinstance(self.op, Combinator)
            else in_s
        )
        apply_mask = rng.random(len(in_s)) < self.p
        inner = self.op.draw(rng, draw_arg)
        if isinstance(inner, dict) and "_in" not in inner:
            inner["_in"] = in_s
        return {"apply": apply_mask, "inner": inner, "_in": in_s}

    def out_shape(self, params: dict[str, Any], shapes: np.ndarray) -> np.ndarray:
        inner_s = np.asarray(self.op.out_shape(params["inner"], shapes), dtype=np.int64)
        return np.where(params["apply"][:, None], inner_s, shapes).astype(np.int64)

    def _note_out_shapes(
        self,
        params: dict[str, Any],
        cur_map: dict[str, np.ndarray],
        default_shape: np.ndarray,
    ):
        in_s = cur_map.get(self.sources[0], default_shape)
        out_s = np.asarray(self.out_shape(params, in_s), dtype=np.int64)
        for tgt in self.targets:
            cur_map[tgt] = out_s

    def regions(
        self,
        params: dict[str, Any],
        downstream: Regions | None = None,
        shapes: np.ndarray | None = None,
        *,
        source: str | None = None,
    ) -> Regions:
        in_s = params["_in"] if shapes is None else shapes
        ds = (
            Regions.full(self.out_shape(params, in_s))
            if downstream is None
            else downstream
        )
        applied_reg = self.op.regions(params["inner"], ds, in_s)
        skipped_reg = ds.clip(in_s)
        return Regions.select(params["apply"], applied_reg, skipped_reg)

    def out_origin(
        self,
        params: dict[str, Any],
        i: int,
        origin: np.ndarray | None,
        in_spatial: tuple[int, ...],
    ) -> np.ndarray | None:
        if origin is None or not params["apply"][i]:
            return origin
        return self.op.out_origin(params["inner"], i, origin, in_spatial)

    def sample_params(self, params: dict[str, Any], i: int) -> dict[str, Any]:
        applied = bool(params["apply"][i])
        return {
            "op": "RandomApply",
            "apply": applied,
            "inner": self.op.sample_params(params["inner"], i) if applied else None,
        }

    def apply(
        self,
        x: Any,
        params: dict[str, Any],
        i: int,
        origin=None,
        *,
        record_params: bool | None = None,
    ) -> Any:
        rec = self.record_params if record_params is None else bool(record_params)
        applied = bool(params["apply"][i])
        if not isinstance(x, Mapping):
            return (
                _apply_inner(self.op, x, params["inner"], i, origin) if applied else x
            )
        out = (
            _apply_inner(self.op, x, params["inner"], i, origin) if applied else dict(x)
        )
        if rec:
            out["_params"] = self.sample_params(params, i)
        return out

    def _apply_batch_dict(
        self, xs: Mapping[str, Any], params: dict[str, Any], n: int, rec: bool
    ) -> dict[str, Any]:
        mask = params["apply"]
        on, off = np.flatnonzero(mask), np.flatnonzero(~mask)
        if len(on) == 0:
            out = dict(xs)
        elif len(off) == 0:
            out = self.op.apply_batch(xs, params["inner"], record_params=False)
        else:
            cand = self.op.apply_batch(
                take_rows(xs, on, n),
                slice_params(params["inner"], on, n),
                record_params=False,
            )
            out = dict(xs)
            for tgt in (*self.targets, *self.extra_targets):
                if not has_path(xs, tgt):
                    raise ValueError(
                        f"RandomApply writes {tgt!r}, which its input lacks: skipped rows would have no value"
                    )
                kept = take_rows(get_path(xs, tgt), off, n)
                out = set_path(
                    out, tgt, merge_rows(n, [(on, get_path(cand, tgt)), (off, kept)])
                )
        if rec:
            out["_params"] = [self.sample_params(params, i) for i in range(n)]
        return out


class RandomChoice(Combinator):
    """Choose one transform from ``ops`` per sample according to optional weights ``p``."""

    def __init__(
        self,
        ops: Sequence[Any],
        p: Sequence[float] | None = None,
        *,
        source: str | None = None,
        record_params: bool = False,
    ):
        if not ops:
            raise ValueError("RandomChoice requires at least one op")
        self.ops: tuple[Any, ...] = tuple(coerce_op(op) for op in ops)
        if source is not None:
            self.ops = tuple(op.bound_to(str(source)) for op in self.ops)
        if p is None:
            self.probs: tuple[float, ...] = tuple(1.0 / len(self.ops) for _ in self.ops)
        else:
            probs = np.asarray(p, dtype=np.float64)
            if len(probs) != len(self.ops) or np.any(probs < 0) or probs.sum() <= 0:
                raise ValueError(
                    f"Invalid probabilities {p!r} for {len(self.ops)} choices"
                )
            probs = probs / probs.sum()
            self.probs = tuple(float(v) for v in probs)
        self.record_params = bool(record_params)

    def __repr__(self) -> str:
        return f"RandomChoice({list(self.ops)!r}, p={list(self.probs)!r})"

    def children(self) -> tuple[Node, ...]:
        return self.ops

    def _with_children(self, children: tuple[Node, ...]) -> RandomChoice:
        new = copy.copy(self)
        new.ops = tuple(children)
        return new

    def _head_op(self) -> Op | None:
        return self.ops[0] if isinstance(self.ops[0], Op) else None

    def _union(self, attr: str) -> tuple[str, ...]:
        out: dict[str, None] = {}
        for op in self.ops:
            out.update(dict.fromkeys(getattr(op, attr, ())))
        return tuple(out)

    @property
    def sources(self) -> tuple[str, ...]:
        return self._union("sources")

    @property
    def targets(self) -> tuple[str, ...]:
        return self._union("targets")

    @property
    def extra_targets(self) -> tuple[str, ...]:
        return self._union("extra_targets")

    def signature(self) -> tuple:
        return ("RandomChoice", self.probs, tuple(op.signature() for op in self.ops))

    def _region_step(self, source: str | None) -> bool | None:
        if all(getattr(sub, "crops", False) for sub in self.ops):
            return True
        return super()._region_step(source)

    def draw(self, rng: np.random.Generator, shapes: Any) -> dict[str, Any]:
        in_s = _leading_in_shape(self, shapes)
        choice = rng.choice(len(self.ops), size=len(in_s), p=self.probs).astype(
            np.int64
        )
        inner = []
        for op in self.ops:
            draw_arg, op_in = _branch_draw_args(op, shapes, in_s)
            p_k = op.draw(rng, draw_arg)
            if isinstance(p_k, dict) and "_in" not in p_k:
                p_k["_in"] = op_in
            inner.append(p_k)
        return {"choice": choice, "inner": inner, "_in": in_s}

    def out_shape(self, params: dict[str, Any], shapes: np.ndarray) -> np.ndarray:
        choice = params["choice"]
        out = np.empty_like(shapes, dtype=np.int64)
        for k, (op, p_k) in enumerate(zip(self.ops, params["inner"])):
            sel = choice == k
            if np.any(sel):
                out[sel] = np.asarray(op.out_shape(p_k, shapes), dtype=np.int64)[sel]
        return out

    def _note_out_shapes(
        self,
        params: dict[str, Any],
        cur_map: dict[str, np.ndarray],
        default_shape: np.ndarray,
    ):
        in_s = cur_map.get(self.sources[0], default_shape)
        out_s = np.asarray(self.out_shape(params, in_s), dtype=np.int64)
        for tgt in self.targets:
            cur_map[tgt] = out_s

    def regions(
        self,
        params: dict[str, Any],
        downstream: Regions | None = None,
        shapes: np.ndarray | None = None,
        *,
        source: str | None = None,
    ) -> Regions:
        in_s = params["_in"] if shapes is None else shapes
        ds = (
            Regions.full(self.out_shape(params, in_s))
            if downstream is None
            else downstream
        )
        branch_regs = [
            op.regions(p_k, ds, in_s) for op, p_k in zip(self.ops, params["inner"])
        ]
        return Regions.choose(params["choice"], branch_regs)

    def out_origin(
        self,
        params: dict[str, Any],
        i: int,
        origin: np.ndarray | None,
        in_spatial: tuple[int, ...],
    ) -> np.ndarray | None:
        if origin is None:
            return None
        k = int(params["choice"][i])
        return self.ops[k].out_origin(params["inner"][k], i, origin, in_spatial)

    def sample_params(self, params: dict[str, Any], i: int) -> dict[str, Any]:
        k = int(params["choice"][i])
        return {
            "op": "RandomChoice",
            "choice": k,
            "inner": self.ops[k].sample_params(params["inner"][k], i),
        }

    def apply(
        self,
        x: Any,
        params: dict[str, Any],
        i: int,
        origin=None,
        *,
        record_params: bool | None = None,
    ) -> Any:
        rec = self.record_params if record_params is None else bool(record_params)
        k = int(params["choice"][i])
        out = _apply_inner(self.ops[k], x, params["inner"][k], i, origin)
        if rec and isinstance(x, Mapping):
            out["_params"] = self.sample_params(params, i)
        return out

    def _apply_batch_dict(
        self, xs: Mapping[str, Any], params: dict[str, Any], n: int, rec: bool
    ) -> dict[str, Any]:
        choice = params["choice"]
        ran = []
        for k, (op, p_k) in enumerate(zip(self.ops, params["inner"])):
            rows = np.flatnonzero(choice == k)
            if len(rows):
                whole = len(rows) == n
                sub_xs, sub_p = (
                    (xs, p_k)
                    if whole
                    else (take_rows(xs, rows, n), slice_params(p_k, rows, n))
                )
                ran.append((rows, op.apply_batch(sub_xs, sub_p, record_params=False)))
        out = dict(xs)
        for tgt in (*self.targets, *self.extra_targets):
            parts = []
            for rows, res in ran:
                if has_path(res, tgt):
                    parts.append((rows, get_path(res, tgt)))
                elif has_path(xs, tgt):
                    parts.append((rows, take_rows(get_path(xs, tgt), rows, n)))
                else:
                    raise ValueError(
                        f"RandomChoice branches disagree on {tgt!r}: one writes it and another leaves it unset"
                    )
            out = set_path(out, tgt, merge_rows(n, parts))
        if rec:
            out["_params"] = [self.sample_params(params, i) for i in range(n)]
        return out
