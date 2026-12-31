"""``MultiView``: fixed-arity fanout producing several transformed views from one decoded input."""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ._paths import get_path, has_path, set_path
from .compose import Compose
from .node import Combinator, Node
from .regions import Regions


class MultiView(Combinator):
    """Fixed-arity fanout producing multiple transformed views from one decoded input.

    Accepts either:

    - a ``Sequence`` of branches (e.g. ``MultiView([global1, global2, local1, ...])``), returning
      ``{"views": [out_0, out_1, ...], ...}`` (so dotted paths like ``"views.0.image"`` address view 0), or
    - a ``Mapping`` of named branches (e.g. ``MultiView({"global": tf_g, "local": tf_l})``), returning
      ``{"global": out_g, "local": out_l, ...}``.

    Each view is a complete sample: with ``keep_unused=True`` (the default) it also carries every input key no branch
    consumes (``label``, ``sample_idx``, metadata), so ``views[i]["label"]`` works and the output holds nothing but the
    views; ``keep_unused=False`` leaves only what the branch produced. ``regions()`` computes the union of all branches'
    backward ``Regions`` so a codec decodes overlapping MCUs / chunks at most once per sample.
    """

    fans_out = True

    def __init__(
        self,
        views: Mapping[str, Any] | Sequence[Any],
        *,
        target: str = "views",
        keep_unused: bool = True,
        source: str | None = None,
        record_params: bool = False,
    ):
        if isinstance(views, Mapping):
            if not views:
                raise ValueError("MultiView requires at least one view branch")
            self.is_named = True
            self.names: tuple[str, ...] = tuple(str(k) for k in views)
            raw_branches = list(views.values())
        elif isinstance(views, Sequence) and not isinstance(views, (str, bytes)):
            if not views:
                raise ValueError("MultiView requires at least one view branch")
            self.is_named = False
            self.names = tuple(f"view_{i}" for i in range(len(views)))
            raw_branches = list(views)
        else:
            raise TypeError(
                f"MultiView expects a Mapping or Sequence of transforms, got {type(views).__name__}"
            )

        self.branches: tuple[Compose, ...] = tuple(
            b if isinstance(b, Compose) else Compose(b, source=source)
            for b in raw_branches
        )
        if source is not None:
            self.branches = tuple(b.bound_to(str(source)) for b in self.branches)
        self.target = str(target)
        self.keep_unused = bool(keep_unused)
        self.record_params = bool(record_params)

    def __len__(self) -> int:
        return len(self.branches)

    def __repr__(self) -> str:
        if self.is_named:
            inner = ", ".join(
                f"{k!r}: {b!r}" for k, b in zip(self.names, self.branches)
            )
            return f"MultiView({{{inner}}})"
        return f"MultiView([{', '.join(map(repr, self.branches))}])"

    def children(self) -> tuple[Node, ...]:
        return self.branches

    def _with_children(self, children: tuple[Node, ...]) -> MultiView:
        new = copy.copy(self)
        new.branches = tuple(children)
        return new

    def keeps_origin(self) -> bool:
        return False

    @property
    def sources(self) -> tuple[str, ...]:
        srcs: list[str] = []
        seen: set[str] = set()
        for b in self.branches:
            for s in b.sources:
                if s not in seen:
                    srcs.append(s)
                    seen.add(s)
        return tuple(srcs)

    @property
    def targets(self) -> tuple[str, ...]:
        if self.is_named:
            return self.names
        return (self.target,)

    def signature(self) -> tuple:
        if self.is_named:
            return (
                "MultiView",
                tuple(
                    (name, b.signature()) for name, b in zip(self.names, self.branches)
                ),
            )
        return ("MultiView", tuple(b.signature() for b in self.branches))

    def draw(self, rng: np.random.Generator, shapes: Any) -> dict[str, Any]:
        branch_params = [b.draw(rng, shapes) for b in self.branches]
        if isinstance(shapes, Mapping):
            in_s = {
                k: np.atleast_2d(np.asarray(v, dtype=np.int64))
                for k, v in shapes.items()
            }
        else:
            in_s = np.atleast_2d(np.asarray(shapes, dtype=np.int64))
        return {"branches": branch_params, "_in": in_s}

    def out_shape(self, params: dict[str, Any], shapes: Any = None) -> Any:
        return shapes

    def _note_out_shapes(
        self,
        params: dict[str, Any],
        cur_map: dict[str, np.ndarray],
        default_shape: np.ndarray,
    ):
        for b_idx, (b_name, br, bp) in enumerate(
            zip(self.names, self.branches, params["branches"])
        ):
            prefix = b_name if self.is_named else f"{self.target}.{b_idx}"
            if br.ops:
                br_out = br.out_shape(bp)
                for tgt in br.targets:
                    cur_map[f"{prefix}.{tgt}"] = br_out

    def regions(
        self,
        params: dict[str, Any],
        downstream: Regions | None = None,
        shapes: np.ndarray | None = None,
        *,
        source: str | None = None,
    ) -> Regions:
        """Union of every branch's required input ``Regions`` (deduplicated downstream by ``cover_grid``)."""
        branch_regions: list[Regions] = []
        for b, bp in zip(self.branches, params["branches"]):
            if source is not None and source not in b.sources:
                continue
            branch_regions.append(b.regions(bp, source=source))
        if not branch_regions:
            if shapes is not None:
                return Regions.full(shapes)
            raise ValueError(f"No MultiView branch reads source {source!r}")
        return Regions.union(branch_regions)

    def region(
        self, params: dict[str, Any], *, source: str | None = None
    ) -> np.ndarray:
        in_s = params.get("_in")
        if isinstance(in_s, Mapping):
            key = source if source is not None else self.sources[0]
            in_s = in_s.get(key)
        return self.regions(params, source=source).bounding_boxes(in_s)

    def out_origin(
        self,
        params: dict[str, Any],
        i: int,
        origin: np.ndarray | None,
        in_spatial: tuple[int, ...],
    ) -> np.ndarray | None:
        return None

    def _region_step(self, source: str | None) -> bool | None:
        return all(br.can_accept_region(source=source) for br in self.branches)

    def sample_params(self, params: dict[str, Any], i: int) -> Any:
        per_branch = [
            br.sample_params(bp, i) for br, bp in zip(self.branches, params["branches"])
        ]
        return dict(zip(self.names, per_branch)) if self.is_named else per_branch

    @staticmethod
    def _view_dict(branch: Compose, full_out: Mapping[str, Any]) -> dict[str, Any]:
        keys = list(branch.targets)
        if branch.record_params and "_params" in full_out:
            keys.append("_params")
        view: dict[str, Any] = {}
        for k in keys:
            if has_path(full_out, k):
                view = set_path(view, k, get_path(full_out, k))
        return view

    def _assemble(
        self, x: Mapping[str, Any], view_of: Any, params: dict[str, Any]
    ) -> dict[str, Any]:
        """Every view, each holding the kept inputs plus what ``view_of(branch, branch_params)`` builds for it."""
        consumed_roots = {s.split(".", 1)[0] for s in self.sources}
        kept = (
            {k: v for k, v in x.items() if k not in consumed_roots and k != "_params"}
            if self.keep_unused
            else {}
        )
        views = [
            {**kept, **view_of(b, bp)}
            for b, bp in zip(self.branches, params["branches"])
        ]
        return dict(zip(self.names, views)) if self.is_named else {self.target: views}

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
        if isinstance(x, Mapping):
            out = self._assemble(
                x,
                lambda b, bp: self._view_dict(
                    b, b.apply(x, bp, i, origin=origin, record_params=b.record_params)
                ),
                params,
            )
            if rec:
                out["_params"] = self.sample_params(params, i)
            return out

        views = [
            b.apply(x, bp, i, origin=origin)
            for b, bp in zip(self.branches, params["branches"])
        ]
        return dict(zip(self.names, views)) if self.is_named else views

    def _apply_batch_dict(
        self, xs: Mapping[str, Any], params: dict[str, Any], n: int, rec: bool
    ) -> dict[str, Any]:
        out = self._assemble(
            xs,
            lambda b, bp: self._view_dict(
                b, b.apply_batch(xs, bp, record_params=b.record_params)
            ),
            params,
        )
        if rec:
            out["_params"] = [self.sample_params(params, i) for i in range(n)]
        return out

    def _apply_batch_tensor(self, xs: Any, params: dict[str, Any]) -> Any:
        views = [
            b.apply_batch(xs, bp) for b, bp in zip(self.branches, params["branches"])
        ]
        return dict(zip(self.names, views)) if self.is_named else views


def direct_multiview(transform: Any) -> MultiView | None:
    """The ``MultiView`` that ``transform`` is, or the one that is a direct op of its ``Compose`` (its inputs are consumed)."""
    if isinstance(transform, MultiView):
        return transform
    if isinstance(transform, Compose):
        return next((op for op in transform.ops if isinstance(op, MultiView)), None)
    return None


def carry_unused(
    out: dict[str, Any], unused: Mapping[str, Any], multiview: MultiView | None
) -> dict[str, Any]:
    """Copy ``unused`` input columns into ``out`` without overwriting existing keys.

    When ``out`` holds a ``MultiView``'s views, each view receives the unused
    columns; otherwise they are attached at the top level.
    """
    if multiview is None:
        holders = [out]
    elif multiview.keep_unused:
        holders = (
            [out[n] for n in multiview.names]
            if multiview.is_named
            else out[multiview.target]
        )
    else:
        return out
    for holder in holders:
        for k, v in unused.items():
            holder.setdefault(k, v)
    return out
