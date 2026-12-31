"""``Compose``: sequential composition of ops and combinators, with backward ``Regions`` propagation."""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from ._paths import get_path, set_path
from .node import Combinator, Node, coerce_op, enable_compile_custom_ops
from .ops import ColorJitter, Flip, Op, PatchMask
from .regions import Regions


def _bind_entry(col: str, entry: Any) -> list[Node]:
    """The ops of one ``{col: entry}`` item (an op, a callable, or a sequence of them), bound to ``col``."""
    items = list(entry) if isinstance(entry, (list, tuple)) else [entry]
    out: list[Node] = []
    for item in items:
        node = coerce_op(item).bound_to(col)
        if isinstance(node, Compose) and not node.record_params:
            out.extend(node.ops)
        else:
            out.append(node)
    return out


def sparse_contrast_mask(
    ops: Sequence[Any],
    params: Sequence[Any],
    op_idx: int,
    stream_key: str | None,
    spatial_hw: tuple[int, int],
    *,
    device: Any,
    sample_idx: int | None = None,
):
    """Build a boolean pixel mask of downstream kept ``PatchMask`` patches for ``ColorJitter(contrast_pivot='view')``."""
    op = ops[op_idx]
    if (
        not isinstance(op, ColorJitter)
        or op.contrast == 0.0
        or op.contrast_pivot != "view"
    ):
        return None
    cur_key = stream_key
    flips_after: list[tuple[Flip, dict[str, Any]]] = []
    pm_op: PatchMask | None = None
    pm_params: dict[str, Any] | None = None
    for j in range(op_idx + 1, len(ops)):
        nxt = ops[j]
        if (
            cur_key is not None
            and hasattr(nxt, "sources")
            and cur_key not in nxt.sources
        ):
            continue
        if isinstance(nxt, PatchMask):
            pm_op = nxt
            pm_params = params[j]
            break
        if isinstance(nxt, Flip):
            flips_after.append((nxt, params[j]))
            if cur_key is not None:
                k_pos = nxt.sources.index(cur_key)
                cur_key = nxt.targets[k_pos]
            continue
        if getattr(nxt, "pointwise", False):
            if cur_key is not None and hasattr(nxt, "targets"):
                k_pos = nxt.sources.index(cur_key)
                cur_key = nxt.targets[k_pos]
            continue
        return None
    if pm_op is None or pm_params is None:
        return None

    import torch

    if pm_op.is_tubelet:
        raise ValueError(
            "ColorJitter(contrast_pivot='view') is not supported in front of a tubelet PatchMask"
        )
    h, w = int(spatial_hw[0]), int(spatial_hw[1])
    ph, pw = pm_op._patch_hw()
    if h % ph != 0 or w % pw != 0:
        return None
    gh, gw = h // ph, w // pw
    patch_idx = pm_params["patch_idx"]
    if sample_idx is not None:
        idx_t = torch.as_tensor(patch_idx[sample_idx], dtype=torch.long, device=device)
        grid = torch.zeros(gh * gw, dtype=torch.bool, device=device)
        grid[idx_t] = True
        mask = grid.view(gh, 1, gw, 1).expand(gh, ph, gw, pw).reshape(h, w)
        for fl, fp in reversed(flips_after):
            if fp["flip"][sample_idx]:
                mask = mask.flip(fl.axis % 2)
        return mask

    b = len(patch_idx)
    idx_t = torch.as_tensor(patch_idx, dtype=torch.long, device=device)
    grid = torch.zeros((b, gh * gw), dtype=torch.bool, device=device)
    grid.scatter_(1, idx_t, True)
    mask = grid.view(b, gh, 1, gw, 1).expand(b, gh, ph, gw, pw).reshape(b, 1, h, w)
    for fl, fp in reversed(flips_after):
        flips = fp["flip"]
        if np.any(flips):
            ax = -1 if (fl.axis % 2) == 1 else -2
            if np.all(flips):
                mask = mask.flip(ax)
            else:
                m_f = torch.as_tensor(flips, dtype=torch.bool, device=device).view(
                    b, 1, 1, 1
                )
                mask = torch.where(m_f, mask.flip(ax), mask)
    return mask


def check_contrast_pivot(ops: Sequence[Any]) -> None:
    """Raise ``ValueError`` when ``ColorJitter(contrast_pivot="view")`` reaches a tubelet ``PatchMask`` (unsupported).

    Runs when a ``Compose`` is built, so the mistake surfaces at construction instead of inside a worker's first batch.
    """
    for i, op in enumerate(ops):
        if (
            not isinstance(op, ColorJitter)
            or op.contrast == 0.0
            or op.contrast_pivot != "view"
        ):
            continue
        stream = set(op.sources)
        for nxt in ops[i + 1 :]:
            if not isinstance(nxt, Op):
                break
            if not stream & set(nxt.sources):
                continue
            if isinstance(nxt, PatchMask):
                if nxt.is_tubelet:
                    raise ValueError(
                        "ColorJitter(contrast_pivot='view') is not supported in front of a tubelet PatchMask"
                    )
                break
            if not (isinstance(nxt, Flip) or getattr(nxt, "pointwise", False)):
                break
            stream = set(nxt.targets)


class Compose(Combinator):
    """Sequential composition of ops and combinators.

    Supports both:

    - Dict-in / dict-out execution (``__call__(sample)``, ``apply(sample, params, i)``), with flat keys,
      dotted paths, list-valued shared keys, and optional ``record_params=True`` (writes ``_params``).
    - Raw tensor execution (``apply(tensor, params, i, origin=...)``) for ``Planner`` and reference tests.
    - Batched execution (``apply_batch(batch)``): per-sample random draws on a collated dict, a list of dicts or a
      list of tensors. ``__call__`` takes *one* sample: a collated batch dict (a source of rank 2 or more beside a
      ``label`` or ``sample_idx`` vector of the same leading length) raises ``ValueError`` instead of sharing one
      draw across every row.
    - Backward multi-box ``Regions`` propagation (handling ``Flip -> Crop``, ``Flip -> RRC``, and
      ``PatchMask`` sparse ``token_footprints``).

    Plain callables (including ``torchvision`` / ``torchaudio`` transforms) run untouched as ops. They are not
    rewritten into native ops. The native prefix before one still fuses; the callable emits a single
    ``FusionBreakWarning`` and breaks partial decode / GPU fusion from that point on.

    **Columns.** An op or bare callable without a ``source`` reads its modality default (``"image"``, ``"series"``,
    ...) when run on a plain dict, and is bound to a dataset column when a loader attaches the pipeline (see
    :func:`~stable_pretraining.data.pipeline.resolve_sources`). Bind them earlier with ``Compose(..., source="series")`` (every
    op without a ``source``, nested combinators included) or per column with dict entries::

        T.Compose(
            T.RandomCrop1D(512),
            {"series": bandstop_50hz},
            T.InstanceNorm1D(),
            source="series",
        )
        T.Compose(
            {
                "image": [T.Resize((64, 64)), T.Normalize()],
                "mask": T.Resize((64, 64), interpolation="nearest"),
            }
        )

    Args:
        source: column every op without its own ``source`` is bound to (an explicit ``source`` on an op wins).
        record_params: write each sample's drawn parameters to ``_params``.
        warn_fusion_breaks: set ``False`` to silence ``FusionBreakWarning`` for this pipeline.
        compile_custom_ops: explicit opt-in (default ``False``, never silent) wrapping every unrecognized custom
            callable with ``torch.compile`` (torch tensors) or ``jax.jit`` (JAX arrays), cached per backend, with a
            warning plus eager fallback if compilation fails and eager execution for numpy / PIL inputs. Always
            bypassed when a loader runs with ``reference=True``.
    """

    def __init__(
        self,
        *ops: Any,
        source: str | None = None,
        record_params: bool = False,
        warn_fusion_breaks: bool = True,
        compile_custom_ops: bool = False,
    ):
        if len(ops) == 1 and isinstance(ops[0], (list, tuple)):
            raw = ops[0]
        else:
            raw = ops
        flat: list[Any] = []
        for op in raw:
            if isinstance(op, Mapping):
                for col, entry in op.items():
                    flat.extend(_bind_entry(str(col), entry))
                continue
            coerced = coerce_op(op)
            if isinstance(coerced, Compose) and not coerced.record_params:
                flat.extend(coerced.ops)
            else:
                flat.append(coerced)
        if source is not None:
            flat = [op.bound_to(str(source)) for op in flat]
        from .random import fold_random_apply

        flat = [fold_random_apply(op) for op in flat]
        check_contrast_pivot(flat)
        self.ops: tuple[Any, ...] = tuple(flat)
        self.record_params = bool(record_params)
        self.warn_fusion_breaks = bool(warn_fusion_breaks)
        self.compile_custom_ops = bool(compile_custom_ops)
        if self.compile_custom_ops:
            enable_compile_custom_ops(self)

    def _with_children(self, children: tuple[Node, ...]) -> Compose:
        new = copy.copy(self)
        new.ops = tuple(children)
        return new

    def __repr__(self) -> str:
        return f"Compose({', '.join(map(repr, self.ops))})"

    def __len__(self) -> int:
        return len(self.ops)

    def __iter__(self):
        return iter(self.ops)

    def __getitem__(self, idx):
        return self.ops[idx]

    def children(self) -> tuple[Node, ...]:
        return self.ops

    def keeps_origin(self) -> bool:
        return all(op.keeps_origin() for op in self.ops)

    def _head_op(self) -> Op | None:
        return self.ops[0] if self.ops and isinstance(self.ops[0], Op) else None

    def sample_params(self, params: list[dict[str, Any]], i: int) -> list[Any]:
        return [op.sample_params(p, i) for op, p in zip(self.ops, params)]

    def _note_out_shapes(
        self,
        params: list[dict[str, Any]],
        cur_map: dict[str, np.ndarray],
        default_shape: np.ndarray,
    ):
        cur_map[self.targets[0]] = self.out_shape(params)

    def _apply_batch_tensor(self, xs: Any, params: list[dict[str, Any]]) -> Any:
        cur = xs
        for op_idx, (op, p) in enumerate(zip(self.ops, params)):
            if (
                isinstance(op, ColorJitter)
                and op.contrast_pivot == "view"
                and len(cur.shape) >= 4
            ):
                cmask = sparse_contrast_mask(
                    self.ops,
                    params,
                    op_idx,
                    None,
                    (int(cur.shape[-2]), int(cur.shape[-1])),
                    device=cur.device,
                )
                cur = op.apply_batch_tensor(cur, p, contrast_mask=cmask)
            elif isinstance(op, Op):
                cur = op.apply_batch_tensor(cur, p)
            else:
                cur = op.apply_batch(cur, p)
        return cur

    @property
    def sources(self) -> tuple[str, ...]:
        """External input keys read by this pipeline (before being written by an earlier op)."""
        written: set[str] = set()
        srcs: list[str] = []
        seen: set[str] = set()
        for op in self.ops:
            for s in op.sources:
                root = s.split(".", 1)[0]
                if s not in written and root not in written and s not in seen:
                    srcs.append(s)
                    seen.add(s)
            for t in op.targets:
                written.add(t)
            for et in getattr(op, "extra_targets", ()):
                written.add(et)
        return tuple(srcs)

    @property
    def targets(self) -> tuple[str, ...]:
        """All output keys written by ops in this pipeline."""
        tgts: list[str] = []
        seen: set[str] = set()
        for op in self.ops:
            for t in (*op.targets, *getattr(op, "extra_targets", ())):
                if t not in seen:
                    tgts.append(t)
                    seen.add(t)
        return tuple(tgts)

    def signature(self) -> tuple:
        """Hashable signature of each op's type and settings, in order."""
        return tuple(op.signature() for op in self.ops)

    def draw(self, rng: np.random.Generator, shapes: Any) -> list[dict[str, Any]]:
        """Draw per-op parameter dicts for a batch.

        ``shapes`` may be an ``(N, ndim)`` array (single-stream mode) or a ``dict[str, np.ndarray]``
        mapping source keys to ``(N, ndim)`` shape arrays (multi-field mode).
        """
        if isinstance(shapes, Mapping):
            cur_map = {
                k: np.atleast_2d(np.asarray(v, dtype=np.int64))
                for k, v in shapes.items()
            }
            default_shape = (
                next(iter(cur_map.values()))
                if cur_map
                else np.zeros((1, 2), dtype=np.int64)
            )
            params: list[dict[str, Any]] = []
            for op in self.ops:
                if isinstance(op, Combinator):
                    p = op.draw(rng, cur_map)
                    op._note_out_shapes(p, cur_map, default_shape)
                else:
                    src0 = op.sources[0]
                    in_s = cur_map.get(src0, default_shape)
                    p = op.draw(rng, in_s)
                    p["_in"] = in_s
                    out_s = np.asarray(op.out_shape(p, in_s), dtype=np.int64)
                    for tgt in op.targets:
                        cur_map[tgt] = out_s
                params.append(p)
            return params

        cur = np.atleast_2d(np.asarray(shapes, dtype=np.int64))
        params = []
        for op in self.ops:
            p = op.draw(rng, cur)
            if isinstance(p, dict):
                p["_in"] = cur
            params.append(p)
            cur = np.asarray(op.out_shape(p, cur), dtype=np.int64)
        return params

    def out_shape(
        self, params: list[dict[str, Any]], shapes: np.ndarray | None = None
    ) -> np.ndarray:
        if not self.ops:
            raise ValueError("an empty Compose has no output shape of its own")
        last_op, last_p = self.ops[-1], params[-1]
        return np.asarray(last_op.out_shape(last_p, last_p["_in"]), dtype=np.int64)

    def _active_indices(self, source: str | None) -> list[int]:
        if source is None:
            if not self.ops:
                return []
            # If every op shares a single stream or there is only one source, trace all ops.
            srcs = self.sources
            if len(srcs) <= 1:
                return list(range(len(self.ops)))
            source = srcs[0]
        tracked: set[str] = {source}
        active: list[int] = []
        for idx, op in enumerate(self.ops):
            op_srcs = op.sources
            op_tgts = op.targets
            if any(s in tracked for s in op_srcs):
                active.append(idx)
                for s, t in zip(op_srcs, op_tgts):
                    if s in tracked:
                        tracked.add(t)
                if op.fans_out:
                    tracked.update(op_tgts)
        return active

    def regions(
        self,
        params: list[dict[str, Any]],
        downstream: Regions | None = None,
        shapes: np.ndarray | None = None,
        *,
        source: str | None = None,
    ) -> Regions:
        """Propagate ``Regions`` backward through the chain to obtain the input boxes per sample."""
        if not self.ops:
            if downstream is not None:
                return downstream
            if shapes is not None:
                return Regions.full(shapes)
            raise ValueError("an empty Compose has no regions of its own")
        active = self._active_indices(source)
        if not active:
            if downstream is not None:
                return downstream
            if shapes is not None:
                return Regions.full(shapes)
            raise ValueError(f"No ops in Compose read source {source!r}")

        if downstream is None:
            last_idx = active[-1]
            last_op, last_p = self.ops[last_idx], params[last_idx]
            if last_op.fans_out:
                cur = last_op.regions(last_p, source=source)
                active = active[:-1]
            else:
                last_out = np.asarray(
                    last_op.out_shape(last_p, last_p["_in"]), dtype=np.int64
                )
                cur = Regions.full(last_out)
        else:
            cur = downstream

        for idx in reversed(active):
            op, p = self.ops[idx], params[idx]
            if isinstance(op, Combinator):
                cur = op.regions(p, cur, source=source)
            else:
                cur = op.regions(p, cur, p["_in"])
        return cur

    def region(
        self, params: list[dict[str, Any]], *, source: str | None = None
    ) -> np.ndarray:
        """``(N, 2 * ndim)`` enclosing input bounding box per sample (compatible with ``Planner``)."""
        if not self.ops:
            raise ValueError("an empty Compose has no region of its own")
        active = self._active_indices(source)
        first_p = params[active[0]]
        in_shapes = (
            first_p["_in"] if isinstance(first_p, dict) and "_in" in first_p else None
        )
        return self.regions(params, source=source).bounding_boxes(in_shapes)

    def can_accept_region(self, *, source: str | None = None) -> bool:
        """True if this chain can start from a partial region (a crop reachable via origin-preserving ops)."""
        for idx in self._active_indices(source):
            step = self.ops[idx]._region_step(source)
            if step is not None:
                return step
        return False

    def _region_step(self, source: str | None) -> bool | None:
        return self.can_accept_region(source=source)

    def out_origin(
        self,
        params: list[dict[str, Any]],
        i: int,
        origin: np.ndarray | None,
        in_spatial: tuple[int, ...],
    ) -> np.ndarray | None:
        cur_origin = origin
        cur_spatial = in_spatial
        for op, p in zip(self.ops, params):
            cur_origin = op.out_origin(p, i, cur_origin, cur_spatial)
            if cur_origin is None:
                return None
            out_s = op.out_shape(p, p["_in"])[i]
            cur_spatial = tuple(int(v) for v in out_s)
        return cur_origin

    def _apply_tensor(
        self, x: Any, params: list[dict[str, Any]], i: int, origin=None
    ) -> Any:
        cur_origin = None if origin is None else np.asarray(origin, dtype=np.int64)
        if (
            cur_origin is not None
            and np.any(cur_origin != 0)
            and not self.can_accept_region()
        ):
            raise ValueError(
                "this chain reads the whole input, so it cannot start from a region"
            )
        for op_idx, (op, p) in enumerate(zip(self.ops, params)):
            nd = (
                p["_in"].shape[1]
                if isinstance(p, dict) and "_in" in p
                else getattr(op, "ndim", 2)
            )
            in_spatial = (
                tuple(int(s) for s in x.shape[-nd:]) if hasattr(x, "shape") else ()
            )
            if (
                isinstance(op, ColorJitter)
                and op.contrast_pivot == "view"
                and hasattr(x, "device")
                and len(in_spatial) == 2
            ):
                cmask = sparse_contrast_mask(
                    self.ops,
                    params,
                    op_idx,
                    None,
                    in_spatial,
                    device=x.device,
                    sample_idx=i,
                )
                x = op.apply(x, p, i, origin=cur_origin, contrast_mask=cmask)
            else:
                x = op.apply(x, p, i, origin=cur_origin)
            cur_origin = (
                op.out_origin(p, i, cur_origin, in_spatial)
                if cur_origin is not None
                else None
            )
        return x

    def _apply_dict(
        self,
        sample: Mapping[str, Any],
        params: list[dict[str, Any]],
        i: int,
        origin=None,
        *,
        record_params: bool = False,
    ) -> dict[str, Any]:
        out = dict(sample)
        origins: dict[str, np.ndarray | None] = {}
        if origin is not None:
            if isinstance(origin, Mapping):
                origins = {
                    k: (None if v is None else np.asarray(v, dtype=np.int64))
                    for k, v in origin.items()
                }
            elif self.sources:
                origins[self.sources[0]] = np.asarray(origin, dtype=np.int64)

        for op_idx, (op, p) in enumerate(zip(self.ops, params)):
            if isinstance(op, Combinator):
                op_orig = origins.get(op.sources[0]) if op.sources else None
                in_spatial: tuple[int, ...] = ()
                if op_orig is not None and op.sources:
                    val0 = get_path(out, op.sources[0])
                    if hasattr(val0, "shape"):
                        in_spatial = tuple(int(s) for s in val0.shape[-len(op_orig) :])
                out = op.apply(out, p, i, origin=op_orig, record_params=False)
                new_orig = (
                    op.out_origin(p, i, op_orig, in_spatial)
                    if (op_orig is not None and not op.fans_out)
                    else None
                )
                for tgt in op.targets:
                    origins[tgt] = new_orig
            else:
                first_val = None
                nd = p["_in"].shape[1] if "_in" in p else op.ndim
                for idx, (src, tgt) in enumerate(zip(op.sources, op.targets)):
                    val = get_path(out, src)
                    orig = origins.get(src)
                    in_spatial = (
                        tuple(int(s) for s in val.shape[-nd:])
                        if hasattr(val, "shape")
                        else ()
                    )
                    interp = op.interpolation_for(src, idx)
                    if (
                        isinstance(op, ColorJitter)
                        and op.contrast_pivot == "view"
                        and hasattr(val, "device")
                        and len(in_spatial) == 2
                    ):
                        cmask = sparse_contrast_mask(
                            self.ops,
                            params,
                            op_idx,
                            tgt,
                            in_spatial,
                            device=val.device,
                            sample_idx=i,
                        )
                        res = op.apply(
                            val,
                            p,
                            i,
                            origin=orig,
                            key=src,
                            interpolation=interp,
                            contrast_mask=cmask,
                        )
                    else:
                        res = op.apply(
                            val, p, i, origin=orig, key=src, interpolation=interp
                        )
                    if first_val is None:
                        first_val = val
                    out = set_path(out, tgt, res)
                    origins[tgt] = (
                        op.out_origin(p, i, orig, in_spatial)
                        if orig is not None
                        else None
                    )
                if op.extra_targets:
                    for ek, ev in zip(
                        op.extra_targets, op.extra_outputs(p, i, first_val)
                    ):
                        out = set_path(out, ek, ev)

        if record_params:
            out["_params"] = self.sample_params(params, i)
        return out

    def apply(
        self,
        x: Any,
        params: list[dict[str, Any]],
        i: int,
        origin=None,
        *,
        record_params: bool | None = None,
    ) -> Any:
        """Apply sample ``i`` through every op (handles both plain dicts and raw tensors)."""
        rec = self.record_params if record_params is None else bool(record_params)
        if isinstance(x, Mapping):
            return self._apply_dict(x, params, i, origin=origin, record_params=rec)
        return self._apply_tensor(x, params, i, origin=origin)

    def _apply_batch_dict(
        self,
        batch: Mapping[str, Any],
        params: list[dict[str, Any]],
        n: int,
        record_params: bool,
    ) -> dict[str, Any]:
        out = dict(batch)
        for op_idx, (op, p) in enumerate(zip(self.ops, params)):
            if isinstance(op, Combinator):
                out = op.apply_batch(out, p, record_params=False)
            else:
                first_val = None
                for idx, (src, tgt) in enumerate(zip(op.sources, op.targets)):
                    val = get_path(out, src)
                    interp = op.interpolation_for(src, idx)
                    if (
                        isinstance(op, ColorJitter)
                        and op.contrast_pivot == "view"
                        and hasattr(val, "device")
                        and hasattr(val, "shape")
                        and len(val.shape) >= 4
                    ):
                        cmask = sparse_contrast_mask(
                            self.ops,
                            params,
                            op_idx,
                            tgt,
                            (int(val.shape[-2]), int(val.shape[-1])),
                            device=val.device,
                        )
                        res = op.apply_batch_tensor(
                            val, p, key=src, interpolation=interp, contrast_mask=cmask
                        )
                    else:
                        res = op.apply_batch_tensor(
                            val, p, key=src, interpolation=interp
                        )
                    if first_val is None:
                        first_val = val
                    out = set_path(out, tgt, res)
                if op.extra_targets:
                    for ek, ev in zip(
                        op.extra_targets, op.extra_outputs_batch(p, first_val)
                    ):
                        out = set_path(out, ek, ev)
        if record_params:
            out["_params"] = [self.sample_params(params, i) for i in range(n)]
        return out
