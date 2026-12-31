"""Column inference: bind every op and bare callable that has no ``source`` to a dataset column.

Ops are built without naming their column. Standing alone, an op reads its modality default (``"image"``,
``"series"``, ``"audio"``, ...). When a pipeline is attached via :meth:`~stable_pretraining.data.loader.PlanLoader.from_dataset` (
``PlanLoader.from_dataset(...)``, ``compile_pipeline(..., features=...)``), :func:`resolve_sources` binds the remaining
unset ops, in this precedence order:

1. an explicit ``source=`` on the op;
2. an enclosing ``Compose(..., source=...)`` or ``{col: ...}`` entry (applied when the pipeline is built);
3. the op's default column if an earlier op wrote it (``TimeMask`` after a ``LogMelSpectrogram(target="mel")``);
4. the single column its sibling ops in the same ``Compose`` explicitly name (a bare callable also follows the
   default column of its modality-specific siblings: ``RandomCrop1D(...)`` then ``fn`` reads ``"series"``);
5. the dataset schema: the op's default column when the dataset has it, otherwise the columns whose feature modality
   the op accepts (a bare callable accepts any data column, never a label). Several candidates raise a ``ValueError``
   listing them.

An op for which nothing applies keeps its default and fails later with the usual missing-column error.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .node import Combinator, Node, walk
from .ops import Op


__all__ = ["feature_modality", "resolve_sources"]

_NUMERIC = {
    "int8",
    "int16",
    "int32",
    "int64",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "float16",
    "float32",
    "float64",
}


def feature_modality(feature: Any) -> str | None:
    """Return the modality name of a dataset feature, or ``None`` for non-data fields.

    Returns one of ``image``, ``video``, ``volume``, ``audio``, ``series``,
    ``text``, ``tokens``, or ``None`` for labels and scalars.
    """
    from stable_datasets import (
        Array3D,
        Audio,
        ClassLabel,
        Image,
        Mask,
        Series,
        Text,
        Tokens,
        Value,
        Video,
    )
    from stable_datasets import Sequence as SequenceFeature
    from stable_datasets.core.features import Array4D, Volume

    if isinstance(feature, (Image, Mask)):
        return "image"
    if isinstance(feature, (Video, Array4D)):
        return "video"
    if isinstance(feature, (Array3D, Volume)):
        return "volume"
    if isinstance(feature, Audio):
        return "audio"
    if isinstance(feature, Series):
        return "series"
    if isinstance(feature, Tokens):
        return "tokens"
    if isinstance(feature, Text) or (
        isinstance(feature, Value) and feature.dtype == "string"
    ):
        return "text"
    if isinstance(feature, ClassLabel):
        return None
    if isinstance(feature, SequenceFeature):
        inner = feature.feature
        while isinstance(inner, SequenceFeature):
            inner = inner.feature
        if isinstance(inner, Value) and inner.dtype in _NUMERIC:
            return "series"
    return None


def _op_label(op: Op) -> str:
    return repr(op)


def _candidates(op: Op, features: Mapping[str, Any], avail: Sequence[str]) -> list[str]:
    if "*" in op.modalities:
        return [
            c
            for c in avail
            if c in features and feature_modality(features[c]) is not None
        ]
    return [
        c
        for c in avail
        if c in features and feature_modality(features[c]) in op.modalities
    ]


def _explicit_sources(node: Node, written: set[str]) -> set[str]:
    """Return dataset column names explicitly referenced by ops under ``node``.

    Renamed intermediates (such as ``target="v"``) are excluded.
    """
    leaves = [n for n in walk(node) if not n.children()]
    renamed = {t for n in leaves for s, t in zip(n.sources, n.targets) if s != t}
    found: set[str] = set()
    for n in leaves:
        if getattr(n, "has_source", False):
            found.update(s for s in n.sources if s not in renamed or s in written)
    return found


def _sibling_columns(
    node: Node, features: Mapping[str, Any], avail: Sequence[str]
) -> set[str]:
    """Return columns read by modality-specific ops under ``node``.

    Uses each op's explicit ``source`` or, if unset, its default column when
    present in the dataset. Bare callables follow these columns.
    """
    leaves = [
        n
        for n in walk(node)
        if not n.children() and isinstance(n, Op) and "*" not in n.modalities
    ]
    renamed = {t for n in leaves for s, t in zip(n.sources, n.targets) if s != t}
    cols: set[str] = set()
    for n in leaves:
        if n.has_source:
            cols.update(c for c in n.sources if c not in renamed)
        elif (
            isinstance(n.default_source, str)
            and n.default_source in avail
            and n.default_source in features
        ):
            cols.add(n.default_source)
    return cols


def _pick(
    op: Op,
    written: set[str],
    explicit: set[str],
    siblings: set[str],
    features: Mapping[str, Any],
    avail: Sequence[str],
) -> str | None:
    default = op.default_source if isinstance(op.default_source, str) else None
    if default is not None and default in written:
        return None
    if len(explicit) == 1:
        return next(iter(explicit))
    if "*" in op.modalities and len(siblings) == 1:
        return next(iter(siblings))
    if default is not None and default in avail and default in features:
        return None
    cands = _candidates(op, features, avail)
    if len(cands) == 1:
        return cands[0]
    if len(cands) > 1:
        raise ValueError(
            f"Cannot infer which column {_op_label(op)} reads: {cands} all match its modality. "
            f'Pass source="..." to the op, Compose(..., source="..."), or bind it with {{col: ...}}.'
        )
    return None


def _resolve(
    node: Node,
    written: set[str],
    explicit: set[str],
    siblings: set[str],
    features: Mapping[str, Any],
    avail: Sequence[str],
):
    if not node.children():
        if isinstance(node, Op) and not node.has_source:
            col = _pick(node, written, explicit, siblings, features, avail)
            if col is not None:
                node = node.bind_source(col)
        written.update(node.targets)
        written.update(getattr(node, "extra_targets", ()))
        return node

    from .compose import Compose
    from .multiview import MultiView

    scope, hints = explicit, siblings
    if isinstance(node, (Compose, MultiView)):
        scope = _explicit_sources(node, written) or explicit
        hints = _sibling_columns(node, features, avail) or siblings
    if isinstance(node, MultiView):
        new_children = tuple(
            _resolve(b, set(written), scope, hints, features, avail)
            for b in node.children()
        )
        written.update(node.targets)
    elif isinstance(node, Combinator) and not isinstance(node, Compose):
        new_children = tuple(
            _resolve(c, set(written), scope, hints, features, avail)
            for c in node.children()
        )
        for c in new_children:
            written.update(c.targets)
            written.update(getattr(c, "extra_targets", ()))
    else:
        new_children = tuple(
            _resolve(c, written, scope, hints, features, avail) for c in node.children()
        )
    if all(a is b for a, b in zip(new_children, node.children())):
        return node
    return node._with_children(new_children)


def resolve_sources(
    transform: Any, *, features: Mapping[str, Any], columns: Sequence[str] | None = None
) -> Any:
    """``transform`` with every op that has no ``source`` bound to a column of ``features`` (see the module docstring).

    ``columns`` restricts the candidate columns (a loader's ``columns=[...]``). Returns ``transform`` itself when
    nothing needs binding, and never mutates the ops it was given.
    """
    from .node import coerce_op

    node = coerce_op(transform)
    avail = list(features) if columns is None else list(columns)
    return _resolve(node, set(), set(), set(), features, avail)
