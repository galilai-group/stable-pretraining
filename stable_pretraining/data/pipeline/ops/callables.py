"""``_UnmarkedCallable``: a plain per-sample Python callable running inside a pipeline."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from .base import Op


class _UnmarkedCallable(Op):
    """Plain per-sample Python callable (``tensor -> tensor``) running inside a pipeline.

    Wraps a callable that is not a native op, including an external library transform, which runs untouched. It breaks
    partial decode / GPU fusion from this point (reported by ``explain()`` and one ``FusionBreakWarning``; silence
    with ``warn_fusion_breaks=False``). Native ops before it still fuse. ``external`` is the public name of that
    library class when the callable is one.
    ``compile_custom_ops`` (set by ``Compose(..., compile_custom_ops=True)``) opts it into ``torch.compile`` /
    ``jax.jit`` with an eager fallback, bypassed by ``reference=True``.

    Without a ``source`` it reads ``"image"`` on a plain dict and, once attached to a dataset, the one primary data
    column that no sibling op or enclosing ``Compose(source=...)`` / ``{col: ...}`` already names.
    """

    is_recognized = False
    modalities = ("*",)

    @property
    def cpu_only(self) -> bool:  # type: ignore[override]
        """Plain callables may use PIL / numpy / Python, so they run in CPU loader workers unless opted into compile."""
        return not self.compile_custom_ops

    def __init__(
        self,
        fn: Callable[[Any], Any],
        *,
        source: str | Sequence[str] | None = None,
        external: str | None = None,
        untranslated_reason: str | None = None,
        compile_custom_ops: bool = False,
    ):
        self.fn = fn
        self.name = getattr(fn, "__name__", type(fn).__name__)
        self.source = source  # type: ignore[assignment]
        self.target = None
        self.external = external
        self.untranslated_reason = untranslated_reason
        self.compile_custom_ops = bool(compile_custom_ops)
        self._compiled: dict[str, Any] = {}
        self._validate_keys()

    def _runner(self, x: Any) -> Callable[[Any], Any]:
        if not self.compile_custom_ops:
            return self.fn
        from ..kernels.trailing import resolve_custom_callable

        return resolve_custom_callable(self, x)

    def apply(self, x, params, i, origin=None, *, key=None, interpolation=None):
        return self._runner(x)(x)

    def signature(self) -> tuple:
        return ("Callable", self.name)

    def __repr__(self) -> str:
        return f"<callable {self.name}>"
