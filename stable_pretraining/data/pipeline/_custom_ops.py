"""Reference-mode scope for custom callables (kept dependency-free so every execution path can import it)."""

from __future__ import annotations

import contextlib
import contextvars
from collections.abc import Iterator


_REFERENCE: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "stable_pretraining_custom_ops_reference", default=False
)


def in_reference_mode() -> bool:
    """True inside ``custom_ops_reference(True)``: custom callables must run eagerly, never compiled."""
    return _REFERENCE.get()


@contextlib.contextmanager
def custom_ops_reference(reference: bool) -> Iterator[None]:
    """Within the block, ``reference=True`` makes every custom callable run eagerly (never compiled)."""
    if not reference:
        yield
        return
    token = _REFERENCE.set(True)
    try:
        yield
    finally:
        _REFERENCE.reset(token)
