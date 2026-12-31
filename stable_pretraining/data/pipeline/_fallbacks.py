"""``PerformanceWarning``: one deduplicated warning per reason whenever a fast path falls back to a slower one.

A native helper that could not be built, a codec accelerator that is not installed, a GPU kernel the host cannot run:
each calls ``warn_once(key, message, fix=...)`` where it degrades. The first call per ``key`` and process warns; every
call is recorded, so a loader's ``explain()`` lists the degraded paths in one place and tests can ``reset_fallbacks()``.
Dataloader workers are separate processes: each warns once for itself.

    PerformanceWarning(UserWarning)     filter or silence like any warning: ``warnings.simplefilter("ignore", PerformanceWarning)``
"""

from __future__ import annotations

import threading
import warnings


class PerformanceWarning(UserWarning):
    """A fast path is unavailable and a slower one runs instead; the message says what to install or change."""


_lock = threading.Lock()
_active: dict[str, str] = {}


def warn_once(
    key: str,
    message: str,
    *,
    fix: str | None = None,
    category: type[Warning] = PerformanceWarning,
    stacklevel: int = 2,
) -> bool:
    """Warn that a fallback is active, the first time ``key`` is seen in this process; True when it warned.

    ``fix`` (what to install or change) is appended to ``message``. ``stacklevel`` is ``warnings.warn``'s, counted
    from ``warn_once`` itself (the default 2 blames its caller).
    """
    if key in _active:
        return False
    text = f"stable_pretraining: {message}" + (f"; {fix}" if fix else "")
    with _lock:
        if key in _active:
            return False
        _active[key] = text
    warnings.warn(text, category, stacklevel=stacklevel)
    return True


def active_fallbacks() -> dict[str, str]:
    """``{key: message}`` of every fallback taken in this process so far, in the order they happened."""
    with _lock:
        return dict(_active)


def reset_fallbacks() -> None:
    """Forget every recorded fallback, so each warns again (tests)."""
    with _lock:
        _active.clear()
