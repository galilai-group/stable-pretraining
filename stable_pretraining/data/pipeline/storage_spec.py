"""The storage layout a compiled pipeline wants, derived from its transform tree.

``keyint`` is the clip span ``(frames - 1) * stride + 1`` (16 when ``frames`` is omitted). ``fps`` is that window's
kept-frame rate against a 30 fps source. H.264 uses ``profile="baseline"``. An opaque callable before a crop or a
mask hides that geometry. A stride greater than one still selects restart-JPEG.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


_SOURCE_FPS = 30.0


@dataclass(frozen=True)
class VideoStorage:
    """Stand-in used when ``stable_datasets`` is not installed. Same fields the dataset package's spec takes."""

    codec: str
    profile: str
    short_edge_px: int | None = None
    keyint: int = 16
    fps: float | None = None
    crf: int = 23


@dataclass(frozen=True)
class ResizedImageStorage:
    """Stand-in for restart-coded image storage. ``restart_interval=1`` is one restart marker per MCU."""

    max_side: int | None = None
    max_size: int | tuple[int, int] | None = None
    quality: int | None = None
    restart_interval: int = 1


@dataclass
class _Facts:
    """Geometry a transform tree is allowed to impose on the stored bytes."""

    short_edge: int | None = None
    sparse: bool = False
    video: bool = False
    image: bool = False


def clip_timing(frames: int | None, stride: int) -> tuple[int, float]:
    """Return ``(keyint, fps)`` for a clip of ``frames`` frames at ``stride``.

    ``keyint`` is the window span in source frames. ``fps`` is how many of those frames a 30 fps source keeps per
    second. ``frames=None`` uses a 16-frame GOP and ``fps = 30 / stride``.
    """
    if isinstance(stride, bool):
        raise ValueError(f"stride must be an integer >= 1, got {stride!r}")
    stride = int(stride)
    if stride < 1:
        raise ValueError(f"stride must be an integer >= 1, got {stride!r}")
    if frames is None:
        return 16, _SOURCE_FPS / stride
    if isinstance(frames, bool) or not isinstance(frames, int) or frames < 1:
        raise ValueError(f"frames must be an integer >= 1, got {frames!r}")
    span = (frames - 1) * stride + 1
    return span, frames * _SOURCE_FPS / span


def _opaque(node: Any) -> bool:
    from .ops import Op, _UnmarkedCallable

    if isinstance(node, _UnmarkedCallable):
        return True
    return isinstance(node, Op) and not getattr(node, "is_recognized", True)


def _short_edge(resize: Any) -> int:
    size = resize.size
    if isinstance(size, int):
        return int(size)
    return int(min(size))


def _videoish(op: Any) -> bool:
    from .ops import PatchMask, UniformTemporalSubsample

    if isinstance(op, UniformTemporalSubsample):
        return True
    if isinstance(op, PatchMask) and getattr(op, "is_tubelet", False):
        return True
    sources = getattr(op, "sources", ()) or ()
    return any(src == "video" or str(src).startswith("video.") for src in sources)


def _imageish(op: Any) -> bool:
    sources = getattr(op, "sources", ()) or ()
    if any(src == "image" or str(src).startswith("image.") for src in sources):
        return True
    return getattr(op, "default_source", None) == "image"


def _note(op: Any, facts: _Facts, blocked: bool) -> None:
    from .ops import PatchMask, Resize

    if _videoish(op):
        facts.video = True
    if _imageish(op):
        facts.image = True
    if blocked:
        return
    if facts.short_edge is None and isinstance(op, Resize):
        facts.short_edge = _short_edge(op)
    if isinstance(op, PatchMask) and op.overwrites:
        facts.sparse = True


def _scan(node: Any, facts: _Facts, blocked: bool) -> bool:
    """Fold ``node`` into ``facts``. Return whether an opaque op now hides what follows."""
    from .compiler import CompiledPipeline
    from .compose import Compose
    from .multiview import MultiView
    from .random import RandomApply, RandomChoice

    if isinstance(node, CompiledPipeline):
        return _scan(node.transform, facts, blocked)
    if isinstance(node, MultiView):
        for branch in node.branches:
            _scan(branch, facts, blocked)
        return blocked
    if isinstance(node, RandomApply):
        return _scan(node.op, facts, blocked or node.p < 1.0)
    if isinstance(node, RandomChoice):
        for sub in node.ops:
            _scan(sub, facts, blocked)
        return blocked
    if isinstance(node, Compose):
        for op in node.ops:
            if _opaque(op):
                blocked = True
                continue
            if isinstance(op, (MultiView, RandomApply, RandomChoice, Compose)):
                blocked = _scan(op, facts, blocked)
                continue
            _note(op, facts, blocked)
        return blocked
    if node is None:
        return blocked
    if _opaque(node):
        return True
    _note(node, facts, blocked)
    return blocked


def decide_storage(
    transform: Any,
    *,
    frames: int | None = None,
    stride: int = 1,
    modality: str | None = None,
) -> str | None:
    """Return ``image``, ``video``, or ``None`` when the tree names no layout.

    ``frames`` (a clip length) selects video when the tree itself does not.
    """
    facts = _Facts()
    _scan(transform, facts, False)
    if modality is not None:
        if modality not in ("image", "video", "volume"):
            raise ValueError(
                f"modality must be 'image', 'video', or 'volume', got {modality!r}"
            )
        return modality
    if facts.video:
        return "video"
    if frames is not None:
        return "video"
    if facts.image or facts.short_edge is not None or facts.sparse:
        return "image"
    return None


def inferred_storage(
    transform: Any,
    *,
    frames: int | None = None,
    stride: int = 1,
    modality: str | None = None,
) -> Any:
    """Return the storage spec for ``transform``, or ``None`` for an unnamed layout.

    The classes come from ``stable_datasets`` when that package is installed, and otherwise from the stand-ins in
    this module (same fields).
    """
    kind = decide_storage(transform, frames=frames, stride=stride, modality=modality)
    if kind is None or kind == "volume":
        return None
    video_cls, image_cls = _storage_classes()
    if kind == "image":
        return image_cls()
    facts = _Facts()
    _scan(transform, facts, False)
    keyint, fps = clip_timing(frames, stride)
    codec = "jpeg" if facts.sparse or int(stride) > 1 else "h264"
    return video_cls(
        codec=codec,
        profile="baseline",
        short_edge_px=facts.short_edge,
        keyint=keyint,
        fps=fps,
        crf=23,
    )


def _storage_classes() -> tuple[type, type]:
    try:
        from stable_datasets import (
            ResizedImageStorage as image_cls,
            VideoStorage as video_cls,
        )
    except (ImportError, AttributeError):
        return VideoStorage, ResizedImageStorage
    return video_cls, image_cls
