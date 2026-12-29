"""Optional ``stable_datasets`` decoded-pixel buffer detection for view kernels."""

from __future__ import annotations

from typing import Any


_UNSET = object()
_canvas_cls: Any = _UNSET


def is_decoded_canvas(value: Any) -> bool:
    """Whether ``value`` is a :class:`stable_datasets.codecs.DecodedCanvas`.

    Image and video decoders return that object. A tensor batch is not one. When the datasets package is not
    installed this is false, so view kernels still run on tensors.
    """
    global _canvas_cls
    if _canvas_cls is _UNSET:
        try:
            from stable_datasets.codecs import DecodedCanvas

            _canvas_cls = DecodedCanvas
        except ImportError:
            _canvas_cls = None
    return _canvas_cls is not None and isinstance(value, _canvas_cls)
