"""Method presets: one folder per method.

Each method lives in ``stable_pretraining/methods/<name>/`` (forward function,
preset class, metadata, and any method-specific losses or modules). Public names
are resolved lazily from the folders, so ``from stable_pretraining.methods import
SimCLR`` imports only the SimCLR folder. See :class:`Method` for the contract every
method follows and :func:`list_methods` to enumerate them.
"""

from __future__ import annotations

import importlib

from ._registry import export_index, export_sources, list_methods, package_names

# Base API, imported on first use so that importing this package (e.g. for the
# registry) does not import Lightning.
_BASE_NAMES = (
    "FAMILIES",
    "Citation",
    "Method",
    "MethodMeta",
    "MethodOutput",
    "images",
    "multi_crop",
    "trains_when",
    "two_views",
)


def __getattr__(name: str):
    if name in _BASE_NAMES:
        value = getattr(importlib.import_module(f"{__name__}._base"), name)
    elif (package := export_index().get(name)) is not None and export_sources(package)[
        name
    ] != "forward":
        value = getattr(importlib.import_module(f"{__name__}.{package}"), name)
    elif name in package_names():
        # ``stable_pretraining.methods.<package>`` without importing it first.
        return importlib.import_module(f"{__name__}.{name}")
    else:
        # Old module paths, e.g. ``stable_pretraining.methods.lewm_components``.
        from stable_pretraining._compat import moved_names_getattr

        return moved_names_getattr(__name__)(name)
    globals()[name] = value
    return value


def _public_names() -> list[str]:
    return sorted(
        n
        for n, package in export_index().items()
        if export_sources(package)[n] != "forward"
    )


__all__ = [
    "FAMILIES",
    "Citation",
    "Method",
    "MethodMeta",
    "MethodOutput",
    "images",
    "list_methods",
    "multi_crop",
    "trains_when",
    "two_views",
]
__all__ += _public_names()


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
