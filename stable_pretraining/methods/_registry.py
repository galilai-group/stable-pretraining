"""Discovery of method folders.

Every subdirectory of ``stable_pretraining/methods`` that holds an ``__init__.py``
and a ``meta.py`` and does not start with ``_`` is a method package. Its ``__init__.py`` declares a
literal ``__all__``; the index from public name to package is built by reading
those files (no imports), so ``spt.methods.SimCLR`` imports only the SimCLR folder.
"""

from __future__ import annotations

import ast
import functools
import importlib
from pathlib import Path
from types import ModuleType
from typing import Any

METHODS_DIR = Path(__file__).resolve().parent
PACKAGE = "stable_pretraining.methods"

__all__ = [
    "export_index",
    "export_sources",
    "import_package",
    "iter_method_classes",
    "list_methods",
    "method_class_names",
    "names_from",
    "package_names",
    "read_exports",
    "resolve",
]


@functools.lru_cache(maxsize=None)
def package_names() -> tuple[str, ...]:
    """Names of all method packages, sorted."""
    return tuple(
        sorted(
            p.name
            for p in METHODS_DIR.iterdir()
            if p.is_dir()
            and not p.name.startswith(("_", "."))
            and (p / "__init__.py").is_file()
            and (p / "meta.py").is_file()
        )
    )


def read_exports(package: str) -> tuple[str, ...]:
    """Return the literal ``__all__`` of a method package without importing it."""
    path = METHODS_DIR / package / "__init__.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in tree.body:
        targets = []
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets = [node.target]
        if any(isinstance(t, ast.Name) and t.id == "__all__" for t in targets):
            try:
                names = ast.literal_eval(node.value)
            except ValueError as exc:
                raise ValueError(
                    f"{path}: __all__ must be a literal list of strings"
                ) from exc
            if not isinstance(names, (list, tuple)) or not all(
                isinstance(n, str) for n in names
            ):
                raise ValueError(f"{path}: __all__ must be a literal list of strings")
            if len(set(names)) != len(names):
                raise ValueError(f"{path}: __all__ has duplicate names")
            return tuple(names)
    raise ValueError(f"{path}: method packages must declare a literal __all__")


@functools.lru_cache(maxsize=None)
def export_sources(package: str) -> dict[str, str]:
    """Map each name in a package's ``__all__`` to the submodule it comes from.

    Every exported name must be imported in the package ``__init__.py`` with a
    relative import (``from .forward import simclr``); the submodule (``forward``,
    ``method``, ``loss``, ``callbacks``, ``modules``) decides where the name is
    re-exported: forward functions in :mod:`stable_pretraining.forward`, losses in
    :mod:`stable_pretraining.losses`, method classes at the top level.
    """
    path = METHODS_DIR / package / "__init__.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    sources: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module:
            for alias in node.names:
                sources[alias.asname or alias.name] = node.module.split(".")[0]
    exports = read_exports(package)
    missing = [n for n in exports if n not in sources]
    if missing:
        raise ValueError(
            f"{path}: exported names must be imported from a submodule of the "
            f"package with a relative import; not found: {missing}"
        )
    return {n: sources[n] for n in exports}


def names_from(submodule: str) -> dict[str, str]:
    """Map names exported from ``<package>.<submodule>`` to their package."""
    return {
        name: package
        for name, package in export_index().items()
        if export_sources(package)[name] == submodule
    }


@functools.lru_cache(maxsize=None)
def method_class_names() -> dict[str, str]:
    """Map each method class name to its package, read from ``method.py`` (no imports).

    A method class is an exported class defined in ``<package>/method.py`` whose
    body assigns ``meta``. These are the names exposed at the top level
    (``spt.SimCLR``).
    """
    found: dict[str, str] = {}
    for package in package_names():
        path = METHODS_DIR / package / "method.py"
        exports = export_sources(package)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in tree.body:
            if (
                isinstance(node, ast.ClassDef)
                and exports.get(node.name) == "method"
                and any(
                    isinstance(stmt, (ast.Assign, ast.AnnAssign))
                    and any(
                        isinstance(t, ast.Name) and t.id == "meta"
                        for t in (
                            stmt.targets
                            if isinstance(stmt, ast.Assign)
                            else [stmt.target]
                        )
                    )
                    for stmt in node.body
                )
            ):
                found[node.name] = package
    return found


@functools.lru_cache(maxsize=None)
def export_index() -> dict[str, str]:
    """Map every public name exported by a method package to that package."""
    index: dict[str, str] = {}
    for package in package_names():
        for name in read_exports(package):
            if name in index:
                raise ImportError(
                    f"{name!r} is exported by both methods.{index[name]} and "
                    f"methods.{package}; public names must be unique"
                )
            index[name] = package
    return index


def import_package(package: str) -> ModuleType:
    """Import ``stable_pretraining.methods.<package>``."""
    from stable_pretraining._compat import IMPORT_LOCK

    with IMPORT_LOCK:
        return importlib.import_module(f"{PACKAGE}.{package}")


def resolve(name: str) -> Any:
    """Return the object a method package exports under ``name``.

    Raises:
        AttributeError: if no method package exports ``name``.
    """
    package = export_index().get(name)
    if package is None:
        raise AttributeError(name)
    return getattr(import_package(package), name)


def iter_method_classes():
    """Yield every concrete :class:`~stable_pretraining.methods.Method` subclass."""
    from ._base import Method

    for package in package_names():
        module = import_package(package)
        for name in read_exports(package):
            obj = getattr(module, name)
            if (
                isinstance(obj, type)
                and issubclass(obj, Method)
                and not obj.__dict__.get("_abstract_method", False)
            ):
                yield obj


def list_methods(family: str | None = None) -> list[type]:
    """Return the method classes, optionally only those of one family.

    Args:
        family: A key of :data:`~stable_pretraining.methods.FAMILIES`
            (e.g. ``"contrastive"``), or ``None`` for all methods.
    """
    from ._base import FAMILIES

    if family is not None and family not in FAMILIES:
        raise ValueError(
            f"unknown family {family!r}; expected one of {sorted(FAMILIES)}"
        )
    classes = sorted(iter_method_classes(), key=lambda c: c.meta.name.lower())
    return [c for c in classes if family is None or c.meta.family == family]
