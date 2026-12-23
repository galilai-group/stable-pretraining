"""Every public name of the library before the method-folder reorganisation still resolves.

``fixtures/legacy_api.json`` is a frozen snapshot of the public API (module ->
{name: kind}) taken just before methods moved into
``stable_pretraining/methods/<name>/``. Old import paths must keep working, so
this file is never regenerated: names may be added to the library, never
removed from this list. If a name has to go, deprecate it first and remove it
from the snapshot in the same change, with a release note.
"""

from __future__ import annotations

import importlib
import inspect
import json
import types
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

SNAPSHOT = json.loads(
    (Path(__file__).parent / "fixtures" / "legacy_api.json").read_text()
)


def _kind(obj) -> str:
    if isinstance(obj, types.ModuleType):
        return "module"
    if inspect.isclass(obj):
        return "class"
    if inspect.isfunction(obj) or inspect.isbuiltin(obj):
        return "function"
    return "value"


@pytest.mark.parametrize("module_name", sorted(SNAPSHOT))
def test_legacy_names_resolve(module_name):
    module = importlib.import_module(module_name)
    missing, wrong = [], []
    for name, kind in SNAPSHOT[module_name].items():
        try:
            obj = getattr(module, name)
        except AttributeError:
            missing.append(name)
            continue
        if _kind(obj) != kind:
            wrong.append(f"{name}: expected {kind}, got {_kind(obj)}")
    assert not missing, f"{module_name}: names no longer importable: {missing}"
    assert not wrong, f"{module_name}: names changed kind: {wrong}"


def test_snapshot_is_not_empty():
    assert len(SNAPSHOT) > 100
    assert sum(map(len, SNAPSHOT.values())) > 500


def test_moved_module_aliases_are_the_new_modules():
    from stable_pretraining import _compat

    for old, new in _compat.MOVED_MODULES.items():
        assert importlib.import_module(old) is importlib.import_module(new), old


def test_moved_names_are_the_new_objects():
    from stable_pretraining import _compat

    for old_module, names in _compat.MOVED_NAMES.items():
        module = importlib.import_module(old_module)
        for name, new_module in names.items():
            assert getattr(module, name) is getattr(
                importlib.import_module(new_module), name
            ), f"{old_module}.{name}"


def test_moved_classes_pickle_under_their_new_path():
    import pickle

    from stable_pretraining.losses.joint_embedding import RINCELoss  # old path

    loss = RINCELoss()
    restored = pickle.loads(pickle.dumps(loss))
    assert type(restored) is RINCELoss
    assert type(restored).__module__ == "stable_pretraining.methods.rince.loss"


def test_hydra_style_targets_resolve():
    # ``_target_`` strings written in configs before the reorganisation.
    for target in (
        "stable_pretraining.losses.RINCELoss",
        "stable_pretraining.losses.NTXEntLoss",
        "stable_pretraining.forward.simclr",
        "stable_pretraining.methods.SimCLR",
        "stable_pretraining.SimCLR",
        "stable_pretraining.callbacks.CAPIEMA",
    ):
        module_name, _, attr = target.rpartition(".")
        assert getattr(importlib.import_module(module_name), attr) is not None


@pytest.mark.parametrize("old_first", [True, False])
def test_old_submodule_path_is_not_loaded_twice(old_first):
    # Run in a fresh interpreter: the bug this guards against depends on which
    # path is imported first.
    import subprocess
    import sys

    old = "stable_pretraining.methods.lewm_components.architecture"
    new = "stable_pretraining.methods.lewm.components.architecture"
    first, second = (old, new) if old_first else (new, old)
    code = (
        "import importlib, sys;"
        f"a = importlib.import_module({first!r});"
        f"b = importlib.import_module({second!r});"
        "sys.exit(0 if a is b else 1)"
    )
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


def test_moved_modules_are_attributes_of_their_parent():
    # ``spt.losses.adnce.ADNCELoss`` worked on main because the parent package
    # imported its submodules eagerly; it must keep working in a fresh process
    # where nothing was imported by path first.
    import subprocess
    import sys

    from stable_pretraining._compat import MOVED_MODULES

    code = (
        "import importlib, sys\n"
        "import stable_pretraining\n"
        f"old = {sorted(MOVED_MODULES)!r}\n"
        "bad = []\n"
        "for name in old:\n"
        "    obj = stable_pretraining\n"
        "    for part in name.split('.')[1:]:\n"
        "        try:\n"
        "            obj = getattr(obj, part)\n"
        "        except AttributeError:\n"
        "            bad.append(name); break\n"
        "print(bad); sys.exit(1 if bad else 0)\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr[-2000:]


LEGACY_ALL = json.loads(
    (Path(__file__).parent / "fixtures" / "legacy_all.json").read_text()
)


@pytest.mark.parametrize("module_name", sorted(LEGACY_ALL))
def test_star_import_keeps_every_legacy_public_name(module_name):
    # ``from <module> import *`` must still give everything it gave on main.
    module = importlib.import_module(module_name)
    missing = sorted(set(LEGACY_ALL[module_name]) - set(getattr(module, "__all__", ())))
    assert not missing, f"{module_name}.__all__ lost {missing}"
