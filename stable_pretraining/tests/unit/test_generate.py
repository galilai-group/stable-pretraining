"""The listing generator runs on every pull request, not only in the bot.

The ``generated-files`` workflow regenerates METHODS.md, the README / notices /
stub blocks and the docs pages after a merge. These tests render all of them
from the current method folders (without writing anything), so a ``meta.py`` or
folder that would break the bot fails the pull request instead.
"""

from __future__ import annotations

import ast

import pytest

from stable_pretraining import _generate
from stable_pretraining.methods import _registry

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def entries():
    return _generate.collect()


def test_one_entry_per_method_package(entries):
    assert sorted(e.package for e in entries) == sorted(_registry.package_names())
    names = [e.meta.name for e in entries]
    assert len(set(names)) == len(names), "two methods share a display name"
    assert len({e.cls.__name__ for e in entries}) == len(entries)


def test_rendering_is_deterministic(entries):
    assert _generate.committed_files(entries) == _generate.committed_files(
        _generate.collect()
    )
    assert _generate.docs_files(entries) == _generate.docs_files(entries)


def test_every_method_is_listed_everywhere(entries):
    files = {p.name: text for p, text in _generate.committed_files(entries).items()}
    pyi = files["__init__.pyi"]
    for e in entries:
        assert e.cls.__name__ in files["METHODS.md"], e.package
        assert e.meta.name in files["README.md"], e.package
        assert f"import {e.cls.__name__}" in pyi or f" {e.cls.__name__}," in pyi, (
            e.package
        )
    ast.parse(pyi)  # the stub stays valid Python


def test_every_method_has_a_docs_page(entries):
    docs = _generate.docs_files(entries)
    index = docs[_generate.DOCS_DIR / "api" / "methods.rst"]
    for e in entries:
        page = docs[_generate.DOCS_DIR / "api" / "methods" / f"{e.package}.rst"]
        assert e.cls.__name__ in page and e.forward_name in page, e.package
        assert f"methods/{e.package}" in index, e.package


def test_every_citation_key_is_in_the_generated_bibliography(entries):
    bib = _generate.render_bib(entries)
    for e in entries:
        if e.meta.citation is not None:
            assert f"{{{e.meta.citation.key}," in bib.replace(" ", ""), e.package


def test_marker_blocks_are_unique():
    text = "a\n<!-- BEGIN GENERATED: x (python -m stable_pretraining._generate) -->\n"
    text += "old\n<!-- END GENERATED: x -->\nb\n"
    out = _generate._replace_block(
        text, "x", "new", _generate.BEGIN, _generate.END, "f"
    )
    assert "new" in out and "old" not in out
    assert _generate._replace_block(out, "x", "", _generate.BEGIN, _generate.END, "f")
    with pytest.raises(RuntimeError, match="exactly one"):
        _generate._replace_block(
            "no markers", "x", "", _generate.BEGIN, _generate.END, "f"
        )
    with pytest.raises(RuntimeError, match="exactly one"):
        _generate._replace_block(
            text + text, "x", "", _generate.BEGIN, _generate.END, "f"
        )
