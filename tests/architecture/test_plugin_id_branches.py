"""An OCR engine is named in one module: a rule reads a field of it, never its id.

``domain/ocr_engines.py`` declares one constant per engine the app offers, and the fields they
stand for.  A module that names one of them is deciding something about *that* engine, which a
third engine would have to be added to — the pins only fall.  Two tables may name them, one
line each: the factory of ``infrastructure/stage_builder.py``, where an id meets its adapter, and
the labels of ``texts/addons.py``, which are wording.  A module that spells an id as a literal is
held by ``test_names_have_one_home``.
"""

from __future__ import annotations

import ast
from pathlib import Path

from tests._repo import package_root

#: Where the engine ids are declared: the one module that may name them all.
_HOME = "domain/ocr_engines.py"

#: How a declared engine id is spelled.
_PREFIX = "ENGINE_"

#: The engine ids still named elsewhere, per module: the factory and the labels, and nothing else.
_REFERENCES_LEFT: dict[str, int] = {
    "infrastructure/stage_builder.py": 2,  # the reader adapter of each engine
    "texts/addons.py": 4,  # the label and the hint of each engine
}


def _declared_ids(path: Path) -> set[str]:
    """Return the engine ids *path* declares: its module-level ``ENGINE_*`` names."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return {
        target.id
        for node in tree.body
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Name) and target.id.startswith(_PREFIX)
    }


def _references(path: Path, ids: set[str]) -> int:
    """Return how often *path* names one of *ids* (an import line is an alias, not a name)."""
    return sum(
        1
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.Name) and node.id in ids
    )


def test_an_engine_id_is_named_in_the_factory_and_the_labels_only() -> None:
    """
    Given  every module of the package
    When   the references to a declared engine id are counted per module
    Then   each names exactly as many as pinned, and no module branches on an engine any more
    """
    package = package_root()
    ids = _declared_ids(package / _HOME)
    counted = {
        module: references
        for path in sorted(package.rglob("*.py"))
        if (module := path.relative_to(package).as_posix()) != _HOME
        and (references := _references(path, ids))
    }

    off = {
        module: (counted.get(module, 0), pinned)
        for module in counted.keys() | _REFERENCES_LEFT.keys()
        if (pinned := _REFERENCES_LEFT.get(module, 0)) != counted.get(module, 0)
    }

    assert off == {}, (
        f"read a field of EngineInfo instead, or fix the pin (`module: (now, pinned)`): {off}"
    )
