"""A plug-in is named in one place: a rule reads a field of it, never its id.

``domain/ocr_engines.py`` declares one constant per engine the app offers, and the fields they
stand for; ``domain/providers.py`` declares the provider ids the same way.  A module that names one
of them is deciding something about *that* plug-in, which a third one would have to be added to —
the pins only fall.  Two tables may name an engine, one line each: the factory of
``composition.py``, where an id meets its adapter, and the labels of ``texts/addons.py``, which are
wording.  An id spelled as a literal is a second home too, and the pins for those only fall.
"""

from __future__ import annotations

import ast
from pathlib import Path

from tests._repo import package_root

from ._strings import strings

#: Where the engine ids are declared: the one module that may name them all.
_HOME = "domain/ocr_engines.py"

#: The provider id ``domain/providers.py`` spells as ``OLLAMA_PROVIDER``, and where it is declared.
_PROVIDER_ID = "ollama"
_PROVIDER_HOME = "domain/providers.py"

#: The provider id still spelled as a literal elsewhere, per module: it names something that is not
#: the provider — an engine, a package to import or the program on disk.
_PROVIDER_LITERALS_LEFT: dict[str, int] = {
    "domain/ocr_engines.py": 1,  # the OCR engine of that name, not the provider
    "frozen_modes.py": 2,  # the ``ollama`` package: imported for the check, read for its version
    "infrastructure/ollama_install.py": 3,  # the program looked for, and started as ``serve``
}

#: How a declared engine id is spelled.
_PREFIX = "ENGINE_"

#: The engine ids still named elsewhere, per module: the factory and the labels, and nothing else.
_REFERENCES_LEFT: dict[str, int] = {
    "composition.py": 2,  # the reader adapter of each engine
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


def test_the_ollama_provider_id_is_spelled_in_domain_providers_only() -> None:
    """
    Given  every module of the package
    When   the string constants that spell the Ollama provider id are counted per module
    Then   each module spells exactly as many as pinned, so a freed slot is not reused
    """
    package = package_root()
    counted = {
        module: sum(1 for value in strings(path) if value == _PROVIDER_ID)
        for path in sorted(package.rglob("*.py"))
        if (module := path.relative_to(package).as_posix()) != _PROVIDER_HOME
    }
    counted = {module: count for module, count in counted.items() if count}

    off = {
        module: (counted.get(module, 0), pinned)
        for module in counted.keys() | _PROVIDER_LITERALS_LEFT.keys()
        if (pinned := _PROVIDER_LITERALS_LEFT.get(module, 0)) != counted.get(module, 0)
    }

    assert off == {}, (
        f"use OLLAMA_PROVIDER instead, or fix the pin (`module: (now, pinned)`): {off}"
    )
