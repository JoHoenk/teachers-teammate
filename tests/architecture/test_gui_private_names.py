"""A GUI module imports another's public names: a shared helper has a module of its own.

``from .._model_fetch import _set_combo`` copies a private name into a second namespace: a rename
in the one home breaks every importer, and the helper cannot move without touching all of them.
A helper two modules use lives in a module of its own with a public name — ``gui/_busy.py`` for
the busy bar, the status lines and the combo helper, ``gui/_download_jobs.py`` for the jobs a
window starts — and a module keeps its own private names to itself.

The number below is what ``gui/`` holds today and may only go down.  Lowering it is the edit a
move makes; raising it is a change to argue for in review, and the message names the new number
so it is never edited by accident.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator
from pathlib import Path

from tests._repo import package_root
from tests.architecture._imports import absolute_module, names_a_module

PRIVATE_IMPORTS = 9
"""How often a module of ``gui/`` imports a private name of another module."""

_PACKAGE = "teachers_teammate"
_GUI = "gui"


def _modules() -> Iterator[tuple[str, Path, list[str]]]:
    """Yield ``(path, file, relative_to)`` for every module of ``gui/``."""
    package = package_root()
    for path in sorted((package / _GUI).rglob("*.py")):
        relative = path.relative_to(package)
        yield relative.as_posix(), path, list(relative.parts[:-1])


def _private_names(path: Path, relative_to: list[str], package: Path) -> list[str]:
    """Return the private names *path* imports from *package*.

    ``from . import _theme`` imports a module, which is the GUI's own spelling for its files; only a
    private *name* of a module counts.
    """
    found: list[str] = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if not isinstance(node, ast.ImportFrom):
            continue
        module = absolute_module(node, relative_to)
        if module.split(".")[0] != _PACKAGE:
            continue
        found += [
            f"{module}.{alias.name}"
            for alias in node.names
            if alias.name.startswith("_")
            and not alias.name.startswith("__")
            and not names_a_module(f"{module}.{alias.name}", package)
        ]
    return found


def _private_imports() -> dict[str, list[str]]:
    """Return ``{module: names}`` for every private name the GUI modules import from the package."""
    package = package_root()
    found = {
        path: names
        for path, file, relative_to in _modules()
        if (names := _private_names(file, relative_to, package))
    }
    return found


def _breakdown(found: dict[str, list[str]]) -> str:
    """Return the importing modules and their names, one line each."""
    return "\n".join(
        f"  {len(names):3d}  {path}: {', '.join(sorted(names))}"
        for path, names in sorted(found.items(), key=lambda one: (-len(one[1]), one[0]))
    )


def test_gui_modules_import_shared_helpers_by_their_public_names() -> None:
    """
    Given  every module of ``gui/``
    When   the imports of a private name from another module of the package are counted
    Then   the count equals the budget, so sharing a helper means giving it a public home
    """
    found = _private_imports()
    total = sum(len(names) for names in found.values())

    assert total == PRIVATE_IMPORTS, (
        f"gui/ imports {total} private names of other modules, PRIVATE_IMPORTS is "
        f"{PRIVATE_IMPORTS}.\nMove the helper into a module of its own with a public name, or set "
        f"the new number.\n{_breakdown(found)}"
    )


def test_the_rule_finds_a_private_name_and_skips_a_module(tmp_path: Path) -> None:
    """
    Given  a GUI module that imports a private name, a private module and a public name
    When   the private names it imports from the package are read
    Then   only the private name of a module is counted: the module and the public name are not
    """
    package = tmp_path / _PACKAGE
    (package / _GUI).mkdir(parents=True)
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / _GUI / "__init__.py").write_text("", encoding="utf-8")
    (package / _GUI / "_helper.py").write_text("toned = 1\n_hidden = 2\n", encoding="utf-8")
    user = package / _GUI / "_user.py"
    user.write_text(
        "from . import _helper\nfrom ._helper import _hidden, toned\n",
        encoding="utf-8",
    )

    assert _private_names(user, [_GUI], package) == [f"{_PACKAGE}.{_GUI}._helper._hidden"]
