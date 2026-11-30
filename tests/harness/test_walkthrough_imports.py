"""What the scripts CI injects into a bundle may import: only what the bundle carries.

``tests/e2e/walkthrough.py`` and ``tests/e2e/update_banner.py`` run inside the app's own process,
and in the bundle that process holds the app's modules, Qt, Pillow and python-docx — no test
framework, no ``QtTest``, nothing of ``tests``.  So the imports of each script are a closed list,
and a new one is a conscious edit of this file: the first bundle run proves it is there.

The one exception is the module beside the walkthrough: ``tests/e2e/_drivers.py`` drives the main
window, the walkthrough imports it as a module of its package in a checkout and as a file beside
itself in a bundle, and the container mount carries it (``tools/packaging/test_deb_install.sh``).
It is held to the same list as the scripts, so it can be no nest of test code either.
"""

from __future__ import annotations

import ast
from pathlib import Path

_E2E = Path(__file__).resolve().parents[1] / "e2e"

#: The scripts under test, each run by a bundle's own ``--_run_script``.
SCRIPTS = [
    _E2E / "walkthrough.py",
    _E2E / "update_banner.py",
]

#: The module a bundle mounts beside the walkthrough, which imports it.
DRIVER = _E2E / "_drivers.py"

#: What a script may import from ``tests``: the driver, by the two names it goes under — its
#: package path in a checkout and Bazel, its plain name beside the script in a bundle.
SIBLINGS = frozenset({"tests.e2e._drivers", "_drivers"})

#: The standard library the bundle carries.  ``collections.abc`` and
#: ``typing`` are here for the type annotations every module of the app uses.
STDLIB = frozenset(
    {
        "__future__",
        "argparse",
        "collections.abc",
        "contextlib",
        "ctypes",
        "dataclasses",
        "faulthandler",
        "json",
        "logging",
        "os",
        "pathlib",
        "shutil",
        "sys",
        "tempfile",
        "threading",
        "time",
        "tomllib",
        "traceback",
        "typing",
        "winreg",
    }
)

#: The third-party packages the bundle carries.
THIRD_PARTY = frozenset({"PySide6", "PIL", "docx"})

#: The app's own package: anything below it is in the bundle.
APP = "teachers_teammate"


def _imported(tree: ast.AST) -> set[str]:
    """Return what *tree* imports, each as far as the check needs it."""
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            names.add(node.module or "")
    return names


def _allowed(name: str) -> bool:
    """Whether *name* is in the bundle."""
    if name in SIBLINGS:
        return True
    if name == APP or name.startswith(APP + "."):
        return True
    if name.split(".", maxsplit=1)[0] in THIRD_PARTY:
        return True
    return name in STDLIB


def test_the_scripts_import_only_what_the_bundle_carries() -> None:
    """
    Given  the scripts CI injects into a bundle, and the driver mounted beside the walkthrough
    When   the imports of each are read
    Then   every one of them is a module the shipped bundle holds
    """
    for script in [*SCRIPTS, DRIVER]:
        tree = ast.parse(script.read_text(encoding="utf-8"), filename=str(script))

        assert _imported(tree), f"{script.name} imports nothing?"
        assert sorted(name for name in _imported(tree) if not _allowed(name)) == []


def test_the_scripts_import_nothing_from_the_tests() -> None:
    """
    Given  the scripts CI injects into a bundle
    When   the imports of each are read
    Then   nothing of ``tests`` is among them but the driver, which the mount carries too
    """
    for script in SCRIPTS:
        tree = ast.parse(script.read_text(encoding="utf-8"), filename=str(script))

        from_tests = {name for name in _imported(tree) if name.split(".")[0] == "tests"}
        assert from_tests - SIBLINGS == set()


def test_the_scripts_are_scripts_the_runner_can_execute() -> None:
    """
    Given  the scripts CI injects into a bundle
    When   the module level of each is read
    Then   it has a ``main`` entry and runs on ``__main__``, which is what the runner expects
    """
    for script in SCRIPTS:
        tree = ast.parse(script.read_text(encoding="utf-8"), filename=str(script))

        functions = {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
        guards = [
            node
            for node in tree.body
            if isinstance(node, ast.If) and ast.unparse(node.test) == "__name__ == '__main__'"
        ]
        assert "main" in functions, script.name
        assert guards, f'{script.name} has no `if __name__ == "__main__"` block'
