"""Every module of the repository is a Python module the interpreter can parse.

A ``py_library`` hands its sources to the runner without compiling them, so a file that does not
parse is only seen by a test that imports it — and a module nobody imports in the suite is never
seen at all.  This test parses every one of them, wherever it lives.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator
from pathlib import Path

from tests._repo import repo_root

#: The folders whose modules must parse.
SCANNED = ("teachers_teammate", "tests", "tools")


def _modules() -> Iterator[Path]:
    """Yield every module of the scanned folders."""
    root = repo_root()
    for folder in SCANNED:
        yield from sorted((root / folder).rglob("*.py"))


def test_every_module_parses() -> None:
    """
    Given  every module of the package, the suite and the tools
    When   each one is read as Python
    Then   no file raises a SyntaxError
    """
    root = repo_root()
    broken: list[str] = []
    for path in _modules():
        try:
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except SyntaxError as exc:
            broken.append(f"  {path.relative_to(root)}:{exc.lineno}: {exc.msg}")
    assert not broken, "These modules do not parse:\n" + "\n".join(broken)


def test_the_scan_covers_the_source_tree() -> None:
    """
    Given  the folders this test scans
    When   they are walked
    Then   the package's entry point and a tools module are among them, so the scan is not empty
    """
    found = {path.relative_to(repo_root()).as_posix() for path in _modules()}

    assert "teachers_teammate/__main__.py" in found
    assert any(name.startswith("tools/") for name in found)
