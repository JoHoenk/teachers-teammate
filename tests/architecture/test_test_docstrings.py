"""Every test says what it needs, in a Given, a When and a Then.

A test's docstring is what the page of test specifications shows and what the reader of a failing
test reads first. One sentence in the shape of the three lines says what the test needs, what it
does and what it expects, so this test holds every collected test function to that shape.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator
from tests._repo import repo_root, suite_test_files

#: The three lines of a test's docstring, in the order it tells them.
SECTIONS = ("Given", "When", "Then")


_Function = ast.FunctionDef | ast.AsyncFunctionDef


def _collected(tree: ast.Module) -> Iterator[_Function]:
    """Yield every function pytest collects as a test: a module's, or a ``Test`` class's."""
    for node in tree.body:
        if isinstance(node, _Function) and node.name.startswith("test_"):
            yield node
        elif isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
            for member in node.body:
                if isinstance(member, _Function) and member.name.startswith("test_"):
                    yield member


def _untold(node: _Function) -> bool:
    """Return whether the docstring of *node* misses one of the three lines."""
    docstring = ast.get_docstring(node) or ""
    return not all(section in docstring for section in SECTIONS)


def test_every_test_says_given_when_and_then() -> None:
    """
    Given  every function pytest collects as a test
    When   its docstring is read
    Then   it names a Given, a When and a Then, so the specification page can show it
    """
    root = repo_root()
    missing = [
        (path.relative_to(root), node.lineno, node.name)
        for path in suite_test_files()
        for node in _collected(ast.parse(path.read_text(encoding="utf-8"), filename=str(path)))
        if _untold(node)
    ]

    assert not missing, "Write these docstrings as Given / When / Then:\n" + "\n".join(
        f"  {path}:{line}  {name}" for path, line, name in missing
    )
