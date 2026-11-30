"""A helper written out in two test files: it has one home, in ``tests/fakes/`` or a ``_helper``.

The double each file used to write for itself, the fixture building the same store, the same
three-line reader of a Word file — all of them drifted apart once and were found by hand.  This
test finds the next one: a top-level function of four or more statements whose body appears in two
test files fails, and the fix is a module beside the tests that imports it.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator

from tests._repo import repo_root, suite_test_files

SHORTEST = 4
"""How many statements a helper needs before a second copy is worth a home of its own."""


def _body(node: ast.FunctionDef | ast.AsyncFunctionDef) -> list[ast.stmt]:
    """Return what *node* does: its statements, without the docstring that names it."""
    return [
        stmt
        for stmt in node.body
        if not (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str)
        )
    ]


def _helpers() -> Iterator[tuple[str, str, str]]:
    """Yield ``(body, where, name)`` for every helper the test files define at the top."""
    root = repo_root()
    for path in suite_test_files():
        where = path.relative_to(root).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in tree.body:
            if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                continue
            if node.name.startswith("test"):
                continue
            body = _body(node)
            if len(body) < SHORTEST:
                continue
            yield ast.dump(ast.Module(body=body, type_ignores=[])), where, node.name


def test_no_helper_is_written_in_two_test_files() -> None:
    """
    Given  every test file of the suite
    When   the top-level helpers of four or more statements are grouped by their body
    Then   no body is written in two files: such a helper lives in tests/fakes/ or a shared module
    """
    seen: dict[str, list[str]] = {}
    for body, where, name in _helpers():
        seen.setdefault(body, []).append(f"{where}::{name}")

    shared = [
        copies for copies in seen.values() if len({copy.split("::")[0] for copy in copies}) > 1
    ]

    assert not shared, "a helper is written in more than one test file:\n" + "\n".join(
        "  " + " and ".join(copies) for copies in shared
    )
