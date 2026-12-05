"""How far the GUI tests reach inside the window, and how many sentences they write themselves.

A test that reads ``main_window._worker`` knows something a teacher cannot see, and a rename inside
the window breaks it for no reason: ``gui/_handles.py`` and ``tests/e2e/_drivers.py`` are how a test
reaches the window.  A test that asserts on a sentence of its own holds a copy of a text the app
renders from ``texts/``, which drifts the moment the wording changes.

Both numbers below are what ``tests/gui/`` holds today, and both may only go down.  Lowering one is
the edit a removal makes; raising one is a change to argue for in review, and the message names the
new number so it is never edited by accident.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator

from tests._repo import repo_root

#: The names a test holds the main window under.
WINDOW_NAMES = frozenset({"main_window", "window", "win", "app_window"})

WINDOW_READS = 1105
"""How often a GUI test reads a private attribute of the window: ``main_window._worker``."""

SENTENCE_LITERALS = 354
"""How often a GUI test asserts on a sentence it writes itself: three words or more."""

#: Three words are what makes a string a sentence rather than a name, a key or a path.
_SENTENCE_WORDS = 3


def _modules() -> Iterator[tuple[str, ast.Module]]:
    """Yield ``(path, tree)`` for every module of the GUI tests, the path relative to the root."""
    root = repo_root()
    for path in sorted((root / "tests" / "gui").rglob("*.py")):
        yield path.relative_to(root).as_posix(), ast.parse(path.read_text(encoding="utf-8"))


def _root_name(node: ast.expr) -> str:
    """Return the name *node* starts from: ``main_window`` for ``main_window._worker.isRunning``."""
    while isinstance(node, ast.Attribute):
        node = node.value
    return node.id if isinstance(node, ast.Name) else ""


def _private(node: ast.AST) -> bool:
    """Return whether *node* reads a private attribute: ``window._worker`` but not ``__class__``."""
    return (
        isinstance(node, ast.Attribute)
        and node.attr.startswith("_")
        and not node.attr.startswith("__")
    )


def _breakdown(counted: list[str]) -> str:
    """Return the files that hold most of *counted*, one line each."""
    per_file = sorted(
        {path: counted.count(path) for path in set(counted)}.items(),
        key=lambda one: (-one[1], one[0]),
    )
    return "\n".join(f"  {count:4d}  {path}" for path, count in per_file[:10])


def _sentence(node: ast.Assert) -> bool:
    """Return whether *node* compares against a string of three words or more."""
    for part in ast.walk(node.test):
        if isinstance(part, ast.Constant) and isinstance(part.value, str):
            words = [word for word in part.value.split() if any(c.isalpha() for c in word)]
            if len(words) >= _SENTENCE_WORDS:
                return True
    return False


def test_gui_tests_read_the_window_only_through_its_handles() -> None:
    """
    Given  every module of the GUI tests
    When   the reads of a private attribute of the window are counted
    Then   the count equals the budget, so reaching further in means editing the number
    """
    counted = [
        path
        for path, tree in _modules()
        for node in ast.walk(tree)
        if _private(node) and _root_name(node.value) in WINDOW_NAMES
    ]
    total = len(counted)
    assert total == WINDOW_READS, (
        f"tests/gui/ reads the window's private attributes {total} times, WINDOW_READS is "
        f"{WINDOW_READS}.\nReach the window through gui/_handles.py and tests/e2e/_drivers.py, "
        f"or set the new number.\n{_breakdown(counted)}"
    )


def test_gui_tests_assert_on_the_apps_own_sentences() -> None:
    """
    Given  every module of the GUI tests
    When   the asserts that compare against a sentence written in the test are counted
    Then   the count equals the budget, so a new literal means using ``texts/`` or editing it
    """
    counted = [
        path
        for path, tree in _modules()
        for node in ast.walk(tree)
        if isinstance(node, ast.Assert) and _sentence(node)
    ]
    total = len(counted)
    assert total == SENTENCE_LITERALS, (
        f"tests/gui/ asserts on {total} sentences of its own, SENTENCE_LITERALS is "
        f"{SENTENCE_LITERALS}.\nRender the line from texts/ and compare with it, or set the new "
        f"number.\n{_breakdown(counted)}"
    )
