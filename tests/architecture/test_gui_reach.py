"""How far the GUI tests reach inside the window, and what they copy from the app.

A test that reads ``main_window._worker`` knows something a teacher cannot see, and a rename inside
the window breaks it for no reason: ``gui/_handles.py`` and ``tests/e2e/_drivers.py`` are how a test
reaches the window, and a private read of what the driver hands back counts the same.  A test that
calls ``main_window._on_file_done(`` says the event itself, where the window learns it from the
worker's signal: the run says what happened, so a test writes the events the run would say.  A test
that asserts on a sentence of its own holds a copy of a text the app renders from ``texts/``, which
drifts the moment the wording changes.  An asserted hex colour is the same copy of a role of
``gui/_theme.py``.

The numbers below are what ``tests/gui/`` holds today, and may only go down; there is no number for
colours, because there is no such assert.  Lowering one is the edit a removal makes; raising one is
a change to argue for in review, and the message names the new number so it is never edited by
accident.
"""

from __future__ import annotations

import ast
from functools import cache
import re

import pytest

from tests._repo import repo_root

#: The names a test holds the main window under.
WINDOW_NAMES = frozenset({"main_window", "window", "win", "app_window"})

#: What a driver's results start from.
DRIVER_ROOTS = frozenset({"driver", "MainWindowDriver"})

WINDOW_READS = 488
"""How often a GUI test reads or patches a private attribute of the window or of what its driver
returns."""

SENTENCE_LITERALS = 199
"""How often a GUI test asserts on a sentence it writes itself: three words or more."""

SLOT_CALLS = 53
"""How often a GUI test calls a private method of the window, a slot or a controller, by name."""

#: Three words are what makes a string a sentence rather than a name, a key or a path.
_SENTENCE_WORDS = 3

_HEX_COLOUR = re.compile(r"#(?:[0-9a-fA-F]{8}|[0-9a-fA-F]{6}|[0-9a-fA-F]{3,4})\b")


@cache
def _modules() -> tuple[tuple[str, ast.Module], ...]:
    """Return ``(path, tree)`` for every module of the GUI tests, the path relative to the root."""
    root = repo_root()
    return tuple(
        (path.relative_to(root).as_posix(), ast.parse(path.read_text(encoding="utf-8")))
        for path in sorted((root / "tests" / "gui").rglob("*.py"))
    )


def _private(node: ast.AST) -> bool:
    """Return whether *node* reads a private attribute: ``window._worker`` but not ``__class__``."""
    return (
        isinstance(node, ast.Attribute)
        and node.attr.startswith("_")
        and not node.attr.startswith("__")
    )


def _root_name(node: ast.expr) -> str:
    """Return the name *node* starts from: ``driver`` for ``driver.config_panel()._loading``."""
    while isinstance(node, (ast.Attribute, ast.Call, ast.Subscript)):
        node = node.func if isinstance(node, ast.Call) else node.value
    return node.id if isinstance(node, ast.Name) else ""


def _driven_names(scope: ast.AST) -> set[str]:
    """Return the names *scope* binds to what a driver returned."""
    driven: set[str] = set()
    for node in ast.walk(scope):
        if isinstance(node, ast.Assign) and _root_name(node.value) in DRIVER_ROOTS | driven:
            driven.update(t.id for t in node.targets if isinstance(t, ast.Name))
    return driven


def _driven_by_node(tree: ast.Module) -> dict[int, set[str]]:
    """Return, for each node of a function or class of *tree*, the names a driver bound there."""
    driven: dict[int, set[str]] = {}
    for scope in tree.body:
        if isinstance(scope, (ast.FunctionDef, ast.ClassDef)):
            names = _driven_names(scope)
            driven.update((id(node), names) for node in ast.walk(scope))
    return driven


def _patched(node: ast.AST) -> ast.expr | None:
    """Return what *node* patches by a private name: ``setattr(window, "_save", ...)``."""
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
        return None
    if node.func.attr != "setattr" or len(node.args) < 2:
        return None
    target, name = node.args[:2]
    if not (isinstance(name, ast.Constant) and isinstance(name.value, str)):
        return None
    return target if name.value.startswith("_") and not name.value.startswith("__") else None


def _window_reads(tree: ast.Module) -> int:
    """Return how many private reads and patches of *tree* reach into the window."""
    driven = _driven_by_node(tree)
    roots = WINDOW_NAMES | DRIVER_ROOTS
    reached = ((node, node.value if _private(node) else _patched(node)) for node in ast.walk(tree))
    return sum(
        1
        for node, target in reached
        if target is not None and _root_name(target) in roots | driven.get(id(node), set())
    )


def _private_calls(tree: ast.Module) -> int:
    """Return how many private methods of the window *tree* calls by name."""
    driven = _driven_by_node(tree)
    roots = WINDOW_NAMES | DRIVER_ROOTS
    return sum(
        1
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and _private(node.func)
        and _root_name(node.func.value) in roots | driven.get(id(node), set())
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
    counted = [path for path, tree in _modules() for _ in range(_window_reads(tree))]
    total = len(counted)
    assert total == WINDOW_READS, (
        f"tests/gui/ reads the window's private attributes {total} times, WINDOW_READS is "
        f"{WINDOW_READS}.\nReach the window through gui/_handles.py and tests/e2e/_drivers.py, "
        f"or set the new number.\n{_breakdown(counted)}"
    )


def test_gui_tests_do_not_call_the_windows_slots_by_name() -> None:
    """
    Given  every module of the GUI tests
    When   the calls of a private method of the window are counted
    Then   the count equals the budget, so a test that drives the window emits a signal or clicks
    """
    counted = [path for path, tree in _modules() for _ in range(_private_calls(tree))]
    total = len(counted)
    assert total == SLOT_CALLS, (
        f"tests/gui/ calls a private method of the window {total} times, SLOT_CALLS is "
        f"{SLOT_CALLS}.\nLet the scripted worker say the event, or click the handle, or set the "
        f"new number.\n{_breakdown(counted)}"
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


def _holds_colour(node: ast.AST, names: set[str]) -> bool:
    """Return whether *node* holds a hex colour, written out or under one of *names*."""
    return any(
        (
            isinstance(part, ast.Constant)
            and isinstance(part.value, str)
            and _HEX_COLOUR.search(part.value) is not None
        )
        or (isinstance(part, ast.Name) and part.id in names)
        for part in ast.walk(node)
    )


def _colour_asserts(tree: ast.Module) -> list[int]:
    """Return the lines of *tree* that assert on a hex colour."""
    names = {
        target.id
        for node in tree.body
        if isinstance(node, ast.Assign) and _holds_colour(node.value, set())
        for target in node.targets
        if isinstance(target, ast.Name)
    }
    return [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Assert) and _holds_colour(node.test, names)
    ]


def test_gui_tests_assert_on_colours_by_their_role() -> None:
    """
    Given  every module of the GUI tests
    When   the asserts that compare against a hex colour are collected
    Then   there is none: a test names the role of ``gui/_theme.py``
    """
    found = [f"  {path}:{line}" for path, tree in _modules() for line in _colour_asserts(tree)]

    assert not found, "Name the colour's role in gui/_theme.py:\n" + "\n".join(found)


@pytest.mark.parametrize(
    "source",
    [
        "main_window._worker",
        "driver.config_panel()._loading",
        "MainWindowDriver(win).check_page()._masking",
        "def f():\n    panel = driver.config_panel()\n    panel._loading",
        'monkeypatch.setattr(main_window, "_save_settings", save)',
    ],
)
def test_a_private_read_is_counted_however_the_window_is_reached(source: str) -> None:
    """
    Given  a private read or patch of the window, direct, through the driver or a local name
    When   the reads are counted
    Then   it is one
    """
    assert _window_reads(ast.parse(source)) == 1


@pytest.mark.parametrize(
    "source",
    [
        "main_window._on_file_done(event)",
        "win._run_controller._on_event(event)",
        "def f():\n    page = driver.check_page()\n    page._masking()",
    ],
)
def test_a_slot_call_is_counted_however_the_window_is_reached(source: str) -> None:
    """
    Given  a call of a private method of the window, direct, through a part or a driven name
    When   the calls are counted
    Then   it is one
    """
    assert _private_calls(ast.parse(source)) == 1


@pytest.mark.parametrize(
    "source",
    [
        'assert c == "#336699"',
        'assert c == "#ff336699"',
        'assert c == "#abcd"',
        'EXPECTED = "#336699"\nassert c == EXPECTED',
    ],
)
def test_a_hex_colour_is_found_in_every_notation(source: str) -> None:
    """
    Given  an assert on a hex colour, written out or under a module name
    When   the colour asserts are collected
    Then   it is found
    """
    assert len(_colour_asserts(ast.parse(source))) == 1
