"""The guard: a forgotten argument fails instead of degrading.

A default that stands in for a collaborator — an optional service, a store built on the quiet, a
temperature the caller need not give — turns a missing argument into quiet wrong behaviour: the
check does not run, the wrong folder is read, another model's temperature is used.  These tests
read the sources and fail on such a default.
"""

from __future__ import annotations

import ast
import os
from pathlib import Path

PACKAGE = "teachers_teammate"

#: The one module that wires the concrete classes: it is where a store may be built.
COMPOSITION = f"{PACKAGE}/application/composition.py"

#: The modules that build the app's services for an entry point.  They may start without one;
#: nothing below them may.
ENTRY_POINTS = (
    COMPOSITION,
    f"{PACKAGE}/gui/composition.py",
    f"{PACKAGE}/cli.py",
    f"{PACKAGE}/cli_composition.py",
)

#: The collaborators a module must be given, never build for itself.
STORES = ("ModelStore", "TeacherWorkStore", "SpacyModels", "MachineKeyFacts")

#: The modules, besides the composition root, that wire concrete classes for an entry point.
WIRING = (
    COMPOSITION,
    f"{PACKAGE}/gui/composition.py",
    f"{PACKAGE}/gui/__main__.py",
    f"{PACKAGE}/cli_composition.py",
    f"{PACKAGE}/__main__.py",
    f"{PACKAGE}/frozen_modes.py",
)

#: What a default names when it guesses a notation instead of holding none.
NOTATIONS = frozenset({"plain", "markdown"})

#: The modules that build the model of an online provider; each is given a temperature.
MODEL_BUILDERS = (f"{PACKAGE}/infrastructure/llm_factory.py",)


def _root() -> Path:
    """Return the repository root, from the Bazel runfiles or from the source checkout."""
    runfiles = os.environ.get("TEST_SRCDIR", "")
    workspace = os.environ.get("TEST_WORKSPACE", "")
    if runfiles and workspace:
        return Path(runfiles) / workspace
    return Path(__file__).resolve().parents[2]


def _sources() -> dict[str, str]:
    """Return every module of the package, by its path from the root."""
    root = _root()
    return {
        str(path.relative_to(root)): path.read_text(encoding="utf-8")
        for path in sorted((root / PACKAGE).rglob("*.py"))
    }


def _functions(module: ast.Module) -> list[ast.FunctionDef | ast.AsyncFunctionDef]:
    """Return every function and method of *module*."""
    return [
        node
        for node in ast.walk(module)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]


def _temperature_has_a_default(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """Return whether *node* takes a ``temperature`` and gives it a value."""
    return any(
        arg.arg == "temperature" and default is not None
        for arg, default in zip(node.args.kwonlyargs, node.args.kw_defaults, strict=True)
    )


def _defaulted_parameters(node: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    """Return the parameters of *node* that are given a value."""
    positional = [*node.args.posonlyargs, *node.args.args]
    given = {arg.arg for arg in positional[len(positional) - len(node.args.defaults) :]}
    given |= {
        arg.arg
        for arg, default in zip(node.args.kwonlyargs, node.args.kw_defaults, strict=True)
        if default is not None
    }
    return given


def test_no_module_declares_an_optional_service() -> None:
    """
    Given  the modules below the entry points
    When   their sources are read for ``AppServices | None`` and ``set_service``
    Then   none holds one: a window is given the services it uses and never looks for them
    """
    findings = [
        f"{name}: AppServices | None"
        for name, text in _sources().items()
        if name not in ENTRY_POINTS and "AppServices | None" in text
    ]
    findings += [
        f"{name}: def set_service" for name, text in _sources().items() if "def set_service" in text
    ]

    assert not findings, (
        "A service is an argument, never something to look up later:\n" + "\n".join(findings)
    )


def _calls(text: str) -> set[str]:
    """Return the names *text* calls as a plain function or class: ``Name(...)``."""
    return {
        node.func.id
        for node in ast.walk(ast.parse(text))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }


def test_no_module_builds_its_own_store() -> None:
    """
    Given  every module of the package but the ones that wire an entry point
    When   its source is read for a call of ``ModelStore``, ``SpacyModels`` and the like
    Then   none builds one, in a default or anywhere else: it is given the one the app runs with
    """
    findings = [
        f"{name}: {store}()"
        for name, text in _sources().items()
        if name not in WIRING
        for store in sorted(_calls(text) & set(STORES))
    ]

    assert not findings, "Only the modules that wire an entry point build a store:\n" + "\n".join(
        findings
    )


def test_every_online_model_is_built_at_the_callers_temperature() -> None:
    """
    Given  ``build_llm`` and the ``create`` of every provider
    When   the ``temperature`` each takes is read
    Then   none has a default: a caller that skipped request_profile() fails instead of guessing
    """
    findings: list[str] = []
    for name, text in _sources().items():
        if name not in MODEL_BUILDERS and not name.startswith(
            f"{PACKAGE}/infrastructure/providers/"
        ):
            continue
        for node in _functions(ast.parse(text)):
            if node.name != "create" and not (node.name == "build_llm" and name in MODEL_BUILDERS):
                continue
            if not any(arg.arg == "temperature" for arg in node.args.kwonlyargs):
                findings.append(f"{name}: {node.name}:{node.lineno} takes no temperature")
            elif _temperature_has_a_default(node):
                findings.append(f"{name}: {node.name}:{node.lineno} has a default temperature")

    assert not findings, (
        "A model is built at the temperature its step's profile names:\n" + "\n".join(findings)
    )


def test_the_notation_of_a_text_is_always_given() -> None:
    """
    Given  every module of the package
    When   the parameters named ``text_format`` are read
    Then   none has a default: a forgotten notation reads as plain, so a Markdown document's
           marks would be lost without any error
    """
    findings = [
        f"{name}: {node.name}:{node.lineno}"
        for name, text in _sources().items()
        for node in _functions(ast.parse(text))
        if "text_format" in _defaulted_parameters(node)
    ]

    assert not findings, "A text says its notation:\n" + "\n".join(findings)


def _notation_default(node: ast.expr) -> bool:
    """Return whether *node* is a notation: ``"plain"``, ``PLAIN`` and their kin."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value.strip().lower() in NOTATIONS
    return isinstance(node, ast.Name) and node.id.strip().lower() in NOTATIONS


def _guessed_notation_fields(module: ast.Module) -> list[tuple[str, str, int]]:
    """Return the notation field of every class that is given a notation to start with."""
    found: list[tuple[str, str, int]] = []
    for node in ast.walk(module):
        if not isinstance(node, ast.ClassDef):
            continue
        for statement in node.body:
            if not isinstance(statement, ast.AnnAssign):
                continue
            if not isinstance(statement.target, ast.Name):
                continue
            name = statement.target.id
            if name != "text_format" and not name.endswith("_format"):
                continue
            if statement.value is not None and _notation_default(statement.value):
                found.append((node.name, name, statement.lineno))
    return found


def test_no_class_field_guesses_the_notation_of_a_text() -> None:
    """
    Given  every class field named ``text_format`` or ``*_format``
    When   the value it starts with is read
    Then   none names a notation: a forgotten one reads as plain, so a Markdown document's marks
           would be lost without any error
    """
    findings = [
        f"{name}: {class_name}.{field_name}:{lineno}"
        for name, text in _sources().items()
        for class_name, field_name, lineno in _guessed_notation_fields(ast.parse(text))
    ]

    assert not findings, "A text says its notation:\n" + "\n".join(findings)
