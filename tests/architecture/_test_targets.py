"""The test targets of ``tests/BUILD``, as the scanning tests read them.

Two tests read the same file: the one that holds every test file to the target that runs it, and
the one that holds every requirement to a test above the adapter layer.  Both need the calls of
``app_test()`` and the labels they pass, so this module reads them once.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
import os
from pathlib import Path

#: ``tests/BUILD`` as Bazel's runfiles see it, or in the source tree when the test runs directly.
BUILD = (
    Path(os.environ["TEST_SRCDIR"]) / os.environ["TESTS_BUILD"]
    if os.environ.get("TEST_SRCDIR") and os.environ.get("TESTS_BUILD")
    else Path(__file__).resolve().parents[1] / "BUILD"
)

#: The layers of the app package, innermost first, with the label a test lists for each.
LAYERS = (
    ("//teachers_teammate:pkg_lib", "pkg"),
    ("//teachers_teammate:domain_lib", "domain"),
    ("//teachers_teammate:core_lib", "core"),
    ("//teachers_teammate:ports_lib", "ports"),
    ("//teachers_teammate:texts_lib", "texts"),
    ("//teachers_teammate:engines_lib", "engines"),
    ("//teachers_teammate:infrastructure_lib", "infrastructure"),
    ("//teachers_teammate:application_lib", "application"),
    ("//teachers_teammate:documents_lib", "documents"),
    ("//teachers_teammate:cli_lib", "cli"),
    ("//teachers_teammate:gui_layer_lib", "gui"),
)


@dataclass(frozen=True)
class Target:
    """One ``app_test()`` call: the file it runs, the labels it passes, its tags."""

    src: str
    labels: frozenset[str]
    extra_srcs: tuple[str, ...]
    tags: tuple[str, ...]

    @property
    def level(self) -> str:
        """Return the highest layer of the package this target imports."""
        level = ""
        for label, name in LAYERS:
            if label in self.labels:
                level = name
        return level


def name_of(src: str) -> str:
    """Return the target's name, as the macro derives it from the file."""
    return src.rsplit("/", maxsplit=1)[-1][: -len(".py")]


def _values(tree: ast.Module) -> dict[str, ast.expr]:
    """Return the module-level assignment of every name of *tree*."""
    found: dict[str, ast.expr] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name):
                found[target.id] = node.value
    return found


def _strings(node: ast.expr, values: dict[str, ast.expr]) -> tuple[str, ...]:
    """Return the strings an expression of *node* holds, in order, following module-level names."""
    if isinstance(node, ast.Constant):
        return (str(node.value),)
    if isinstance(node, ast.Name):
        assigned = values.get(node.id)
        return () if assigned is None else _strings(assigned, values)
    if isinstance(node, ast.List | ast.Tuple):
        return tuple(one for item in node.elts for one in _strings(item, values))
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _strings(node.left, values) + _strings(node.right, values)
    return ()


def _labels(node: ast.expr, values: dict[str, ast.expr]) -> frozenset[str]:
    """Return every string a dep expression of *node* holds, following module-level names."""
    return frozenset(_strings(node, values))


def calls() -> dict[str, Target]:
    """Return ``name → Target`` for every ``app_test()`` call of ``tests/BUILD``."""
    tree = ast.parse(BUILD.read_text(encoding="utf-8"))
    values = _values(tree)
    found: dict[str, Target] = {}
    for node in tree.body:
        call = getattr(node, "value", None)
        if not isinstance(call, ast.Call) or getattr(call.func, "id", "") != "app_test":
            continue
        keywords = {one.arg: one.value for one in call.keywords}
        src = ast.literal_eval(call.args[0])
        deps = keywords.get("deps")
        extra = keywords.get("extra_srcs")
        tags = keywords.get("tags")
        found[name_of(src)] = Target(
            src=src,
            labels=frozenset() if deps is None else _labels(deps, values),
            extra_srcs=_strings(extra, values) if extra else (),
            tags=tuple(ast.literal_eval(tags)) if tags else (),
        )
    return found


def suites() -> dict[str, tuple[str, ...]]:
    """Return ``name → tags`` of every ``test_suite`` that takes its tests by tag."""
    tree = ast.parse(BUILD.read_text(encoding="utf-8"))
    found: dict[str, tuple[str, ...]] = {}
    for node in tree.body:
        call = getattr(node, "value", None)
        if not isinstance(call, ast.Call) or getattr(call.func, "id", "") != "test_suite":
            continue
        keywords = {one.arg: one.value for one in call.keywords}
        if "tags" in keywords:
            found[ast.literal_eval(keywords["name"])] = tuple(ast.literal_eval(keywords["tags"]))
    return found
