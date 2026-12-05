"""Only one class in the GUI subclasses ``QThread``; everything else uses a long job.

A query runs on the shared pool (``gui/_background.py``), a long job through
``gui/_long_job.py``.  Each kind keeps the rule for its lifetime in one place, and a new
``QThread`` subclass of its own would be a second copy of that rule.
"""

from __future__ import annotations

import ast
from pathlib import Path

from tests._repo import package_root

_PACKAGE = "teachers_teammate"

#: ``(module below the package, class)`` that may name ``QThread`` as a base: the one base of
#: every long job, the run's included.
ALLOWED: frozenset[tuple[str, str]] = frozenset({("gui/_long_job.py", "LongJobThread")})


def _base_name(base: ast.expr) -> str:
    """Return the name a base class is written with (``QThread``, ``x.QThread``)."""
    if isinstance(base, ast.Name):
        return base.id
    if isinstance(base, ast.Attribute):
        return base.attr
    return ""


def _qthread_subclasses() -> set[tuple[str, str]]:
    """Return ``(module, class)`` for every class that subclasses ``QThread`` itself."""
    package = package_root()
    found: set[tuple[str, str]] = set()
    for path in sorted(package.rglob("*.py")):
        module = path.relative_to(package).as_posix()
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ClassDef) and "QThread" in {
                _base_name(base) for base in node.bases
            }:
                found.add((module, node.name))
    return found


def test_only_the_known_class_subclasses_qthread() -> None:
    """
    Given  the whole package
    When   every class that names ``QThread`` as a base class is looked up
    Then   it is the one base of the long jobs, the run's worker included — so a new piece of
           background work is a pool task or a ``LongJobThread``, and the lifetime rules stay
           in the modules that already state them
    """
    assert _qthread_subclasses() == set(ALLOWED)
