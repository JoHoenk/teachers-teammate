"""One job, one builder: a run, a comparison and the speed test ask the same one.

An :class:`~teachers_teammate.application.run.EngineJob` says what one job is — where it sends, the
privacy rule of reading a page, its windows, its timeout and what it carries — and
:class:`~teachers_teammate.application.run.JobBuilder` is the one place one is put together.  The
composition root keeps the assembly of the engines themselves, not the decisions of a job, so it
builds neither a job nor the events of a run.  This test reads the sources and fails on a second
builder: a call of ``EngineJob`` however it is spelled, and a copy of a job made with ``replace``.
"""

from __future__ import annotations

import ast
from pathlib import Path

from tests._repo import PACKAGE, package_root, repo_root, tools_root

#: The one module that puts a job together.
JOBS = f"{PACKAGE}/application/run/_jobs.py"

#: The composition root, which assembles the parts of a job and decides none of them.
COMPOSITION = f"{PACKAGE}/composition.py"

#: The module whose classes are a run's narrative.
EVENTS = f"{PACKAGE}/domain/run_events.py"


def _calls_of(tree: ast.AST) -> list[tuple[str, int]]:
    """Return every call of a bare name in *tree*, with the line it is on."""
    calls: list[tuple[str, int]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            calls.append((node.func.id, node.lineno))
    return calls


def _job_makers_of(tree: ast.AST) -> list[int]:
    """Return the line of every call that makes a job.

    That is ``EngineJob(...)``, spelled with or without its module, and ``replace(job, ...)``, a
    copy of a job with a part changed.
    """
    lines: list[int] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        called = node.func.id if isinstance(node.func, ast.Name) else None
        if isinstance(node.func, ast.Attribute):
            called = node.func.attr
        first = node.args[0] if node.args else None
        copies_a_job = (
            called == "replace"
            and isinstance(first, ast.Name)
            and (first.id == "job" or first.id.endswith("_job"))
        )
        if called == "EngineJob" or copies_a_job:
            lines.append(node.lineno)
    return lines


def _event_names() -> set[str]:
    """Return the names of the classes a run's narrative is made of."""
    tree = ast.parse((repo_root() / EVENTS).read_text(encoding="utf-8"))
    return {
        node.name
        for node in tree.body
        if isinstance(node, ast.ClassDef) and not node.name.startswith("_")
    }


def _python_files(root: Path) -> list[Path]:
    """Return every Python file under *root*."""
    return sorted(root.rglob("*.py"))


def test_one_engine_job_is_put_together_in_one_module() -> None:
    """
    Given  the sources of the app and of the tools
    When   every construction of an ``EngineJob`` in them is looked for
    Then   the one builder of a job is the only site, so a run, a comparison and the speed test
           cannot drift apart in what they ask their engines for
    """
    found: list[tuple[str, int]] = []
    for top in (package_root(), tools_root()):
        for path in _python_files(top):
            where = str(path.relative_to(repo_root()))
            found += [
                (where, line)
                for line in _job_makers_of(ast.parse(path.read_text(encoding="utf-8")))
            ]

    assert [where for where, _line in found] == [JOBS], (
        f"One job is put together in one place, {JOBS}, so nothing else builds one:\n"
        + "\n".join(f"{where}:{line}" for where, line in found)
    )


def test_the_composition_root_builds_no_run_event() -> None:
    """
    Given  the composition root
    When   every construction in it is looked for
    Then   no event of a run's narrative is built there: what a run says is the run's, and the
           root only hands the sink over
    """
    tree = ast.parse((repo_root() / COMPOSITION).read_text(encoding="utf-8"))
    events = _event_names()
    built = [f"{COMPOSITION}:{line} {name}" for name, line in _calls_of(tree) if name in events]

    assert not built, "A run's events are the run's to say:\n" + "\n".join(built)


def test_a_job_is_recognised_however_it_is_made() -> None:
    """
    Given  a source that builds a job bare, through its module, and by copying one with ``replace``
           from the standard library or through ``dataclasses``, beside a copy of the job's
           additions and a call of something else
    When   the calls that make a job are looked for
    Then   the four makers are found and the others are not, so a second builder cannot hide
           behind an import style
    """
    source = (
        "def f(job, run, dataclasses, replace):\n"
        "    EngineJob(a=1)\n"
        "    run.EngineJob(a=1)\n"
        "    replace(job, windows=w)\n"
        "    dataclasses.replace(run_job, tmp_dir=None)\n"
        "    replace(job.added, corrector=c)\n"
        "    other(job)\n"
    )

    assert _job_makers_of(ast.parse(source)) == [2, 3, 4, 5]
