"""The tables the weekly mutation job puts into its summary."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools.ci.mutation_summary import (
    KILLED,
    Module,
    Mutant,
    main,
    modules_in,
    mutants_in,
    status_of,
    survivor_table,
    table,
)


def _meta(
    root: Path, module: str, exit_codes: dict[str, int | None], lines: dict[str, int]
) -> None:
    """Write mutmut's meta file for *module*: what the tests said of each mutant, and its line."""
    path = root / f"{module}.meta"
    path.parent.mkdir(parents=True, exist_ok=True)
    found = {
        "exit_code_by_key": exit_codes,
        "source_span_by_key": {name: [line, 0, line, 8] for name, line in lines.items()},
        "hash_by_function_name": {},
        "type_check_error_by_key": {},
        "durations_by_key": {},
        "estimated_durations_by_key": {},
        "removed_span_by_key": {},
    }
    path.write_text(json.dumps(found), encoding="utf-8")


def _cache(tmp_path: Path) -> Path:
    """Return a mutants folder holding one killed and one surviving mutant of one module."""
    root = tmp_path / "mutants"
    _meta(
        root,
        "teachers_teammate/domain/text.py",
        {
            "teachers_teammate.domain.text.x_text_of__mutmut_1": 1,
            "teachers_teammate.domain.text.x_text_of__mutmut_2": 0,
        },
        {
            "teachers_teammate.domain.text.x_text_of__mutmut_1": 70,
            "teachers_teammate.domain.text.x_text_of__mutmut_2": 85,
        },
    )
    return root


def test_the_exit_code_says_what_the_tests_did() -> None:
    """
    Given  the exit code mutmut recorded for a mutant
    When   it is read as a status
    Then   a zero exit code is a survivor, a one is a kill, none at all means not checked, and
           an unknown code is suspicious
    """
    assert status_of(0) == "survived"
    assert status_of(1) in KILLED
    assert status_of(37) in KILLED
    assert status_of(36) == "timeout"
    assert status_of(None) == "not checked"
    assert status_of(-42) == "suspicious"


def test_a_meta_file_names_its_module_the_line_and_what_the_tests_said(tmp_path: Path) -> None:
    """
    Given  the meta file of one module
    When   its mutants are read
    Then   each comes with the module, the line it changes and its status
    """
    root = _cache(tmp_path)

    found = list(mutants_in(root))

    assert [mutant.line for mutant in found] == [70, 85]
    assert {mutant.module for mutant in found} == {"teachers_teammate/domain/text.py"}
    assert [mutant.status for mutant in found] == ["killed", "survived"]


def test_a_module_counts_its_mutants_by_status(tmp_path: Path) -> None:
    """
    Given  a cache holding one module of two mutants, one of them a timeout, and another of two
    When   the modules are counted
    Then   each carries its own counts, and the module with more mutants comes first
    """
    root = _cache(tmp_path)
    _meta(
        root,
        "teachers_teammate/application/run/_batch.py",
        {
            "teachers_teammate.application.run.x_run__mutmut_1": 1,
            "teachers_teammate.application.run.x_run__mutmut_2": 36,
        },
        {
            "teachers_teammate.application.run.x_run__mutmut_1": 12,
            "teachers_teammate.application.run.x_run__mutmut_2": 20,
        },
    )

    modules = modules_in(root)

    assert [module.name for module in modules] == [
        "teachers_teammate/application/run/_batch.py",
        "teachers_teammate/domain/text.py",
    ]
    first, second = modules
    assert (first.total, first.killed, first.survived, first.other) == (2, 1, 0, 1)
    assert (second.total, second.killed, second.survived) == (2, 1, 1)
    assert second.share == 0.5


def test_the_table_names_every_module_and_the_killed_share(tmp_path: Path) -> None:
    """
    Given  two mutated modules
    When   the table is written
    Then   each has its row and the last row is the share nothing about a single module says
    """
    modules = modules_in(_cache(tmp_path))

    rendered = table(modules)

    assert "| teachers_teammate/domain/text.py | 2 | 1 | 1 | 0 | 0 | 0 |" in rendered
    assert "| **all** | 2 | 1 (50%) | 1 | 0 | 0 | 0 |" in rendered


def test_a_scope_that_did_not_run_is_counted_apart_from_the_share(tmp_path: Path) -> None:
    """
    Given  a checked module, and one whose mutants were never run, as when a clean run fails
    When   the table is written
    Then   the second counts them as not checked, and the killed share is of the checked ones
    """
    root = _cache(tmp_path)
    _meta(root, "teachers_teammate/application/run/_batch.py", {"a": None, "b": None}, {})

    rendered = table(modules_in(root))

    assert "| teachers_teammate/application/run/_batch.py | 2 | 0 | 0 | 0 | 2 | 0 |" in rendered
    assert "| **all** | 4 | 1 (50%) | 1 | 0 | 2 | 0 |" in rendered


def test_the_survivors_are_listed_by_line_and_name(tmp_path: Path) -> None:
    """
    Given  a module with a mutant no selected test noticed
    When   the survivors are written
    Then   the row names the line and the mutant, which `mutmut show` reads
    """
    modules = modules_in(_cache(tmp_path))

    rendered = survivor_table(modules)

    assert "| teachers_teammate/domain/text.py | 85 | " in rendered
    assert "`teachers_teammate.domain.text.x_text_of__mutmut_2`" in rendered
    assert "mutmut_1" not in rendered


def test_without_a_survivor_the_summary_says_so() -> None:
    """
    Given  a module none of whose mutants survived
    When   the survivors are written
    Then   the summary says so instead of an empty table
    """
    killed = Module("teachers_teammate/domain/text.py", (Mutant("m", 1, "killed", "n"),))

    assert survivor_table([killed]) == "No mutant survived."


def test_the_survivors_over_the_limit_are_counted() -> None:
    """
    Given  a module with three survivors
    When   the survivors are written with a limit of one
    Then   one is listed and the other two are counted
    """
    survivors = tuple(Mutant("m", line, "survived", f"mutant_{line}") for line in (1, 2, 3))

    rendered = survivor_table([Module("m", survivors)], limit=1)

    assert "`mutant_1`" in rendered
    assert "mutant_2" not in rendered
    assert "| m | | 2 more |" in rendered


def test_a_cache_without_a_mutant_fails_the_reporting_step(tmp_path: Path) -> None:
    """
    Given  a mutants folder that does not exist, and one that holds no meta file
    When   the summary is written
    Then   it says so and the step fails, so an empty run is not reported as a clean one
    """
    assert main([str(tmp_path / "gone")]) == 1
    (tmp_path / "empty").mkdir()
    assert main([str(tmp_path / "empty")]) == 1


@pytest.mark.parametrize(
    ("exit_codes", "reason"),
    [
        (None, "no mutants folder"),
        ({}, "holds no mutant"),
        ({"a": None, "b": None}, "no mutant was checked"),
    ],
)
def test_one_dead_scope_fails_the_step_beside_a_good_one(
    tmp_path: Path, capsys, exit_codes: dict[str, int | None] | None, reason: str
) -> None:
    """
    Given  one scope with checked mutants, and one that is missing, empty or never checked
    When   the script is called with both folders
    Then   the step fails and names the dead one, and the good one still has its tables
    """
    good = _cache(tmp_path)
    dead = tmp_path / "run"
    if exit_codes is not None:
        _meta(dead, "teachers_teammate/application/run/_batch.py", exit_codes, {})

    assert main([str(good), str(dead)]) == 1

    captured = capsys.readouterr()
    assert captured.err == f"{dead}: {reason}\n"
    assert "x_text_of__mutmut_2" in captured.out


def test_the_summary_holds_both_tables(tmp_path: Path, capsys) -> None:
    """
    Given  a cache with one surviving mutant
    When   the script is called with its folder
    Then   the summary holds the per-module table and the survivors, and the step passes
    """
    root = _cache(tmp_path)

    assert main([str(root)]) == 0

    printed = capsys.readouterr().out
    assert "### Mutation testing per module" in printed
    assert "### The mutants no selected test noticed" in printed
    assert "x_text_of__mutmut_2" in printed
