"""The per-layer tables the weekly coverage job puts into its summary."""

from __future__ import annotations

import pytest

from tools.ci import coverage_summary
from tools.ci.coverage_summary import (
    Layer,
    Module,
    compared,
    layer_of,
    module_table,
    records,
    summarize,
    table,
    unit_only_modules,
)


def _record(source: str, found: int, *hit: int) -> str:
    """Return the lcov record of *source*: *found* lines, of which those numbered *hit* ran."""
    lines = "".join(f"DA:{line},{int(line in hit)}\n" for line in range(1, found + 1))
    return f"SF:/w/teachers_teammate/{source}\n{lines}end_of_record\n"


REPORT = (
    _record("domain/text.py", 10, *range(1, 10))
    + _record("domain/word_diff.py", 10, *range(1, 6))
    + _record("gui/_main_window.py", 20, 1, 2)
    + _record("config.py", 4, *range(1, 5))
)

#: What the end-to-end set reaches: a walk enters ``text.py`` and the config, no window.  Line 10
#: of ``text.py`` ran in this set only.
WALKED = _record("domain/text.py", 10, *range(1, 7), 10) + _record("config.py", 4, *range(1, 5))

#: What Bazel writes when it measured nothing: a record per file, no line in any of them.
EMPTY = _record("domain/text.py", 0) + _record("config.py", 0)

#: What a run writes that imported nothing: every line, none reached.
UNREACHED = _record("domain/text.py", 10) + _record("config.py", 4)


def test_a_source_belongs_to_the_folder_under_the_package() -> None:
    """
    Given  the paths a coverage report names
    When   each is put into its layer
    Then   a folder under the package names the layer and a module of the package is core
    """
    assert layer_of("/w/teachers_teammate/domain/text.py") == "domain"
    assert layer_of("/w/teachers_teammate/gui/settings/window.py") == "gui"
    assert layer_of("/w/teachers_teammate/config.py") == "core"
    assert layer_of("/w/tools/ci/target_groups.py") == ""


def test_the_records_are_read_as_found_and_hit_lines() -> None:
    """
    Given  an lcov report
    When   its records are read
    Then   each file comes with the numbers of the lines it holds and of those a test reached
    """
    assert list(records(_record("config.py", 3, 2))) == [
        ("/w/teachers_teammate/config.py", {1, 2, 3}, {2})
    ]


def test_a_layer_sums_its_files_and_the_others_stay_empty() -> None:
    """
    Given  a report holding two domain files, one GUI file and one core file
    When   it is summarised
    Then   a layer adds up its files, a layer with no file counts nothing and no share is a zero
    division
    """
    layers = {layer.name: layer for layer in summarize(REPORT)}

    assert layers["domain"] == Layer("domain", 20, 14)
    assert layers["gui"] == Layer("gui", 20, 2)
    assert layers["core"] == Layer("core", 4, 4)
    assert layers["application"].found == 0
    assert layers["application"].share == 0.0


def test_the_table_names_every_layer_and_all_of_them() -> None:
    """
    Given  a report
    When   it is written as a markdown table
    Then   every layer has a row, the last row adds them up, and a share is a percentage
    """
    rows = table(summarize(REPORT)).splitlines()

    assert rows[:2] == ["| Layer | Lines | Covered | Share |", "| --- | --- | --- | --- |"]
    assert "| domain | 20 | 14 | 70% |" in rows
    assert "| **all** | 44 | 20 | 45% |" in rows
    assert len(rows) == 2 + len(coverage_summary.LAYERS) + 1


def test_a_layer_names_what_all_tests_and_what_a_walk_reach() -> None:
    """
    Given  the report of the whole suite and the report of the end-to-end set
    When   the two are summarised together
    Then   each layer carries the lines it holds, those any test reached and those a walk reached
           — and a file the second report leaves out was reached by no walk
    """
    layers = {layer.name: layer for layer in summarize(REPORT, WALKED)}

    assert layers["domain"] == Layer("domain", 20, 14, 7)
    assert layers["gui"] == Layer("gui", 20, 2, 0)
    assert layers["core"] == Layer("core", 4, 4, 4)

    rows = compared(summarize(REPORT, WALKED)).splitlines()

    assert rows[:2] == ["| Layer | Lines | All tests | End to end |", "| --- | --- | --- | --- |"]
    assert "| domain | 20 | 14 (70%) | 7 (35%) |" in rows
    assert "| **all** | 44 | 20 (45%) | 11 (25%) |" in rows


def test_the_modules_only_the_unit_tests_reach_come_first() -> None:
    """
    Given  the report of the whole suite and the report of the end-to-end set
    When   the modules with lines only the unit tests reach are listed
    Then   each counts the lines no walk ran, line by line, the most such lines come first, a
           module a walk reaches entirely is left out, and only *limit* are named
    """
    assert unit_only_modules(REPORT, WALKED, layers=("domain", "gui")) == [
        Module("domain/word_diff.py", 10, 5, 5),
        Module("domain/text.py", 10, 9, 3),
        Module("gui/_main_window.py", 20, 2, 2),
    ]
    assert unit_only_modules(REPORT, WALKED, layers=("domain", "gui"), limit=1) == [
        Module("domain/word_diff.py", 10, 5, 5)
    ]
    assert unit_only_modules(REPORT, WALKED, layers=("core",)) == []

    rows = module_table([Module("gui/_main_window.py", 20, 2, 2)]).splitlines()

    assert rows == [
        "| Module | Lines | Reached by all | Only unit tests |",
        "| --- | --- | --- | --- |",
        "| gui/_main_window.py | 20 | 2 | 2 |",
    ]


def test_a_report_that_is_not_there_says_so(tmp_path) -> None:
    """
    Given  a path no coverage report is at
    When   the script runs on it
    Then   it exits 1 and names the file, so the job's step shows why the table is missing
    """
    assert coverage_summary.main([str(tmp_path / "missing.dat")]) == 1


@pytest.mark.parametrize("lcov", [EMPTY, UNREACHED], ids=["no_line", "none_reached"])
def test_a_report_with_no_line_reached_fails(tmp_path, capsys, lcov: str) -> None:
    """
    Given  a report that names every file and reaches no line in any of them
    When   the script runs on it
    Then   it exits 1 and says so, so the job fails instead of reporting zero
    """
    report = tmp_path / "report.dat"
    report.write_text(lcov, encoding="utf-8")

    assert coverage_summary.main([str(report)]) == 1
    assert "reached no line of teachers_teammate" in capsys.readouterr().err


def test_the_script_prints_the_table_of_the_report_it_is_given(tmp_path, capsys) -> None:
    """
    Given  an lcov report on disk
    When   the script runs on it
    Then   its output is the summary's table under a heading, and it exits 0
    """
    report = tmp_path / "report.dat"
    report.write_text(REPORT, encoding="utf-8")

    assert coverage_summary.main([str(report)]) == 0
    printed = capsys.readouterr().out
    assert printed.startswith("### Line coverage per layer")
    assert "| domain | 20 | 14 | 70% |" in printed


def test_two_reports_give_both_tables(tmp_path, capsys) -> None:
    """
    Given  the report of the whole suite and the report of the end-to-end set on disk
    When   the script runs with ``--e2e`` on both
    Then   it prints the layers against the walks and the modules with the most lines only the
           unit tests reach, and it exits 0
    """
    all_tests = tmp_path / "all.dat"
    all_tests.write_text(REPORT, encoding="utf-8")
    walked = tmp_path / "e2e.dat"
    walked.write_text(WALKED, encoding="utf-8")

    assert coverage_summary.main(["--e2e", str(walked), str(all_tests)]) == 0
    printed = capsys.readouterr().out

    assert printed.startswith("### Line coverage per layer")
    assert "| domain | 20 | 14 (70%) | 7 (35%) |" in printed
    assert "### The modules with the most lines only the unit tests reach" in printed
    assert "| gui/_main_window.py | 20 | 2 | 2 |" in printed


def test_anything_but_the_usage_names_it() -> None:
    """
    Given  arguments the script does not know
    When   it runs
    Then   it exits 2 and prints how it is called
    """
    assert coverage_summary.main([]) == 2
    assert coverage_summary.main(["--e2e", "one.dat"]) == 2
