"""The per-layer table the weekly coverage job puts into its summary."""

from __future__ import annotations

from tools.ci import coverage_summary
from tools.ci.coverage_summary import Layer, layer_of, records, summarize, table

REPORT = """\
SF:/w/teachers_teammate/domain/text.py
LF:10
LH:9
end_of_record
SF:/w/teachers_teammate/domain/word_diff.py
LF:10
LH:5
end_of_record
SF:/w/teachers_teammate/gui/_main_window.py
LF:20
LH:2
end_of_record
SF:/w/teachers_teammate/config.py
LF:4
LH:4
end_of_record
"""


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
    Then   each file comes with the lines it holds and the lines a test reached
    """
    assert list(records(REPORT)) == [
        ("/w/teachers_teammate/domain/text.py", 10, 9),
        ("/w/teachers_teammate/domain/word_diff.py", 10, 5),
        ("/w/teachers_teammate/gui/_main_window.py", 20, 2),
        ("/w/teachers_teammate/config.py", 4, 4),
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


def test_a_report_that_is_not_there_says_so(tmp_path) -> None:
    """
    Given  a path no coverage report is at
    When   the script runs on it
    Then   it exits 1 and names the file, so the job's step shows why the table is missing
    """
    assert coverage_summary.main([str(tmp_path / "missing.dat")]) == 1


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
