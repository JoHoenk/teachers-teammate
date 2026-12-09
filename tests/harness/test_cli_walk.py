"""The command-line walk of the installed wheel, run against the command line of this checkout.

``tests/e2e/cli_walk.py`` is what ``build_wheel.yml`` runs on the installed program.  Here the
program is this checkout started as a module, so the walk's three runs, its stand-in and its
checks are held to what the command line does, and a walk that passes on anything is caught.
"""

from __future__ import annotations

import os
from pathlib import Path
import stat
import sys

import pytest

from tests.e2e import cli_walk


def _program(folder: Path, body: str) -> Path:
    """Write an executable that stands for the installed ``teachers-teammate`` and return it."""
    program = folder / "teachers-teammate"
    program.write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
    program.chmod(program.stat().st_mode | stat.S_IXUSR)
    return program


@pytest.fixture
def checkout_on_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let a child process import what this test imports: the app, the fakes and the walk."""
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(entry for entry in sys.path if entry))


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in program is a shell script")
def test_the_walk_passes_on_this_checkouts_command_line(
    tmp_path: Path, checkout_on_path: None, capsys: pytest.CaptureFixture[str]
) -> None:
    """
    Given  this checkout's command line, started as the installed program is
    When   the walk runs it on two texts: into Word files, with an option against the settings
           file, and against an address nobody answers
    Then   the walk passes, and each of the three runs is reported
    """
    entry = "from teachers_teammate.cli_composition import main; raise SystemExit(main())"
    program = _program(tmp_path, f'exec "{sys.executable}" -c "{entry}" "$@"')

    code = cli_walk.main(["--exe", str(program), "--work", str(tmp_path / "work")])

    printed = capsys.readouterr()
    assert code == 0, printed.err
    assert [line for line in printed.out.splitlines() if line.startswith("ok  ")] == [
        "ok  the_word_files_are_written",
        "ok  the_option_wins_over_the_file",
        "ok  the_unanswered_server_is_named",
    ]


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in program is a shell script")
def test_the_walk_fails_on_a_command_line_that_does_nothing(
    tmp_path: Path, checkout_on_path: None, capsys: pytest.CaptureFixture[str]
) -> None:
    """
    Given  a program that exits 0 and writes nothing
    When   the walk runs it
    Then   the first run is the one that differs, and the walk says so and returns 1
    """
    program = _program(tmp_path, "exit 0")

    code = cli_walk.main(["--exe", str(program), "--work", str(tmp_path / "work")])

    assert code == 1
    assert "the first run wrote []" in capsys.readouterr().err


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in program is a shell script")
def test_the_walk_names_a_stand_in_that_cannot_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Given  a python that cannot import the stand-in's modules
    When   the walk starts the stand-in
    Then   the walk fails with what the stand-in printed, not with a bare exit code
    """
    broken = tmp_path / "python"
    broken.write_text("#!/bin/sh\necho 'No module named tests' >&2\nexit 3\n", encoding="utf-8")
    broken.chmod(broken.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setattr(sys, "executable", str(broken))

    with pytest.raises(cli_walk.Wrong) as raised, cli_walk.StandIn(tmp_path):
        pass

    assert "stopped at once (exit 3)" in str(raised.value)
    assert "No module named tests" in str(raised.value)
