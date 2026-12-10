"""The start a teacher gets, checked from outside: the window comes up, stays up, and logs no error.

The app is a small program of the test's own that writes what the app writes into the folder it
is given, so the process handling is the real one and no window is needed.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import textwrap

from teachers_teammate.infrastructure import diagnostics, logging_setup
from tests._repo import package_root
from tools.build import check_plain_start
from tools.build.check_plain_start import StartResult, check_start

#: The start of the stand-in app: where the app's logs go, under the folder it is given.
_PRELUDE = """
import os, pathlib, sys, time
logs = pathlib.Path(os.environ["TEACHERS_TEAMMATE_TMPDIR"]) / "data" / "logs"
logs.mkdir(parents=True)
(logs / "crash.log").write_text("--- 2026-12-10T10:00:00+01:00 version 1 pid 1\\n")
def up():
    (logs / "diagnostics.log").write_text(
        "[+  0.1 s] phase: main window shown\\n[+  0.2 s] phase: first turn of the event loop\\n"
    )
"""


def _app(tmp_path: Path, body: str) -> list[str]:
    """Return the command line of a stand-in app that runs *body* after the prelude."""
    script = tmp_path / "app.py"
    script.write_text(_PRELUDE + textwrap.dedent(body), encoding="utf-8")
    return [sys.executable, str(script)]


def _check(tmp_path: Path, body: str, **limits: float) -> StartResult:
    """Check the start of the stand-in app running *body*, with short limits."""
    folder = tmp_path / "root"
    folder.mkdir()
    return check_start(
        _app(tmp_path, body), folder, start_s=limits.get("start_s", 20.0), stay_s=1.0
    )


def test_an_app_whose_window_comes_up_and_stays_passes(tmp_path: Path) -> None:
    """
    Given  an app that reports its window up, keeps running and has only the start's crash header
    When   its start is checked
    Then   it passes with the phases it reported, and it is ended afterwards
    """
    pid_file = tmp_path / "pid"
    result = _check(
        tmp_path,
        f"""
        pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid()))
        up()
        time.sleep(600)
        """,
    )

    assert result["ok"] is True, result
    assert result["failed"] == []
    assert result["window_up_s"] is not None
    assert result["phases"][-1].endswith(check_plain_start.WINDOW_UP)
    pid = int(pid_file.read_text())
    try:
        os.kill(pid, 0)
    except OSError:
        pass
    else:
        raise AssertionError(f"the app {pid} still runs after the check")


def test_an_app_that_ends_before_its_window_fails(tmp_path: Path) -> None:
    """
    Given  an app that ends with 3 before its window is up
    When   its start is checked
    Then   it fails, naming the exit code
    """
    result = _check(tmp_path, "sys.exit(3)\n")

    assert result["ok"] is False
    assert result["failed"] == ["the app ended on its own with 3"]
    assert result["window_up_s"] is None


def test_an_app_that_ends_after_its_window_fails(tmp_path: Path) -> None:
    """
    Given  an app that reports its window up and then ends on its own
    When   its start is checked
    Then   it fails: a window that closes by itself is a start that failed
    """
    result = _check(tmp_path, "up()\ntime.sleep(0.3)\nsys.exit(0)\n")

    assert result["failed"] == ["the app ended on its own with 0"]


def test_a_window_that_never_comes_up_fails(tmp_path: Path) -> None:
    """
    Given  an app that runs but never reports its window
    When   its start is checked with a short limit
    Then   it fails, saying the window was not up in time
    """
    result = _check(tmp_path, "time.sleep(600)\n", start_s=1.0)

    assert result["failed"] == ["the window was not up after 1 s"]


def test_an_error_in_the_log_fails(tmp_path: Path) -> None:
    """
    Given  an app whose window comes up and whose log holds an ERROR line and a warning
    When   its start is checked
    Then   it fails on the error alone, and the result quotes it
    """
    result = _check(
        tmp_path,
        """
        (logs / "teachers-teammate.log").write_text(
            "2026-12-10 10:00:00 WARNING teachers_teammate.x: slow\\n"
            "2026-12-10 10:00:01 ERROR teachers_teammate.y: broken\\n"
        )
        up()
        time.sleep(600)
        """,
    )

    assert result["failed"] == ["the log holds 1 failing lines"]
    assert result["errors"] == ["2026-12-10 10:00:01 ERROR teachers_teammate.y: broken"]


def test_a_native_crash_fails(tmp_path: Path) -> None:
    """
    Given  an app whose crash log holds a stack below the start's header
    When   its start is checked
    Then   it fails, and the result quotes the stack but not the header
    """
    result = _check(
        tmp_path,
        """
        with open(logs / "crash.log", "a") as crash:
            crash.write("Fatal Python error: Segmentation fault\\n")
        up()
        time.sleep(600)
        """,
    )

    assert result["failed"] == ["a native crash left its stack"]
    assert result["crash"] == ["Fatal Python error: Segmentation fault"]


def test_the_files_and_the_phase_are_the_apps_own() -> None:
    """
    Given  the log files and the phase line the check reads
    When   they are held to the app's logging, its diagnostics and its start
    Then   they are the same, so a rename in the app fails here instead of in a bundle build
    """
    bootstrap = (package_root() / "gui" / "_app_bootstrap.py").read_text(encoding="utf-8")

    assert check_plain_start.LOG_NAME == logging_setup.LOG_NAME
    assert check_plain_start.CRASH_NAME == logging_setup.CRASH_NAME
    assert check_plain_start.DIAGNOSTICS_NAME == diagnostics.LOG_NAME
    phase = check_plain_start.WINDOW_UP.removeprefix("phase: ")
    assert f'start.phase("{phase}")' in bootstrap
