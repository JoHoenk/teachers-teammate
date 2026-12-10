#!/usr/bin/env python3
"""Start the frozen app the way a teacher does, and check it comes up and stays up.

Every other check of a bundle starts it with a hidden mode (``--_smoke_test``, ``--_run_script``),
which skips the start a teacher gets: the splash, the logging, the error net, the window and the
Setup Assistant a first start opens.  This starts the bundle with no argument on a folder of its
own and the start-up diagnostics on (``TEACHERS_TEAMMATE_DIAGNOSE``, a switch a teacher has too),
waits for the diagnostics to report the first turn of the window's event loop, lets the app run
for a while, and ends it.

It fails when the app ends on its own, when the window never comes up, when a native crash left
its stack, or when the log holds an error or a traceback.  The result is one JSON file.

Usage (from the repository root, after ``tools/build/build_standalone.py``):

    python tools/build/check_plain_start.py plain-start.json --display xvfb
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from typing import TypedDict

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.build import run_bundle  # noqa: E402

#: The files of the app's log folder this reads (``infrastructure/logging_setup.py``,
#: ``infrastructure/diagnostics.py``); ``tests/release/test_check_plain_start.py`` holds them to it.
DIAGNOSTICS_NAME = "diagnostics.log"
LOG_NAME = "teachers-teammate.log"
CRASH_NAME = "crash.log"
#: The diagnostics' line for the window's first turn of its event loop (``gui/_app_bootstrap.py``).
WINDOW_UP = "phase: first turn of the event loop"
#: What makes a line of the log a failure: its level, or a traceback.
FAILING = (" ERROR ", " CRITICAL ", "Traceback (most recent call last)")
#: How every start's header line in the crash log begins; any other line is a crash's stack.
CRASH_HEADER = "--- "

#: How long the window may take to come up, and how long it then has to stay up (seconds).
START_S = 120.0
STAY_S = 10.0
#: How long the app gets to end after it was asked to.
END_S = 15.0
POLL_S = 0.25


class StartResult(TypedDict):
    """What a start left: whether it passed, why not, and what the app wrote about it."""

    ok: bool
    failed: list[str]
    window_up_s: float | None
    phases: list[str]
    errors: list[str]
    crash: list[str]


def _found(folder: Path, name: str) -> Path | None:
    """Return the file *name* somewhere below *folder*, or ``None``."""
    return next(iter(sorted(folder.rglob(name))), None)


def _text(path: Path | None) -> str:
    """Return the text of *path*, or ``""`` when there is none yet."""
    if path is None:
        return ""
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _end(process: subprocess.Popen[bytes]) -> None:
    """End *process* and everything it started (``xvfb-run`` starts the app as its child)."""
    if process.poll() is not None:
        return
    if os.name == "posix":
        os.killpg(process.pid, signal.SIGTERM)
    else:
        process.terminate()
    try:
        process.wait(END_S)
    except subprocess.TimeoutExpired:
        if os.name == "posix":
            os.killpg(process.pid, signal.SIGKILL)
        else:
            process.kill()
        process.wait(END_S)


def check_start(
    argv: Sequence[str],
    folder: Path,
    *,
    environ: Mapping[str, str] | None = None,
    start_s: float = START_S,
    stay_s: float = STAY_S,
) -> StartResult:
    """Start *argv* with *folder* as the app's only folder, and return what was found."""
    env = {
        **(os.environ if environ is None else environ),
        "TEACHERS_TEAMMATE_TMPDIR": str(folder),
        "TEACHERS_TEAMMATE_DIAGNOSE": "1",
    }
    failed: list[str] = []
    started = time.monotonic()
    up_after: float | None = None
    process = subprocess.Popen(list(argv), env=env, start_new_session=os.name == "posix")
    try:
        while up_after is None and process.poll() is None:
            if WINDOW_UP in _text(_found(folder, DIAGNOSTICS_NAME)):
                up_after = time.monotonic() - started
            elif time.monotonic() - started > start_s:
                failed.append(f"the window was not up after {start_s:g} s")
                break
            else:
                time.sleep(POLL_S)
        if up_after is not None:
            deadline = time.monotonic() + stay_s
            while process.poll() is None and time.monotonic() < deadline:
                time.sleep(POLL_S)
        code = process.poll()
        if code is not None:
            failed.append(f"the app ended on its own with {code}")
        # Read before the end: what ending the app makes it write is not the app's doing.
        phases = [
            line
            for line in _text(_found(folder, DIAGNOSTICS_NAME)).splitlines()
            if "phase:" in line
        ]
        errors = [
            line
            for line in _text(_found(folder, LOG_NAME)).splitlines()
            if any(mark in line for mark in FAILING)
        ]
        crash = [
            line
            for line in _text(_found(folder, CRASH_NAME)).splitlines()
            if line.strip() and not line.startswith(CRASH_HEADER)
        ]
    finally:
        _end(process)
    if errors:
        failed.append(f"the log holds {len(errors)} failing lines")
    if crash:
        failed.append("a native crash left its stack")
    return StartResult(
        ok=not failed,
        failed=failed,
        window_up_s=None if up_after is None else round(up_after, 1),
        phases=phases,
        errors=errors,
        crash=crash,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Start the bundle, write the result, and return 0 when it came up and stayed up."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("result", type=Path, help="the JSON file the result goes to")
    parser.add_argument("--display", choices=run_bundle.DISPLAYS, default="xvfb")
    options = parser.parse_args(argv)
    app = run_bundle.executable(sys.platform, Path())
    command, extra = run_bundle.command(sys.platform, app, [], options.display)
    folder = Path(tempfile.mkdtemp(prefix="teachers-teammate-start-")).resolve()
    try:
        result = check_start(command, folder, environ={**os.environ, **extra})
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    options.result.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
