"""Run one journey of the walk in a process of its own, and hold its result to what a pass is.

Every walk is a process of its own (``tests/e2e/walk_checked.py``): it leaves windows and threads
behind, and a walk that hangs ends only its own process.  The journeys that proofread against the
stand-in (``tests/gui/test_gui_walk_<journey>.py``) share this.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest

from teachers_teammate.infrastructure.model_files import MODELS_DIR_ENV
from tests.conftest import models_store
from tests.e2e._walk import WALK_S

#: Longer than the child's own watchdog, so the child writes its result before this gives up.
CHILD_S = WALK_S + 120.0


def walk_journey(
    tmp_path: Path, journey: str, *, env: Mapping[str, str] | None = None
) -> tuple[int, dict[str, Any], str]:
    """Walk *journey* against the stand-in; return its exit code, its result and its output.

    *env* is added to what the child runs with, for a journey that must not reach the machine's
    own folders.
    """
    out = tmp_path / f"{journey}.json"
    env = {**os.environ, **(env or {})}
    env[MODELS_DIR_ENV] = str(models_store(tmp_path).root())
    # What Bazel puts on this process's path is what the child imports the app and the tests from.
    env["PYTHONPATH"] = os.pathsep.join(entry for entry in sys.path if entry)
    try:
        done = subprocess.run(
            [
                sys.executable,
                "-m",
                "tests.e2e.walk_checked",
                "proofreading",
                str(out),
                "--journey",
                journey,
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=CHILD_S,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        pytest.fail(f"the {journey} walk ran past {CHILD_S:g} s: {exc.stdout!r} {exc.stderr!r}")
    printed = f"{done.stdout}\n{done.stderr}"
    assert out.is_file(), f"the walk wrote no result (exit {done.returncode}): {printed}"
    return done.returncode, json.loads(out.read_text(encoding="utf-8")), printed


def assert_journey_passes(
    tmp_path: Path,
    journey: str,
    steps: Sequence[tuple[str, str]],
    *,
    env: Mapping[str, str] | None = None,
) -> None:
    """Walk *journey* and fail unless every step of *steps* passed with nothing unexpected."""
    code, result, printed = walk_journey(tmp_path, journey, env=env)

    assert result["failed"] == [], [result["failed"], printed]
    assert [step["name"] for step in result["steps"]] == [name for name, _method in steps]
    assert all(step["ok"] for step in result["steps"]), [
        step for step in result["steps"] if not step["ok"]
    ]
    assert result["journey"] == journey
    assert result["ok"] is True
    assert code == 0, printed
    assert result["modals"] == []
    assert result["exceptions"] == []
    assert all(entry["expected"] for entry in result["dialogs"]), [
        entry for entry in result["dialogs"] if not entry["expected"]
    ]
    assert result["platform"]
