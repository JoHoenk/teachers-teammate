"""Bazel test entry point: runs pytest on a single test file.

Usage (set for every target by ``app_test()`` in ``defs.bzl``):

    python run_test.py domain/test_foo.py [extra pytest args …]

The path is interpreted relative to the directory that contains this script
(i.e. the ``tests/`` package root), so conftest.py is always discoverable via
pytest's package-based collection.

Bazel's ``TEST_TIMEOUT`` ends a run that hangs, and it kills the process without a word.
So a run that is still going shortly before that prints every thread's stack first.
"""

from __future__ import annotations

import ctypes
import faulthandler
import os
from pathlib import Path
import sys

import pytest


def _prepare_qt_runtime() -> None:
    """Best-effort setup so PySide6 can locate libQt6*.so in Bazel runfiles."""
    qt_lib_dirs: list[Path] = []
    for entry in map(Path, sys.path):
        candidate = entry / "PySide6" / "Qt" / "lib"
        if candidate.is_dir() and candidate not in qt_lib_dirs:
            qt_lib_dirs.append(candidate)

    if not qt_lib_dirs:
        return

    ld_paths = [str(p) for p in qt_lib_dirs]
    if os.environ.get("LD_LIBRARY_PATH"):
        ld_paths.append(os.environ["LD_LIBRARY_PATH"])
    os.environ["LD_LIBRARY_PATH"] = ":".join(ld_paths)

    # Preload Qt libs to satisfy extension-module dependencies in strict sandboxes.
    for lib_dir in qt_lib_dirs:
        libs = sorted(lib_dir.glob("libQt6*.so.6"))
        for lib in libs:
            try:
                ctypes.CDLL(str(lib), mode=ctypes.RTLD_GLOBAL)
            except OSError:
                pass


def _prepare_tmp_runtime() -> None:
    """Route app temp/cache writes into Bazel sandbox temp root when available."""
    if os.environ.get("TEACHERS_TEAMMATE_TMPDIR", "").strip():
        return
    test_tmp = os.environ.get("TEST_TMPDIR", "").strip()
    if not test_tmp:
        return
    root = Path(test_tmp) / "teachers_teammate_cache"
    root.mkdir(parents=True, exist_ok=True)
    os.environ["TEACHERS_TEAMMATE_TMPDIR"] = str(root)


#: The seconds Bazel's timeout may keep for itself after the stacks have been printed.
_TIMEOUT_MARGIN_S = 15


def _arm_hang_report() -> None:
    """Print every thread's stack shortly before Bazel's timeout ends the whole run.

    The stacks go to a copy of stderr: pytest's capture redirects stderr itself while a
    test runs, and a killed run never shows what it captured.
    """
    raw = os.environ.get("TEST_TIMEOUT", "").strip()
    if not raw.isdigit():
        return
    seconds = int(raw) - _TIMEOUT_MARGIN_S
    if seconds <= 0:
        return
    faulthandler.dump_traceback_later(seconds, file=os.fdopen(os.dup(2), "w"))


def main() -> None:
    _prepare_qt_runtime()
    _prepare_tmp_runtime()
    _arm_hang_report()
    this_dir = os.path.dirname(os.path.abspath(__file__))
    test_path = os.path.join(this_dir, sys.argv[1])
    args = [
        test_path,
        "--tb=short",
        "-p",
        "no:cacheprovider",
        *sys.argv[2:],
    ]
    sys.exit(pytest.main(args))


if __name__ == "__main__":
    main()
