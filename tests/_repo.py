"""Where the repository is, for the tests that read its files: from the runfiles or the checkout."""

from __future__ import annotations

import os
from pathlib import Path


def repo_root() -> Path:
    """Return the repository root, from the Bazel runfiles or from the source checkout."""
    runfiles = os.environ.get("TEST_SRCDIR", "")
    workspace = os.environ.get("TEST_WORKSPACE", "")
    if runfiles and workspace:
        return Path(runfiles) / workspace
    return Path(__file__).resolve().parents[1]


def suite_test_files() -> list[Path]:
    """Return every test file of the suite."""
    return sorted((repo_root() / "tests").rglob("test_*.py"))
