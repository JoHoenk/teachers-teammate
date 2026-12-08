"""Where the repository is, for the tests that read its files: from the runfiles or the checkout."""

from __future__ import annotations

import os
from pathlib import Path

#: The app's package, whose folder the scanning tests read.
PACKAGE = "teachers_teammate"


def repo_root() -> Path:
    """Return the repository root, from the Bazel runfiles or from the source checkout."""
    runfiles = os.environ.get("TEST_SRCDIR", "")
    workspace = os.environ.get("TEST_WORKSPACE", "")
    if runfiles and workspace:
        return Path(runfiles) / workspace
    return Path(__file__).resolve().parents[1]


def package_root() -> Path:
    """Return the app's package folder, from the Bazel runfiles or from the source checkout."""
    return repo_root() / PACKAGE


def tools_root() -> Path:
    """Return the developer tools' folder, from the Bazel runfiles or from the source checkout.

    A scan of it declares ``//tools:all_sources`` as data.
    """
    return repo_root() / "tools"


def requirements_files(pattern: str = "*.trlc") -> list[Path]:
    """Return the files of ``docs/requirements`` that match *pattern*.

    A test of them declares ``//docs/requirements:trlc_files`` as data.
    """
    return sorted((repo_root() / "docs" / "requirements").glob(pattern))


def layer_dir(layer: str) -> Path:
    """Return the folder of one layer of the app package."""
    return package_root() / layer


def windows_nsi() -> str:
    """Return the Windows installer script, from the Bazel runfiles or from the source checkout."""
    runfiles = os.environ.get("TEST_SRCDIR", "")
    relative = os.environ.get("WINDOWS_NSI", "")
    if runfiles and relative:
        return (Path(runfiles) / relative).read_text(encoding="utf-8")
    return (repo_root() / "tools" / "packaging" / "windows.nsi").read_text(encoding="utf-8")


def suite_test_files() -> list[Path]:
    """Return every test file of the suite."""
    return sorted((repo_root() / "tests").rglob("test_*.py"))
