"""The token probe can load the app's page readers, with what its own Bazel target gives it.

The probe imports ``composition.py`` only once it reads a page, so ``--help`` never reaches it.
The probe is this test's only data: no other binary's runfiles make up for a missing dependency.
"""

from __future__ import annotations

import os
import subprocess

from tests._repo import repo_root

TIMEOUT_S = 120.0


def test_the_token_probe_can_load_the_app_s_page_readers() -> None:
    """
    Given  the token probe, started with its own runfiles and packages
    When   its interpreter imports the module that builds the page readers
    Then   it exits 0, so the target names that module and every package it needs at import
    """
    args = {"RULES_PYTHON_ADDITIONAL_INTERPRETER_ARGS": "-m teachers_teammate.composition"}

    done = subprocess.run(
        [str(repo_root() / "tools/dev/ocr_page_tokens")],
        env={**os.environ, **args},
        capture_output=True,
        text=True,
        timeout=TIMEOUT_S,
        check=False,
    )

    assert done.returncode == 0, done.stderr
