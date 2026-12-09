#!/usr/bin/env python3
"""Which of a pull request's changes the bundle and wheel builds have to see.

The three bundles and the wheel are built and installed for the paths that can break them — the
app, the walks that run on them and the stand-in they proofread against, the packaging, release and
licence scripts, and the dependency lists the builds are made from.  `pull_request_checks.yml` asks this script about a pull request's diff: the answer
decides whether its `bundles` and `wheel` jobs run at all, so a required check is never left waiting
for a build a docs-only pull request did not start.

Usage (from the repository root, on the pull request's checkout):

    python tools/ci/changed_paths.py --bundles

It prints ``true`` or ``false``.  The paths are :data:`BUNDLE_PATHS`; `docs/deployment.md` shows the
same list, and a test holds the two together.
"""

from __future__ import annotations

import argparse
import fnmatch
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]

#: The paths whose change means the bundles and the wheel are built and installed: the app itself,
#: the walks a build runs and the stand-in they proofread against, the packaging, build, release and
#: licence tooling, the files a build resolves its dependencies from, and the workflows that run
#: them.  A pattern without a slash names a file of the repository's root.
BUNDLE_PATHS: tuple[str, ...] = (
    "teachers_teammate/**",
    "tests/e2e/**",
    "tests/fakes/serve_stand_in.py",
    "tests/fakes/fake_ollama.py",
    "tools/packaging/**",
    "tools/build/**",
    "tools/release/**",
    "tools/licenses/**",
    "tools/ci/changed_paths.py",
    "pyproject.toml",
    "requirements*.txt",
    "MODULE.bazel*",
    ".python-version",
    ".github/actions/build-venv/**",
    ".github/workflows/build_*.yml",
    ".github/workflows/pull_request_checks.yml",
)


def covers(pattern: str, path: str) -> bool:
    """Whether *path*, a file of the repository, is under *pattern*.

    ``*`` crosses a folder separator, so ``tests/e2e/**`` is every file below that folder; a
    pattern without one names a file of the root, which ``requirements*.txt`` and ``MODULE.bazel*``
    are.
    """
    if "/" not in pattern and "/" in path:
        return False
    return fnmatch.fnmatchcase(path, pattern)


def builds_bundles(paths: list[str]) -> bool:
    """Whether a diff of *paths* is one the bundles have to be built for."""
    return any(covers(pattern, path) for path in paths for pattern in BUNDLE_PATHS)


def diff(base: str, head: str) -> list[str]:
    """Return the files that changed between *base* and *head*, as the merge base sees them.

    Raises:
        SystemExit: ``git`` cannot answer, which is a checkout this job cannot work with.
    """
    result = subprocess.run(
        ["git", "-C", str(ROOT), "diff", "--name-only", f"{base}...{head}"],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        detail = result.stderr.strip() or f"exit code {result.returncode}"
        raise SystemExit(f"git diff {base}...{head} failed: {detail}")
    return [line for line in result.stdout.splitlines() if line]


def main(argv: list[str] | None = None) -> int:
    """Print whether the bundles are built for this diff."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--bundles",
        action="store_true",
        help="print whether this diff changes a path the bundles are built for",
    )
    parser.add_argument(
        "--base",
        default=f"origin/{os.environ.get('GITHUB_BASE_REF') or 'main'}",
        help="the ref the diff starts from (default: the pull request's base branch)",
    )
    parser.add_argument("--head", default="HEAD", help="the ref the diff ends at (default: HEAD)")
    options = parser.parse_args(argv)
    if not options.bundles:
        parser.error("name what to answer: --bundles")
    print("true" if builds_bundles(diff(options.base, options.head)) else "false")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
