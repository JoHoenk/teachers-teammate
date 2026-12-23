#!/usr/bin/env python3
"""Extract the requirements of pyproject.toml into a requirements file for the wheel.

Used by ``//teachers_teammate:wheel_requires`` so the Bazel-built wheel's ``Requires-Dist``
metadata is derived from pyproject.toml — the single source of truth for pip dependencies —
instead of a hand-maintained list in BUILD that can drift out of sync.

Usage:
    extract_wheel_requires.py <pyproject.toml> <output.txt>

The output holds ``[project.dependencies]``, which is every package a teacher's install carries:
the app has no extras at run time.  The tooling extras (``test``, ``dev``) are left out.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import tomllib


def requirements(pyproject: dict) -> list[str]:
    """Return the base requirements of *pyproject*."""
    return list(pyproject["project"]["dependencies"])


def main(argv: list[str] | None = None) -> int:
    """Write the base requirements to the output file."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pyproject", type=Path)
    parser.add_argument("output", type=Path, help="where the requirements go")
    args = parser.parse_args(argv)

    data = tomllib.loads(args.pyproject.read_text(encoding="utf-8"))
    args.output.write_text("\n".join(requirements(data)) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
