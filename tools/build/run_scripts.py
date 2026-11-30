#!/usr/bin/env python3
"""Write the digests of the scripts a bundle's ``--_run_script`` may run.

``--_run_script`` runs a file inside the signed process, which is what lets CI walk the *shipped*
bundle instead of a test build: ``.github/workflows/build_package.yml`` and the install tests in
``tools/packaging/`` hand the walkthrough and the update banner to the installed copy.  A bundle
that ran any file handed to it would be a way to run code with the app's privileges, so the build
records the digests of those two scripts and the app runs nothing else.

The digests cover everything the scripts bring: the app runs the very bytes it checked and adds
no folder to ``sys.path``, and the scripts import only installed packages and the app itself.

Usage (from the repo root, before PyInstaller runs):

    python tools/build/run_scripts.py

Output: ``teachers_teammate/_build/run_scripts.txt`` (git-ignored), which the spec adds to the
bundle.  ``build_standalone.py`` writes it just before it runs PyInstaller.
"""

from __future__ import annotations

from collections.abc import Iterable
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
OUTPUT = ROOT / "teachers_teammate" / "_build" / "run_scripts.txt"

#: The scripts CI runs in a shipped bundle.  ``tests/release/test_run_scripts.py`` keeps this
#: list equal to the scripts the workflows and the install tests pass to ``--_run_script``.
SCRIPTS: tuple[Path, ...] = (
    ROOT / "tests" / "e2e" / "walkthrough.py",
    ROOT / "tests" / "e2e" / "update_banner.py",
)


def digest(path: Path) -> str:
    """Return the SHA-256 of *path*, in the hex form the app compares."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest_list(scripts: Iterable[Path] = SCRIPTS) -> str:
    """Return the digest file's text: one ``<sha256>  <name>`` line per script."""
    return "".join(f"{digest(script)}  {script.name}\n" for script in scripts)


def write_digests(scripts: Iterable[Path] = SCRIPTS) -> int:
    """Write the digest list and return how many scripts it names."""
    scripts = tuple(scripts)
    missing = [script for script in scripts if not script.is_file()]
    if missing:
        raise SystemExit(f"no script at {', '.join(str(script) for script in missing)}")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(digest_list(scripts), encoding="utf-8")
    return len(scripts)


if __name__ == "__main__":
    count = write_digests()
    print(f"Wrote {count} run-script digests to {OUTPUT.relative_to(ROOT)}")
