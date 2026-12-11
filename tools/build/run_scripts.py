#!/usr/bin/env python3
"""Write the digests of the scripts a bundle's ``--_run_script`` may run.

``--_run_script`` runs a file inside the signed process, which is what lets CI walk the *shipped*
bundle instead of a test build: ``.github/workflows/build_package.yml`` and the install tests in
``tools/packaging/`` hand the walkthrough and the update banner to the installed copy.  A bundle
that ran any file handed to it would be a way to run code with the app's privileges, so the build
records the digests of those two scripts and the app runs nothing else.

A script is not alone in its folder: the walkthrough imports the driver mounted beside it, so the
driver's digest is recorded too.  The app makes the script's folder importable for exactly the
recorded digests, from the bytes it checked (``frozen_modes.run_script``), and adds no folder to
``sys.path``; anything else beside a script is not importable.  The scripts themselves import
only installed packages and the app.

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

#: The modules those scripts import from beside themselves.  A container mounts each beside its
#: script, so its digest belongs in the list: a planted module of the same name runs no code.
MODULES: tuple[Path, ...] = (
    ROOT / "tests" / "e2e" / "_drivers.py",
    ROOT / "tests" / "e2e" / "_journey_keys.py",
    ROOT / "tests" / "e2e" / "_journey_maintenance.py",
    ROOT / "tests" / "e2e" / "_journey_names.py",
    ROOT / "tests" / "e2e" / "_journey_privacy.py",
    ROOT / "tests" / "e2e" / "_journey_setup.py",
    ROOT / "tests" / "e2e" / "_journey_teacher.py",
    ROOT / "tests" / "e2e" / "_journey_upgrade.py",
    ROOT / "tests" / "e2e" / "_journey_worksheets.py",
    ROOT / "tests" / "e2e" / "_stand_in.py",
    ROOT / "tests" / "e2e" / "_walk.py",
)

#: Every file the digest list names: the scripts and the modules beside them.
RUNNABLE: tuple[Path, ...] = (*SCRIPTS, *MODULES)


def digest(path: Path) -> str:
    """Return the SHA-256 of *path*, in the hex form the app compares."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest_list(files: Iterable[Path] = RUNNABLE) -> str:
    """Return the digest file's text: one ``<sha256>  <name>`` line per file."""
    return "".join(f"{digest(file)}  {file.name}\n" for file in files)


def write_digests(files: Iterable[Path] = RUNNABLE) -> int:
    """Write the digest list and return how many files it names."""
    files = tuple(files)
    missing = [file for file in files if not file.is_file()]
    if missing:
        raise SystemExit(f"no script at {', '.join(str(file) for file in missing)}")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(digest_list(files), encoding="utf-8")
    return len(files)


if __name__ == "__main__":
    count = write_digests()
    print(f"Wrote {count} run-script digests to {OUTPUT.relative_to(ROOT)}")
