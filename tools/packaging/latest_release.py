#!/usr/bin/env python3
"""Find the newest published release, download one of its assets and extract its walkthrough.

The installer tests need "the version a teacher has today": the newest release that is neither
a draft nor a pre-release.  ``gh release view`` without a tag answers exactly that, so the three
install jobs ask this script instead of each repeating the call.

Usage (from the repository root, with ``gh`` on PATH and ``GH_TOKEN`` set):

    python tools/packaging/latest_release.py tag
    python tools/packaging/latest_release.py download --pattern '*-w64-setup.exe' --dir /tmp/old
    python tools/packaging/latest_release.py walkthrough --tag v1.2.3 --dir /tmp/old-walk

``tag`` prints the tag, ``download`` prints the path of the one asset that matches the pattern.
``walkthrough`` needs ``git`` only: it writes the walkthrough of a tag, with which that version
walks its own window.  A missing release, a failed download or a pattern that matches nothing
exits non-zero: the test must fail loudly, never skip, so a renamed asset cannot switch the test
off silently.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
#: The walkthrough; a tag also carries the modules it imports from beside itself (``_*.py``),
#: and a bundle runs only the ones its own build recorded a digest for.
WALKTHROUGH = "walkthrough.py"


def _git(*arguments: str) -> bytes:
    """Run ``git`` in this checkout with *arguments* and return its stdout.

    Raises:
        SystemExit: ``git`` exited non-zero.
    """
    result = subprocess.run(["git", "-C", str(ROOT), *arguments], capture_output=True, check=False)
    if result.returncode != 0:
        detail = result.stderr.decode(errors="replace").strip() or f"exit code {result.returncode}"
        raise SystemExit(f"git {' '.join(arguments)} failed: {detail}")
    return result.stdout


def _gh(*arguments: str) -> str:
    """Run ``gh`` with *arguments* and return its stdout.

    Raises:
        SystemExit: ``gh`` is missing or exited non-zero.
    """
    try:
        result = subprocess.run(["gh", *arguments], capture_output=True, text=True, check=False)
    except FileNotFoundError:
        raise SystemExit("gh is not on PATH; it is what reads the releases") from None
    if result.returncode != 0:
        detail = result.stderr.strip() or f"exit code {result.returncode}"
        raise SystemExit(f"gh {' '.join(arguments)} failed: {detail}")
    return result.stdout


def latest_tag() -> str:
    """Return the tag of the newest published release.

    ``gh release view`` without a tag names the latest release, which GitHub defines as the
    newest one that is neither a draft nor a pre-release.

    Raises:
        SystemExit: no release is published, or ``gh`` printed no tag.
    """
    data = json.loads(_gh("release", "view", "--json", "tagName"))
    tag = str(data.get("tagName", "")).strip()
    if not tag:
        raise SystemExit("gh named no release: is anything published yet?")
    return tag


def download(tag: str, pattern: str, directory: Path) -> Path:
    """Download the one asset of *tag* that matches *pattern* and return its path.

    Raises:
        SystemExit: the download failed, or the pattern matched no file or several.
    """
    directory.mkdir(parents=True, exist_ok=True)
    _gh("release", "download", tag, "--pattern", pattern, "--dir", str(directory))
    matches = sorted(directory.glob(pattern))
    if len(matches) != 1:
        raise SystemExit(f"{tag} left {len(matches)} files matching {pattern!r}, expected one")
    return matches[0]


def walkthrough(tag: str, directory: Path) -> Path:
    """Write the walkthrough of *tag* into *directory* and return the script's path.

    A bundle runs only the exact bytes its build recorded, so the files go through the line-ending
    conversion of this checkout (``--filters``), as the build's checkout did.

    Raises:
        SystemExit: the tag cannot be fetched, or it holds no walkthrough.
    """
    if not _git("tag", "--list", tag).strip():
        # ``--depth`` only in a shallow checkout: in a full one it would cut the history.
        shallow = _git("rev-parse", "--is-shallow-repository").strip() == b"true"
        depth = ["--depth=1"] if shallow else []
        _git("fetch", "--no-tags", *depth, "origin", f"refs/tags/{tag}:refs/tags/{tag}")
    listed = _git("ls-tree", "--name-only", f"refs/tags/{tag}", "tests/e2e/").decode().split()
    script = f"tests/e2e/{WALKTHROUGH}"
    if script not in listed:
        raise SystemExit(f"{tag} holds no walkthrough")
    directory.mkdir(parents=True, exist_ok=True)
    beside = [path for path in listed if path.startswith("tests/e2e/_") and path.endswith(".py")]
    for path in (script, *beside):
        content = _git("cat-file", "--filters", f"refs/tags/{tag}:{path}")
        (directory / path.rsplit("/", maxsplit=1)[-1]).write_bytes(content)
    return directory / WALKTHROUGH


def main(argv: list[str] | None = None) -> int:
    """Print the newest release's tag, download one of its assets or write a tag's walkthrough."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("tag", help="print the tag of the newest published release")
    fetch = commands.add_parser("download", help="download one asset of the newest release")
    fetch.add_argument("--pattern", required=True, help="the asset name, as a glob")
    fetch.add_argument("--dir", type=Path, required=True, help="where to put the file")
    walk = commands.add_parser("walkthrough", help="write the walkthrough of a tag")
    walk.add_argument("--tag", required=True, help="the tag of the installed old version")
    walk.add_argument("--dir", type=Path, required=True, help="an empty folder for the files")
    args = parser.parse_args(argv)

    if args.command == "walkthrough":
        print(walkthrough(args.tag, args.dir))
        return 0
    tag = latest_tag()
    if args.command == "tag":
        print(tag)
        return 0
    print(download(tag, args.pattern, args.dir))
    return 0


if __name__ == "__main__":
    sys.exit(main())
