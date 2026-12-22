#!/usr/bin/env python3
"""Write the lock the installed app gives to pip: the pins this release was tested with.

Every add-on ships with the app — spaCy and the online services' LangChain packages are its
dependencies — so an install under Settings → Add-ons finds nothing to fetch.  What is left to pin
are the packages spaCy and friends name that the bundle's constraints leave out as build tools
(``setuptools``): they are taken from ``requirements_lock.txt``.  The file is passed to pip as a
second ``-c`` next to ``addon_constraints.txt``.

A bundle build adds the pins its own platform resolved and the bundle's constraints do not hold —
a dependency only Windows or macOS needs (``tools/build/platform_lock.py``).

Usage (from the repo root, inside the build environment, before PyInstaller runs):

    python tools/build/addon_constraints.py
    python tools/build/addon_lock.py

Output: ``teachers_teammate/_build/addon_lock.txt`` (git-ignored), which the spec adds to the
bundle.  ``build_standalone.py`` runs ``platform_lock.py``, which calls :func:`write_lock`.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent.parent
BUNDLE = ROOT / "teachers_teammate" / "_build" / "addon_constraints.txt"
LOCK = ROOT / "requirements_lock.txt"
OUTPUT = ROOT / "teachers_teammate" / "_build" / "addon_lock.txt"

# The build environment installs the project, but a developer running this from a plain checkout
# has not: the repo root makes ``tools.build`` importable either way.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.build.addon_constraints import BUILD_ONLY  # noqa: E402
from tools.build.make_constraints import normalize, parse_pins  # noqa: E402


def lock_pins(text: str) -> dict[str, str]:
    """Return ``{normalised name: version}`` of a ``name==version`` file."""
    pins: dict[str, str] = {}
    for pin in parse_pins(text):
        name, _, version = pin.partition("==")
        pins[normalize(name)] = version
    return pins


def read_lock_pins(lock: Path) -> dict[str, str]:
    """Return the pins of *lock*, empty when the file is not there."""
    return lock_pins(lock.read_text(encoding="utf-8")) if lock.is_file() else {}


def left_out_pins(lock: Path = LOCK) -> dict[str, str]:
    """Return the locked runtime packages the bundle's constraints leave out as build tools."""
    return {name: pin for name, pin in read_lock_pins(lock).items() if name in BUILD_ONLY}


def write_lock(
    output: Path = OUTPUT, extra_pins: Iterable[str] = (), lock: Path = LOCK
) -> int:
    """Write the lock, with *extra_pins* of this platform; return how many pins it holds."""
    by_name = left_out_pins(lock) | lock_pins("\n".join(extra_pins))
    pins = [f"{name}=={version}" for name, version in sorted(by_name.items())]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("".join(f"{pin}\n" for pin in pins), encoding="utf-8")
    return len(pins)


def main() -> int:
    """Write the lock and say how many pins it holds."""
    count = write_lock()
    print(f"Wrote {count} add-on pins to {OUTPUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
