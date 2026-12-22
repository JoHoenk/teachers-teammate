#!/usr/bin/env python3
"""Write the lock the installed app gives to pip: the pins this release was tested with.

Every add-on ships with the app — spaCy and the online services' LangChain packages are its
dependencies — so an install under Settings → Add-ons finds nothing to fetch and there is nothing
left to pin here.  The file is still written, and still passed to pip as a second ``-c`` next to
``addon_constraints.txt``, because that machinery is what a model download of the same page uses.

A bundle build adds the pins its own platform resolved and the bundle's constraints do not hold —
a dependency only Windows or macOS needs (``tools/build/platform_lock.py``).  A plain checkout
writes the file as it is.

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
OUTPUT = ROOT / "teachers_teammate" / "_build" / "addon_lock.txt"

# The build environment installs the project, but a developer running this from a plain checkout
# has not: the repo root makes ``tools.build`` importable either way.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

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


def write_lock(output: Path = OUTPUT, extra_pins: Iterable[str] = ()) -> int:
    """Write the lock, with *extra_pins* of this platform; return how many pins it holds."""
    pins = sorted(set(extra_pins))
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
