"""What the installed app's bundle pins for the add-ons."""

from __future__ import annotations

import logging
from pathlib import Path
import sys

from ..domain.addon_packages import normalise

_logger = logging.getLogger(__name__)


#: Where the build puts the constraints file, relative to the folder the bundle's files sit in.
ADDON_CONSTRAINTS_RELATIVE = Path("teachers_teammate") / "_build" / "addon_constraints.txt"


#: Where the build puts the add-on lock, next to the constraints file.
ADDON_LOCK_RELATIVE = Path("teachers_teammate") / "_build" / "addon_lock.txt"


def _bundled_build_file(relative: Path) -> Path | None:
    """Return a file the build put into the bundle, or ``None`` outside a frozen build."""
    meipass = getattr(sys, "_MEIPASS", None)
    if not getattr(sys, "frozen", False) or meipass is None:
        return None
    path = Path(meipass) / relative
    if path.is_file():
        return path
    _logger.warning("The bundled file %s is missing", path)
    return None


def addon_constraints_path() -> Path | None:
    """Return the constraints file the installed app ships, or ``None``.

    ``None`` outside a frozen build: a source checkout or a wheel install has no bundle whose
    versions an add-on could clash with.  A frozen build without the file (the smoke test
    reports that) is logged and treated like a source run.
    """
    return _bundled_build_file(ADDON_CONSTRAINTS_RELATIVE)


def addon_lock_path() -> Path | None:
    """Return the add-on lock the installed app ships, or ``None``.

    The lock holds the versions this release was tested with (``tools/build/addon_lock.py``),
    for the packages pip resolves that the bundle's constraints say nothing about.  Without it
    pip would install whatever is newest on the day a teacher clicks *Install*, which is a
    version nobody ran.  Every add-on package ships with the app, so in a release the file pins
    only what the lock the build resolved on its own platform needed.
    """
    return _bundled_build_file(ADDON_LOCK_RELATIVE)


def read_constraints(path: Path) -> dict[str, str]:
    """Return ``{normalised name: version}`` from a constraints file of ``name==version`` lines."""
    pins: dict[str, str] = {}
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return pins
    for line in text.splitlines():
        name, separator, version = line.strip().partition("==")
        if separator and name and version and not name.startswith("#"):
            pins[normalise(name)] = version.strip()
    return pins
