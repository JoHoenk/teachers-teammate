"""The settings file a teacher saved, as the window and the command line ask for it.

The *SettingsStore* port is what the two presentation layers would otherwise reach for: loading
the file, writing it back and keeping a copy of one that cannot be read.  This service is that
part of the application they call instead, so a presentation module names no adapter and the
application layer owns how a teacher's setup is read and written.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from ..settings_schema import LoadedSettings
from .ports import SettingsStore


class SettingsService:
    """The settings file a teacher saved: what it holds, and writing it back."""

    def __init__(self, store: SettingsStore) -> None:
        self._store = store

    def load(self, path: Path) -> LoadedSettings:
        """Return the settings *path* holds, and what was changed about them.

        Raises:
            ConfigFileParseError: the file cannot be read, or is not a settings file.
        """
        return self._store.load(path)

    def save(self, path: Path, values: Mapping[str, object]) -> None:
        """Write *values* to *path* in one step.

        Raises:
            OSError: the file cannot be written.
        """
        self._store.save(path, values)

    def keep_broken_copy(self, path: Path) -> Path | None:
        """Copy the file at *path* beside itself and return the copy; ``None`` without a file.

        Raises:
            OSError: the copy cannot be written.
        """
        return self._store.keep_broken_copy(path)
