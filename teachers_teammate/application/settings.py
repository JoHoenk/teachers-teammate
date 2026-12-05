"""The settings file a teacher saved, as the window and the command line ask for it.

The *SettingsStore* port is what the two presentation layers would otherwise reach for: loading
the file, writing it back and keeping a copy of one that cannot be read.  This service is that
part of the application they call instead, so a presentation module names no adapter and the
application layer owns how a teacher's setup is read and written.

It also answers which file that is: the default one in the config root, the one to load for this
start, and whether it is a first start at all.  The two path questions are handed in as plain
callables, so the rules of the config and data roots stay outside the application.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from ..config import INSTALLER_SETTING_KEYS
from ..exceptions import ConfigFileParseError
from ..settings_schema import LoadedSettings
from .ports import SettingsStore


class SettingsService:
    """The settings file a teacher saved: which one, what it holds, and writing it back."""

    def __init__(
        self,
        store: SettingsStore,
        *,
        default_config_path: Callable[[], Path],
        resolve_config_path: Callable[[str | None], Path | None],
    ) -> None:
        self._store = store
        self._default_config_path = default_config_path
        self._resolve_config_path = resolve_config_path

    def default_config_path(self) -> Path:
        """Return the default ``ocr.toml`` path inside the config root."""
        return self._default_config_path()

    def resolve_config_path(self, explicit: str | None) -> Path | None:
        """Return the config file path to load, or ``None`` when none applies."""
        return self._resolve_config_path(explicit)

    def first_start_settings(self, path: Path | None) -> dict[str, Any] | None:
        """Return what the installer chose when *path* is no saved setup yet, else ``None``.

        A first start is a missing settings file, or one that holds only the keys the installer
        writes (``INSTALLER_SETTING_KEYS``): the teacher has not set the app up then, and the
        Setup Assistant must still run.  The dict carries those keys, so the first save does not
        undo them.  The keys are the ones the file holds, also those the schema drops: a file
        with a retired key was saved by an app that was set up.  A file that cannot be read is a
        saved setup, so the caller reports it.
        """
        if path is None or not self._store.has_file(path):
            return {}
        try:
            loaded = self._store.load(path)
        except ConfigFileParseError:
            return None  # the caller reads it again and warns about it
        if loaded.keys <= INSTALLER_SETTING_KEYS:
            return loaded.values
        return None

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
