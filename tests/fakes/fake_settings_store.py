"""The settings file as a test scripts it: what reading it answers, and which copies fail.

What a test does not script goes to the file on disk through the app's own adapter, so the test
still reads what was written.
"""

from __future__ import annotations

from pathlib import Path
from collections.abc import Mapping

from teachers_teammate.application.ports import SettingsStore
from teachers_teammate.infrastructure.settings_store import TomlSettingsFile
from teachers_teammate.settings_schema import LoadedSettings


class FakeSettingsStore:
    """A ``SettingsStore`` with scripted answers and failures over the real file."""

    def __init__(
        self,
        *,
        loaded: LoadedSettings | None = None,
        load_error: Exception | None = None,
        copies_refused: float = 0,
    ) -> None:
        #: What every read answers, instead of the file's content.
        self.loaded = loaded
        #: What every read raises, instead of answering.
        self.load_error = load_error
        #: How many of the next copies fail, as on a full disk; ``math.inf`` for all of them.
        self.copies_refused = copies_refused
        self._file = TomlSettingsFile()

    def has_file(self, path: Path) -> bool:
        """Say whether the file is there."""
        return self._file.has_file(path)

    def load(self, path: Path) -> LoadedSettings:
        """Return the scripted settings or raise the scripted error, else read the file."""
        if self.load_error is not None:
            raise self.load_error
        return self.loaded if self.loaded is not None else self._file.load(path)

    def save(self, path: Path, values: Mapping[str, object]) -> None:
        """Write the file."""
        self._file.save(path, values)

    def keep_broken_copy(self, path: Path) -> Path | None:
        """Refuse while copies are refused, else copy the file."""
        if self.copies_refused:
            self.copies_refused -= 1
            raise OSError("no room for a copy")
        return self._file.keep_broken_copy(path)


def as_settings_store(store: FakeSettingsStore) -> SettingsStore:
    """Return *store* as the port, so the type checker holds it to it."""
    return store
