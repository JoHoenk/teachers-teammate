"""A ``QSettings`` in memory: what a widget writes in a test, read back without the user's file.

``value`` / ``setValue`` / ``remove`` are the three calls the app makes.  A test reads
:attr:`store` to see what a window saved and plants a value as if an earlier session had saved it.
``tests/harness/test_fake_memory_settings.py`` holds it to a real ``QSettings`` on a file: what is
written comes back with its type, and nothing written comes back as the default.
"""

from __future__ import annotations

from typing import ClassVar


class MemorySettings:
    """A ``QSettings`` whose answers live in a dict.

    ``monkeypatch.setattr(module, "app_settings", lambda: store)`` hands a widget this file.
    """

    def __init__(self, store: dict[str, object] | None = None) -> None:
        #: What was written, under the keys it was written with.
        self.store: dict[str, object] = {} if store is None else store

    def value(self, key: str, default: object = None) -> object:
        """Return what was written under *key*, or *default* when nothing was."""
        return self.store.get(key, default)

    def setValue(self, key: str, value: object) -> None:
        """Write *value* under *key*, keeping its type as the settings file does."""
        self.store[key] = value

    def remove(self, key: str) -> None:
        """Forget what was written under *key*."""
        self.store.pop(key, None)


class SharedMemorySettings(MemorySettings):
    """A ``MemorySettings`` whose store every instance shares.

    A window that calls ``app_settings()`` itself builds its own, so a test replaces the function
    with this class: every window writes into :attr:`shared`, which the test clears and reads.
    """

    #: What every instance reads and writes.
    shared: ClassVar[dict[str, object]] = {}

    def __init__(self, *_args: object) -> None:
        """Take the class's store, so two windows share it, and ignore the arguments."""
        super().__init__(type(self).shared)
