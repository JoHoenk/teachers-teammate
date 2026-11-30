"""The key file of a test, seen as a mapping: reading and writing it goes through the file."""

from __future__ import annotations

from collections.abc import Iterator, MutableMapping
import json
from pathlib import Path


class KeyFile(MutableMapping[str, str]):
    """The plain-text key file of a test, so a test reads what the app saved and plants a key.

    ``tests/conftest.py`` points ``credential_store.key_file()`` at the file and hands the test
    this view.  Every read and write goes through the real file, and
    ``credential_store.key_file().stat().st_mode`` says what mode the app left it in.
    """

    def __init__(self, path: Path) -> None:
        self.path = path

    def _current(self) -> dict[str, str]:
        try:
            stored = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        return {str(name): str(value) for name, value in stored.items()}

    def _save(self, values: dict[str, str]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(values, indent=2, sort_keys=True), encoding="utf-8")

    def __getitem__(self, name: str) -> str:
        return self._current()[name]

    def __setitem__(self, name: str, value: str) -> None:
        values = self._current()
        values[name] = value
        self._save(values)

    def __delitem__(self, name: str) -> None:
        values = self._current()
        del values[name]
        self._save(values)

    def __iter__(self) -> Iterator[str]:
        return iter(self._current())

    def __len__(self) -> int:
        return len(self._current())

    def __repr__(self) -> str:
        return f"KeyFile({self._current()!r})"
