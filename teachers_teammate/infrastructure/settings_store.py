"""The settings file ``ocr.toml``: read, written in one step, and kept when it cannot be read.

This is the *SettingsStore* adapter, the one module that opens a settings file.  What keys exist,
what they default to and what they accept is :mod:`teachers_teammate.settings_schema`; which values
a run uses is :mod:`teachers_teammate.config`.  The GUI and the CLI are handed one instance, built
in the composition root, so both read and write a teacher's setup the same way.

A file that cannot be read is copied beside itself before anything writes over it: the first broken
file is the one worth keeping, so an existing copy is never replaced.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
import shutil
import tomllib
from typing import Any

from ..atomic_file import write_text_atomic
from ..exceptions import ConfigFileParseError
from ..messages import config_file_not_utf8, config_file_unreadable, message_of
from ..settings_schema import LoadedSettings, normalize_settings

__all__ = ["TomlSettingsFile"]

_TOML_ESCAPES = {
    "\\": "\\\\",
    '"': '\\"',
    "\n": "\\n",
    "\r": "\\r",
    "\t": "\\t",
    "\b": "\\b",
    "\f": "\\f",
}


class TomlSettingsFile:
    """The settings file a teacher saved: the values it holds, and the text it is written as."""

    def has_file(self, path: Path) -> bool:
        """Return whether *path* holds a settings file to read."""
        return path.is_file()

    def load(self, path: Path) -> LoadedSettings:
        """Parse *path* as TOML and return the settings it holds, and what was changed about them.

        Keys the schema does not know are dropped; a value a key does not accept is left out (the
        default applies) and reported in ``notices``, so a caller can say so instead of changing a
        teacher's setting silently.

        Raises:
            ConfigFileParseError: the file cannot be read, or is not TOML.
        """
        return normalize_settings(self._read(path))

    def save(self, path: Path, values: Mapping[str, object]) -> None:
        """Write *values* to *path* in one step, so a crash never leaves half a file behind.

        Raises:
            OSError: the file cannot be written at all.
        """
        write_text_atomic(path, self.dump(values))

    def dump(self, values: Mapping[str, object]) -> str:
        """Serialize *values* to ``ocr.toml`` text; :meth:`load` reads it back unchanged.

        ``None`` values are skipped.  Keys are written in iteration order.

        Raises:
            TypeError: a value is of a type a settings file cannot hold (the schema produces none).
        """
        lines = ["# ocr.toml — Teacher's Teammate configuration\n"]
        for key, value in values.items():
            if value is None:
                continue
            lines.append(f"{key} = {_toml_value(key, value)}\n")
        return "".join(lines)

    def keep_broken_copy(self, path: Path) -> Path | None:
        """Copy the settings file at *path* that cannot be read, and return the copy.

        The copy is ``<name>.broken``, or the next free ``<name>.broken.<n>``: an existing copy is
        never overwritten, because the first broken file is the one worth keeping.  ``None`` when
        there is no file to copy.
        """
        if not path.is_file():
            return None
        target = path.with_name(f"{path.name}.broken")
        counter = 1
        while target.exists():
            target = path.with_name(f"{path.name}.broken.{counter}")
            counter += 1
        shutil.copy2(path, target)
        return target

    @staticmethod
    def _read(path: Path) -> dict[str, Any]:
        """Return the parsed TOML of *path*, raising :exc:`ConfigFileParseError` on failure."""
        try:
            with path.open("rb") as fh:
                return tomllib.load(fh)
        except UnicodeDecodeError as exc:
            position = exc.start
            raise ConfigFileParseError(config_file_not_utf8(path, position)) from exc
        except OSError as exc:
            # Without its file name: the sentence around the reason already gives the path.
            reason = message_of(OSError(exc.errno, exc.strerror) if exc.errno else exc)
            raise ConfigFileParseError(config_file_unreadable(path, reason)) from exc
        except tomllib.TOMLDecodeError as exc:
            raise ConfigFileParseError(config_file_unreadable(path, message_of(exc))) from exc


def _toml_escape(value: str) -> str:
    """Return *value* escaped for a single-line TOML basic string."""
    out: list[str] = []
    for char in value:
        escape = _TOML_ESCAPES.get(char)
        if escape is not None:
            out.append(escape)
        elif ord(char) < 0x20 or ord(char) == 0x7F:
            out.append(f"\\u{ord(char):04X}")
        else:
            out.append(char)
    return "".join(out)


def _survives_block_string(value: str) -> bool:
    """Return whether *value* reads back unchanged from a multi-line basic string.

    A block string trims the newline after its opening delimiter and takes the one before its
    closing delimiter as content, so only a value of several lines without a backslash, a
    carriage return, a control character or a trailing quote can use it.
    """
    if "\n" not in value or value.endswith('"') or '"""' in value:
        return False
    for char in value:
        if char in "\n\t":
            continue
        if char in "\\\r" or ord(char) < 0x20 or ord(char) == 0x7F:
            return False
    return True


def _toml_string(value: str) -> str:
    """Return *value* as a TOML string that reads back as *value*.

    A value of several lines keeps the block form, so a prompt stays readable in ``ocr.toml``;
    anything a block cannot carry is written as one escaped line.
    """
    if _survives_block_string(value):
        return f'"""\n{value}"""'
    return f'"{_toml_escape(value)}"'


def _toml_value(key: str, value: object) -> str:
    """Return *value* of the settings *key* as a TOML value.

    Raises:
        TypeError: the value is of a type a settings file cannot hold.
    """
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return _toml_string(value)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_toml_value(key, item) for item in value) + "]"
    raise TypeError(f"{key}: a settings file cannot hold a {type(value).__name__}")
