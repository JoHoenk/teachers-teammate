"""The memory settings answer as ``QSettings`` does, so a widget's test pins the same behaviour.

A settings file gives a written value back with its type and gives a default for a key nothing
wrote; a widget that relied on anything else would pass against the fake and fail on the teacher's
machine.  Every case here is run twice: against the fake and against a real ``QSettings`` on a file
in ``tmp_path``.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from PySide6.QtCore import QSettings

from tests.fakes.memory_settings import MemorySettings, SharedMemorySettings

#: What a widget writes: text, bytes, an empty text, and a number.
WRITTEN: tuple[tuple[str, object], ...] = (
    ("view/split", "300,500,400"),
    ("view/geometry", b"\x00\x01binary"),
    ("settings/last_page", ""),
    ("view/zoom", 3),
)


def _file(path: Path) -> QSettings:
    """Return a real ``QSettings`` on an INI file, as the app keeps on a Windows machine."""
    return QSettings(str(path / "settings.ini"), QSettings.Format.IniFormat)


def _both(tmp_path: Path) -> tuple[MemorySettings, QSettings]:
    """Return the fake and the real settings file, each holding what :data:`WRITTEN` wrote.

    The file is written, flushed and opened again, so what is read is what a later session finds
    on the disk rather than what one process kept in memory.
    """
    memory = MemorySettings()
    written = _file(tmp_path)
    for key, value in WRITTEN:
        memory.setValue(key, value)
        written.setValue(key, value)
    written.sync()
    del written
    return memory, _file(tmp_path)


@pytest.mark.parametrize(("key", "_written"), WRITTEN)
def test_every_written_value_reads_back_as_the_settings_file_gives_it(
    tmp_path: Path, key: str, _written: object
) -> None:
    """
    Given  the same value written to the fake and to a real settings file
    When   each is asked for it
    Then   both answer the same, so a test reads what a teacher's machine would
    """
    memory, real = _both(tmp_path)

    assert memory.value(key) == real.value(key)


def test_a_key_nothing_wrote_falls_back_to_the_default(tmp_path: Path) -> None:
    """
    Given  a key neither the fake nor the settings file holds
    When   it is read without a default and with one
    Then   both answer ``None`` and then the default they were given
    """
    memory, real = _both(tmp_path)

    assert memory.value("view/unknown") is None
    assert real.value("view/unknown") is None
    assert memory.value("view/unknown", "fallback") == real.value("view/unknown", "fallback")


def test_a_removed_key_reads_as_nothing_was_written(tmp_path: Path) -> None:
    """
    Given  a key both hold, removed both by ``remove`` and by writing ``None``
    When   it is read back
    Then   both answer the default, so a widget's reset leaves no value behind
    """
    memory, real = _both(tmp_path)

    memory.remove("view/split")
    real.remove("view/split")
    memory.setValue("view/zoom", None)
    real.setValue("view/zoom", None)

    assert memory.value("view/split", "gone") == real.value("view/split", "gone")
    assert memory.value("view/zoom", "gone") == real.value("view/zoom", "gone")


def test_the_shared_settings_keep_one_store_for_every_window() -> None:
    """
    Given  two instances of the settings every window builds for itself
    When   one of them writes a value
    Then   the other reads it, and the class holds what was written
    """
    SharedMemorySettings.shared.clear()

    SharedMemorySettings().setValue("view/check_split", "300,500,400")

    assert SharedMemorySettings().value("view/check_split") == "300,500,400"
    assert SharedMemorySettings.shared == {"view/check_split": "300,500,400"}
