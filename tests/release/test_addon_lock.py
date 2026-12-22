"""The lock the installed app gives to pip next to the bundle's constraints."""

from __future__ import annotations

from pathlib import Path

import pytest

from tools.build import addon_lock


def test_write_lock_writes_one_pin_per_line(tmp_path: Path) -> None:
    """
    Given  a checkout with no add-on to pin and the pins this platform resolved
    When   the lock is written
    Then   the file holds those pins and the count is returned
    """
    output = tmp_path / "_build" / "addon_lock.txt"

    count = addon_lock.write_lock(output, extra_pins=["pywin32==311", "colorama==0.4.6"])

    assert count == 2
    assert output.read_text(encoding="utf-8").splitlines() == ["colorama==0.4.6", "pywin32==311"]


def test_write_lock_with_nothing_to_pin_is_empty(tmp_path: Path) -> None:
    """
    Given  a checkout where every add-on ships with the app
    When   the lock is written without platform pins
    Then   the file is there and holds nothing, so pip reads it and fetches nothing
    """
    output = tmp_path / "addon_lock.txt"

    assert addon_lock.write_lock(output) == 0
    assert output.read_text(encoding="utf-8") == ""


def test_read_lock_pins_of_a_file_that_is_not_there_is_empty(tmp_path: Path) -> None:
    """
    Given  a constraints file the build has not written (a bundle build before the first step)
    When   its pins are read
    Then   the answer is empty, so the caller needs no test of its own
    """
    assert addon_lock.read_lock_pins(tmp_path / "missing.txt") == {}
