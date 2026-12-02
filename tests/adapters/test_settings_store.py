"""Unit tests for teachers_teammate.infrastructure.settings_store.

The store is the one module that opens a settings file: it reads ``ocr.toml``, writes it in one
step and keeps a copy of a file it cannot read.  What the values mean is
:mod:`tests.adapters.test_config`; these tests hold the file itself.
"""

from __future__ import annotations

from pathlib import Path
import tomllib

import pytest

from teachers_teammate.exceptions import ConfigFileParseError
from teachers_teammate.infrastructure.settings_store import TomlSettingsFile
from teachers_teammate.messages import Message, MessageKey, config_file_not_utf8, message_of
from teachers_teammate.settings_schema import SETTINGS
from tests.conftest import make_config

#: The adapter under test; it holds no state, so one instance serves every test.
_STORE = TomlSettingsFile()


# ── The settings file round-trips ──────────────────────────────────────────

#: Values a TOML basic string cannot hold as they are.
HOSTILE_TEXT = [
    "",
    "   ",
    "plain",
    "two\nlines",
    "two\nlines\n",
    "\nleading newline",
    'a quote " inside',
    'ends with a quote"',
    'has """ triple',
    "a back\\slash",
    "a carriage\rreturn",
    "a carriage return\r\npair",
    "control \x07 here",
    "nul \x00 here",
    "delete \x7f here",
    "tab\there",
    "emoji 😀 on two\nlines",
]


@pytest.mark.parametrize("text", HOSTILE_TEXT)
def test_dump_round_trips_hostile_text(text: str, tmp_path: Path) -> None:
    """
    Given  a value with characters a TOML basic string cannot hold as they are
    When   dump() writes it and it is read back with tomllib
    Then   the value is unchanged
    """
    path = tmp_path / "ocr.toml"
    path.write_text(_STORE.dump({"evaluate_prompt": text}), encoding="utf-8")

    with path.open("rb") as handle:
        assert tomllib.load(handle)["evaluate_prompt"] == text


def test_dump_keeps_a_multiline_prompt_readable() -> None:
    """
    Given  a prompt of several lines that a block string can carry
    When   dump() writes it
    Then   it uses the block form and adds no newline of its own
    """
    text = "First line.\nSecond line."

    written = _STORE.dump({"evaluate_prompt": text})

    assert '"""' in written
    assert tomllib.loads(written)["evaluate_prompt"] == text


def test_dump_writes_switches_inside_a_list() -> None:
    """
    Given  a list that holds a switch, a whole number and a fraction
    When   dump() serialises it
    Then   the file reads back as the same list
    """
    written = _STORE.dump({"k": [True, "a", 2, 1.5]})

    assert tomllib.loads(written)["k"] == [True, "a", 2, 1.5]


@pytest.mark.parametrize("value", [Path("/tmp"), {"a": 1}, b"bytes", object()])
def test_dump_refuses_a_value_the_file_cannot_hold(value: object) -> None:
    """
    Given  a value of a type no key of the schema produces
    When   dump() serialises it
    Then   it raises TypeError naming the key
    """
    with pytest.raises(TypeError, match="input"):
        _STORE.dump({"input": value})


def test_load_raises_on_invalid_toml(tmp_path: Path) -> None:
    """
    Given  a file with invalid TOML syntax
    When   the store loads it
    Then   the failure is a ConfigFileParseError, so a caller keeps the file instead of writing
           over it
    """
    cfg_file = tmp_path / "bad.toml"
    cfg_file.write_text("this = [broken toml")

    with pytest.raises(ConfigFileParseError) as raised:
        _STORE.load(cfg_file)

    assert message_of(raised.value).key is MessageKey.CONFIG_FILE_UNREADABLE


def test_load_of_a_file_that_cannot_be_opened_says_so(tmp_path: Path) -> None:
    """
    Given  no settings file at the path, so opening it fails
    When   the store loads it
    Then   the failure is a message that names the file
    """
    missing = tmp_path / "ocr.toml"

    with pytest.raises(ConfigFileParseError) as raised:
        _STORE.load(missing)

    message = message_of(raised.value)
    assert message.key is MessageKey.CONFIG_FILE_UNREADABLE
    assert message.args["path"] == str(missing)
    reason = message.args["reason"]
    assert isinstance(reason, Message)
    assert str(missing) not in str(reason.args["text"]), "the line names the file once"


def test_every_schema_key_survives_a_save_and_load(tmp_path: Path) -> None:
    """
    Given  a settings file holding a value for every key of the schema
    When   it is loaded and written again, twice
    Then   the file stops changing and no key was lost
    """
    values = {setting.key: setting.default for setting in SETTINGS if setting.default is not None}
    path = tmp_path / "ocr.toml"

    _STORE.save(path, values)
    _STORE.save(path, dict(_STORE.load(path).values))
    settled = path.read_text(encoding="utf-8")
    _STORE.save(path, dict(_STORE.load(path).values))

    assert path.read_text(encoding="utf-8") == settled
    assert set(_STORE.load(path).values) == set(values)


def test_a_prompt_keeps_its_text_across_saves(tmp_path: Path) -> None:
    """
    Given  a settings file with a prompt of the teacher's own
    When   it is saved and read back three times
    Then   the prompt is the same text every time, so the content review's fingerprint holds
    """
    path = tmp_path / "ocr.toml"
    prompt = "Review this text in two sentences."
    _STORE.save(path, {"evaluate_prompt": prompt})

    seen = set()
    for _ in range(3):
        values = _STORE.load(path).values
        seen.add(values["evaluate_prompt"])
        _STORE.save(path, dict(values))

    assert seen == {prompt}
    assert make_config(tmp_path, evaluate_prompt=prompt).evaluate_prompt == prompt


def test_a_prompt_that_grew_a_newline_per_save_reads_as_it_was(tmp_path: Path) -> None:
    """
    Given  a settings file whose prompt gained a newline on every save
    When   load() reads it
    Then   the trailing whitespace is gone
    """
    path = tmp_path / "ocr.toml"
    path.write_text('evaluate_prompt = """\nReview this text.\n\n"""\n', encoding="utf-8")

    assert _STORE.load(path).values["evaluate_prompt"] == "Review this text."


def test_a_settings_file_that_is_not_utf8_is_a_parse_error(tmp_path: Path) -> None:
    """
    Given  a settings file an older Windows editor saved in a code page rather than UTF-8
    When   load() reads it
    Then   the failure is a ConfigFileParseError, so a caller keeps the file instead of writing
           over it
    """
    path = tmp_path / "ocr.toml"
    path.write_bytes('language = "Français"\n'.encode("cp1252"))

    with pytest.raises(ConfigFileParseError) as raised:
        _STORE.load(path)

    assert message_of(raised.value) == config_file_not_utf8(path, 16)


def test_keep_broken_copy_keeps_the_first_copy(tmp_path: Path) -> None:
    """
    Given  a settings file that cannot be read
    When   a copy is asked for twice
    Then   both copies are kept, and the file itself is unchanged
    """
    path = tmp_path / "ocr.toml"
    path.write_text("not toml at all", encoding="utf-8")

    first = _STORE.keep_broken_copy(path)
    second = _STORE.keep_broken_copy(path)

    assert first is not None and second is not None
    assert (first.name, second.name) == ("ocr.toml.broken", "ocr.toml.broken.1")
    assert path.read_text(encoding="utf-8") == "not toml at all"


def test_keep_broken_copy_of_a_missing_file_is_none(tmp_path: Path) -> None:
    """
    Given  no settings file
    When   a copy is asked for
    Then   there is nothing to copy
    """
    assert _STORE.keep_broken_copy(tmp_path / "ocr.toml") is None


def test_save_leaves_no_temporary_file(tmp_path: Path) -> None:
    """
    Given  settings written in one step
    When   the folder is listed afterwards
    Then   only the settings file is there
    """
    _STORE.save(tmp_path / "ocr.toml", {"language": "German"})

    assert [path.name for path in tmp_path.iterdir()] == ["ocr.toml"]
