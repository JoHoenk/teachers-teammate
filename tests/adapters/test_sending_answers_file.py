"""Tests for the file of the remembered "don't ask again" answers."""

from __future__ import annotations

from pathlib import Path

import pytest

from teachers_teammate.exceptions import ConfigFileNotWrittenError
from teachers_teammate.infrastructure.sending_answers_file import (
    SENDING_ANSWERS_FILE_NAME,
    SendingAnswersFile,
)
from teachers_teammate.messages import config_file_not_written, message_of


@pytest.mark.criterion("Remember_Sending_Answers_Kept_On_This_Computer")
def test_answers_kept_are_read_back_by_the_next_start(tmp_path: Path) -> None:
    """
    Given  no file yet
    When   two answers are kept, and a new store -- the next start -- reads the file
    Then   it holds both, and nothing is remembered before the first answer
    """
    path = tmp_path / "sending_answers.json"
    assert SendingAnswersFile(path).remembered_fingerprints() == frozenset()

    SendingAnswersFile(path).keep_fingerprints(["v2|b", "v2|a"])

    assert SendingAnswersFile(path).remembered_fingerprints() == {"v2|a", "v2|b"}


def test_keeping_no_answer_removes_the_file(tmp_path: Path) -> None:
    """
    Given  a file holding an answer
    When   no answer is kept (every one taken back, or restore defaults)
    Then   the file is gone
    """
    path = tmp_path / "sending_answers.json"
    store = SendingAnswersFile(path)
    store.keep_fingerprints(["v2|a"])

    store.keep_fingerprints([])

    assert not path.exists()


@pytest.mark.parametrize("text", ["[not json", '{"v2|a": true}'], ids=["no-json", "no-list"])
def test_a_damaged_file_holds_no_answer_so_the_app_asks_again(tmp_path: Path, text: str) -> None:
    """
    Given  a file that is no JSON list
    When   the answers are read
    Then   none is remembered: the app asks before it sends, the safe direction
    """
    path = tmp_path / "sending_answers.json"
    path.write_text(text, encoding="utf-8")

    assert SendingAnswersFile(path).remembered_fingerprints() == frozenset()


def test_answers_that_cannot_be_written_raise_an_error_that_names_the_file(tmp_path: Path) -> None:
    """
    Given  a path whose folder is a file, so nothing can be written there
    When   an answer is kept
    Then   the error names the answers file, and the system's own error is its cause
    """
    blocker = tmp_path / "not-a-folder"
    blocker.write_text("", encoding="utf-8")

    with pytest.raises(ConfigFileNotWrittenError) as raised:
        SendingAnswersFile(blocker / SENDING_ANSWERS_FILE_NAME).keep_fingerprints(["v2|a"])

    assert message_of(raised.value) == config_file_not_written(SENDING_ANSWERS_FILE_NAME)
    assert isinstance(raised.value.__cause__, OSError)
