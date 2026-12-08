"""Tests for the "don't ask again" answers as the application keeps them."""

from __future__ import annotations

from collections.abc import Iterable
import logging

import pytest

from teachers_teammate.application.sending_answers import SendingAnswersService
from teachers_teammate.domain.data_location import (
    DataFlow,
    DataFlowStage,
    DataLocation,
    StageLocation,
)
from teachers_teammate.exceptions import ConfigFileNotWrittenError
from teachers_teammate.messages import config_file_not_written

from ..fakes.fake_sending_answers import FakeSendingAnswers


def _flow(service: str) -> DataFlow:
    """Return a run whose proofreading sends the text to *service*."""
    online = StageLocation(DataLocation.ONLINE, service)
    return DataFlow((DataFlowStage("correction", online, "text"),))


class _RefusingAnswers(FakeSendingAnswers):
    """A store whose file cannot be written."""

    def keep_fingerprints(self, fingerprints: Iterable[str]) -> None:
        raise ConfigFileNotWrittenError(config_file_not_written("sending_answers.json"))


@pytest.mark.criterion("Remember_Sending_Answers_For_Exactly_These_Settings")
def test_a_remembered_answer_is_kept_beside_the_others() -> None:
    """
    Given  one remembered answer
    When   another run's answer is remembered
    Then   the store keeps both
    """
    store = FakeSendingAnswers([_flow("Mistral").fingerprint])

    SendingAnswersService(store).remember(_flow("OpenAI"))

    assert store.fingerprints == {_flow("Mistral").fingerprint, _flow("OpenAI").fingerprint}


@pytest.mark.criterion("Remember_Sending_Answers_Listed_And_Asked_Again")
def test_keep_only_and_forget_all_take_answers_back() -> None:
    """
    Given  two remembered answers
    When   only one is kept, and then all are forgotten
    Then   the store holds that one, and then none
    """
    mistral, openai = _flow("Mistral").fingerprint, _flow("OpenAI").fingerprint
    store = FakeSendingAnswers([mistral, openai])
    answers = SendingAnswersService(store)

    answers.keep_only([openai])
    assert store.fingerprints == {openai}

    answers.forget_all()
    assert store.fingerprints == set()


def test_an_answer_that_cannot_be_kept_is_written_down_and_dropped(caplog) -> None:
    """
    Given  a store whose file cannot be written
    When   an answer is added
    Then   nothing raises, the add says it was not kept, and the log names the file as an
           expected failure, not a bug
    """
    answers = SendingAnswersService(_RefusingAnswers())

    with caplog.at_level(logging.WARNING):
        kept = answers.add([_flow("Mistral").fingerprint])

    assert not kept
    [record] = caplog.records
    assert record.levelname == "WARNING"
    assert "sending_answers.json" in record.getMessage()
