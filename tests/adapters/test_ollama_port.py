"""Unit tests of the Ollama port: what a request cost, and how it ended."""

from __future__ import annotations

import threading

import pytest

from teachers_teammate.exceptions import TRUNCATED_MESSAGE, RunStoppedError
from teachers_teammate.infrastructure.ollama_client import OllamaClient
from teachers_teammate.infrastructure.proofreading.ollama_port import OllamaPort
from teachers_teammate.application.ports import StepRequest
from tests.fakes.fake_ollama import (
    CHAT_ANSWER,
    UNREACHABLE_URL,
    ChatReport,
    FakeOllama,
)


def _request() -> StepRequest:
    """Return one plain-text request of the proofreading exchange."""
    return StepRequest(step="correct", system="Correct the text.", user="Ich habe ein Hund.")


def test_a_cut_off_answer_reports_its_own_figures_and_no_text() -> None:
    """
    Given  a server that answered one request whole and then cut the next answer off at its
           output limit, reporting what it wrote
    When   the port sends both
    Then   each answer carries the figures of its own request and the cut-off one no text, so a
           partial answer is never measured with the numbers of an earlier request
    """
    with FakeOllama() as fake:
        fake.install("m:1b")
        fake.report(ChatReport(prompt_eval_count=810, eval_count=92))
        port = OllamaPort(OllamaClient(fake.url), "m:1b")
        whole = port.ask_text(_request())

        fake.report(ChatReport(done_reason="length", prompt_eval_count=4000, eval_count=7))
        cut_off = port.ask_text(_request())

    assert (whole.raw, whole.failure) == (CHAT_ANSWER, "")
    assert (whole.figures.prompt_tokens, whole.figures.answer_tokens) == (810, 92)
    assert cut_off.raw == ""
    assert cut_off.failure == "truncated"
    assert cut_off.error == TRUNCATED_MESSAGE
    assert (cut_off.figures.prompt_tokens, cut_off.figures.answer_tokens) == (4000, 7)


def test_a_request_too_long_for_the_window_carries_no_figures() -> None:
    """
    Given  a server that answered one request whole, and a next request too long for the window
    When   the port sends both
    Then   the long one is refused before it is sent and carries no figures, so it is never
           measured with the numbers of the request before it
    """
    with FakeOllama() as fake:
        fake.install("m:1b")
        fake.report(ChatReport(prompt_eval_count=810, eval_count=92))
        port = OllamaPort(OllamaClient(fake.url), "m:1b")
        whole = port.ask_text(_request())

        too_long = port.ask_text(
            StepRequest(step="correct", system="Correct the text.", user="Hund " * 100_000)
        )

    assert (whole.figures.prompt_tokens, whole.figures.answer_tokens) == (810, 92)
    assert too_long.failure == "truncated"
    assert too_long.error == TRUNCATED_MESSAGE
    assert (too_long.figures.prompt_tokens, too_long.figures.answer_tokens) == (None, None)


def test_a_stopped_request_is_not_a_failed_one() -> None:
    """
    Given  a client whose "Stop now" event is set
    When   the port sends a request
    Then   RunStoppedError leaves the port as it is, because a stop never becomes a failure of
           the model
    """
    stop = threading.Event()
    stop.set()
    with FakeOllama() as fake:
        fake.install("m:1b")
        port = OllamaPort(OllamaClient(fake.url, cancel_event=stop), "m:1b")

        with pytest.raises(RunStoppedError):
            port.ask_text(_request())


def test_a_finished_answer_carries_the_figures_of_its_request() -> None:
    """
    Given  a server that reports why it stopped, its counts, its durations and its load time
    When   the port sends a request
    Then   the answer carries them all in seconds, apart from the number other requests read as
           this one's
    """
    with FakeOllama() as fake:
        fake.install("m:1b")
        fake.report(ChatReport(prompt_eval_count=810, eval_count=92))
        port = OllamaPort(OllamaClient(fake.url), "m:1b")

        whole = port.ask_text(_request())

    assert (
        whole.figures.done_reason,
        whole.figures.prompt_tokens,
        whole.figures.answer_tokens,
    ) == ("stop", 810, 92)
    assert (
        whole.figures.prompt_seconds,
        whole.figures.answer_seconds,
        whole.figures.load_seconds,
    ) == (0.3, 0.2, 1.5)
    assert whole.figures.total_seconds > 0.0


def test_a_request_that_never_reaches_the_server_carries_the_message_not_a_sentence() -> None:
    """
    Given  a server that is not listening
    When   the port sends a request
    Then   the answer fails as transport with the message the error was raised with, and no
           sentence of its own: the step that sent the request words the failure
    """
    port = OllamaPort(OllamaClient(UNREACHABLE_URL), "m:1b")

    answer_ = port.ask_text(_request())

    assert answer_.failure == "transport"
    assert answer_.cause is not None
    assert answer_.error == ""
    assert str(answer_.cause) != ""
