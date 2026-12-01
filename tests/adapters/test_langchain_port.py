"""Unit tests for the LangChain port: the helpers that ask a provider, and their failures."""

from __future__ import annotations

from types import SimpleNamespace

from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
import pytest

from teachers_teammate.application.ports import StepRequest
from teachers_teammate.infrastructure.proofreading.langchain_port import (
    LangChainPort,
    answer_was_cut_off,
    invoke_langchain_structured,
    rejected_request,
)


class _HttpxStyleError(Exception):
    """An error that, like ``httpx.HTTPStatusError``, keeps its status only on ``response``."""

    def __init__(self, status: int) -> None:
        super().__init__(f"Error response {status}")
        self.response = SimpleNamespace(status_code=status)


class _SdkStyleError(Exception):
    """An error that, like the OpenAI SDK's, carries ``status_code`` itself."""

    def __init__(self, status: int) -> None:
        super().__init__(f"status {status}")
        self.status_code = status


class _UnbindableModel:
    """A chat model that cannot bind a schema at all."""

    def with_structured_output(self, _schema: object, **_kwargs: object) -> None:
        raise NotImplementedError("this provider has no structured output")


class _FailingModel:
    """A chat model whose bound structured chain raises *error* when it is asked."""

    def __init__(self, error: Exception) -> None:
        self._error = error

    def with_structured_output(self, schema: object, **_kwargs: object) -> RunnableLambda:
        def ask(_prompt: object) -> object:
            raise self._error

        return RunnableLambda(ask)


@pytest.mark.parametrize("error_type", [_HttpxStyleError, _SdkStyleError])
@pytest.mark.parametrize(
    ("status", "rejected"),
    [(400, True), (422, True), (401, False), (404, False), (429, False), (500, False)],
)
def test_rejected_request_reads_the_status_wherever_the_sdk_keeps_it(
    error_type: type[Exception], status: int, rejected: bool
) -> None:
    """
    Given  an error whose HTTP status sits on the error itself or only on its response
    When   rejected_request() judges it
    Then   only 400 and 422 count as the provider rejecting the request
    """
    assert rejected_request(error_type(status)) is rejected


def test_rejected_request_ignores_an_error_without_a_status() -> None:
    """
    Given  a network error and an error whose response has no integer status
    When   rejected_request() judges them
    Then   neither is a rejected request
    """
    assert rejected_request(ConnectionError("down")) is False
    error = Exception("odd")
    error.response = SimpleNamespace(status_code="422")
    assert rejected_request(error) is False


@pytest.mark.parametrize(
    ("status", "failure"),
    [(422, "invalid"), (400, "invalid"), (401, "transport"), (500, "transport")],
)
def test_a_rejected_structured_request_is_invalid_not_a_transport_failure(
    status: int, failure: str
) -> None:
    """
    Given  a model that takes a schema when it is bound but answers it with an httpx-style
           HTTP error (Mistral raises its status only on ``response``)
    When   invoke_langchain_structured() sends the request
    Then   a 400 or 422 is an unusable answer, so the caller may fall back to a plain answer,
           and any other status stays a transport failure; both carry the error's message and
           no sentence: the step that sent the request words it
    """
    result = invoke_langchain_structured(
        _FailingModel(_HttpxStyleError(status)),  # ty: ignore[invalid-argument-type]
        system="s",
        human="{text}",
        variables={"text": "t"},
        schema=dict,
    )

    assert result.failure == failure
    assert result.parsed is None
    assert result.error == ""
    assert result.cause is not None


def test_a_model_that_cannot_bind_a_schema_answers_nothing_usable() -> None:
    """
    Given  a provider whose structured output is not implemented at all
    When   invoke_langchain_structured() asks it for a schema-bound answer
    Then   the failure is "invalid", the one word for an answer that cannot be used, so the
           caller falls back to a plain answer instead of meeting a transport error
    """
    result = invoke_langchain_structured(
        _UnbindableModel(),  # ty: ignore[invalid-argument-type]
        system="s",
        human="{text}",
        variables={"text": "t"},
        schema=dict,
    )

    assert result.failure == "invalid"
    assert result.parsed is None


# ── A cut-off answer ───────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("metadata", "cut_off"),
    [
        ({"finish_reason": "length"}, True),
        ({"stop_reason": "max_tokens"}, True),
        ({"finish_reason": "MAX_TOKENS"}, True),
        ({"finish_reason": "stop"}, False),
        ({"stop_reason": "end_turn"}, False),
        ({"model_name": "gpt-4o"}, False),
        ({}, False),
    ],
)
def test_a_cut_off_answer_is_read_from_the_providers_finish_reason(
    metadata: dict[str, str], cut_off: bool
) -> None:
    """
    Given  a message whose provider metadata names how its answer ended
    When   answer_was_cut_off() reads it
    Then   it is cut off exactly for the three names of a stopped-at-the-limit answer, and a
           provider that says nothing counts as complete
    """
    assert answer_was_cut_off(SimpleNamespace(response_metadata=metadata)) is cut_off


def test_an_answer_without_provider_metadata_counts_as_complete() -> None:
    """
    Given  a message that carries no response metadata at all
    When   answer_was_cut_off() reads it
    Then   the answer counts as complete, because there is nothing that says otherwise
    """
    assert answer_was_cut_off(SimpleNamespace(content="half")) is False


class _AnsweringModel:
    """A chat model whose bound structured chain answers with *answer*."""

    def __init__(self, answer: object) -> None:
        self._answer = answer

    def with_structured_output(self, schema: object, **_kwargs: object) -> RunnableLambda:
        return RunnableLambda(lambda _prompt: self._answer)


def test_a_cut_off_structured_answer_is_truncated_not_invalid() -> None:
    """
    Given  an online model whose structured answer stopped at the output limit and did not parse
    When   invoke_langchain_structured() reads it
    Then   the failure is "truncated", which no repair request can mend, and not "invalid"
    """
    raw = SimpleNamespace(content='{"text": "half', response_metadata={"finish_reason": "length"})
    model = _AnsweringModel({"raw": raw, "parsed": None, "parsing_error": ValueError("bad")})

    result = invoke_langchain_structured(
        model,  # ty: ignore[invalid-argument-type]
        system="s",
        human="{text}",
        variables={"text": "t"},
        schema=dict,
    )

    assert result.failure == "truncated"
    assert result.parsed is None


def test_a_finished_answer_carries_the_figures_the_provider_reports() -> None:
    """
    Given  a provider that says how many tokens it read and wrote
    When   the port sends a plain request
    Then   the answer carries them, and the seconds this computer measured the wait in
    """
    port = LangChainPort(
        FakeMessagesListChatModel(
            responses=[
                AIMessage(
                    content="ok",
                    usage_metadata={"input_tokens": 12, "output_tokens": 3, "total_tokens": 15},
                )
            ]
        )
    )

    answer_ = port.ask_text(StepRequest(step="correct", system="s", user="u"))

    assert (answer_.figures.prompt_tokens, answer_.figures.answer_tokens) == (12, 3)
    assert answer_.figures.total_seconds > 0.0
