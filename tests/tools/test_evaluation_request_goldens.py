"""The requests each evaluation setup sends, as they were recorded.

An evaluation run measures a model on the requests the app sends, so a change to those requests
changes what a saved run measured.  :mod:`._request_goldens` holds every request body: the
messages, the answer shape, and the options.  They were recorded before the tools moved onto the
Engine API and must not change while they do.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from teachers_teammate.domain.formatted_text import TextFormat
from teachers_teammate.domain.request_profile import DEFAULT_REQUEST_PROFILE
from teachers_teammate.infrastructure.ollama_client import OllamaClient
from teachers_teammate.infrastructure.ollama_request import ChatStats
from teachers_teammate.tool_composition import tool_engines
from tools.evaluation.core.modes import ALL_STEPS, Exchange, Step
from tools.evaluation.run.app_corrector import ENGINE_EXCHANGES, proofreader_factory

from ._request_goldens import GOLDENS, SHAPES, digest_of

#: A short plain text with one mistake, as a teacher's file reads.
PLAIN = "Anna Weber hat ein grosse Hund. Er ist nett."
#: The same text as Markdown, whose notation is shielded before the request.
MARKDOWN = "# Bericht\n\nAnna Weber hat ein grosse Hund.\n\nEr ist nett.\n"
#: A text long enough that the app's window carries it in more than one request.
LONG = " ".join(["Anna Weber hat ein grosse Hund."] * 600)

FIXTURES: dict[str, tuple[str, TextFormat]] = {
    "plain": (PLAIN, "plain"),
    "markdown": (MARKDOWN, "markdown"),
    "long": (LONG, "plain"),
}

SETUPS: tuple[tuple[Exchange, tuple[Step, ...]], ...] = (
    (Exchange.TEXT_FIRST, ALL_STEPS),
    (Exchange.TEXT_FIRST, (Step.CORRECT,)),
    (Exchange.ONE_REQUEST_REVIEW, ALL_STEPS),
    (Exchange.ONE_REQUEST_TEXT, (Step.CORRECT,)),
)


def _answer(prompt: str, fmt: Any) -> str:
    """Return the answer the recorded run's model gives a request."""
    if isinstance(fmt, dict) and "unclear" in fmt.get("properties", {}):
        return '{"unclear": []}'
    if isinstance(fmt, dict):
        return '{"edits": []}'
    # A text request: the model returns the text it was sent, unchanged.
    marker = "Text:\n\n"
    return prompt.split(marker, 1)[1] if marker in prompt else prompt


class _RecordingClient(OllamaClient):
    """An Ollama client that answers by itself and keeps every request it was given."""

    def __init__(self) -> None:
        super().__init__("http://recorded.invalid")
        self.requests: list[dict[str, Any]] = []

    def chat_with_stats(  # noqa: PLR0913  # the keyword shape of the client it replaces
        self,
        model: str,
        prompt: str,
        *,
        images: list[str] | None = None,
        options: dict | None = None,
        think: bool | str | None = False,
        timeout: float = 120.0,
        format: dict | str | None = None,
        system: str = "",
        total_timeout: float | None = None,
    ) -> tuple[str, ChatStats]:
        """Keep the request and answer it, in the shape the request asks for."""
        self.requests.append(
            {
                "model": model,
                "system": system,
                "prompt": prompt,
                "format": json.dumps(format, ensure_ascii=False, sort_keys=True)
                if isinstance(format, dict)
                else format,
                "options": options,
                "think": think,
            }
        )
        return _answer(prompt, format), _stats()


def _stats() -> ChatStats:
    """Return the statistics of a short answer, so a sample is not what a golden holds."""
    return ChatStats(
        eval_count=1,
        eval_duration=1,
        prompt_eval_count=1,
        prompt_eval_duration=1,
        load_duration=0,
        total_duration=1,
    )


def _requests_of(
    exchange: Exchange, steps: tuple[Step, ...], text: str, text_format: TextFormat
) -> list[dict[str, Any]]:
    """Return the requests one setup sends for one text, through the app's engines."""
    client = _RecordingClient()
    engines = tool_engines(client.base_url, exchanges=ENGINE_EXCHANGES, client=client, timeout=30.0)
    corrector = proofreader_factory(
        engines,
        exchange=exchange,
        steps=steps,
        profile=DEFAULT_REQUEST_PROFILE,
    )("gemma4:e4b", 0.2)
    outcome = corrector.correct(text, "German", text_format=text_format)
    assert not outcome.failed, outcome.warning
    return client.requests


@pytest.mark.parametrize(("name", "fixture"), FIXTURES.items(), ids=list(FIXTURES))
@pytest.mark.parametrize(
    ("exchange", "steps"),
    SETUPS,
    ids=[f"{exchange.value}-{len(steps)}" for exchange, steps in SETUPS],
)
def test_every_setup_sends_the_requests_the_goldens_hold(
    name: str, fixture: tuple[str, TextFormat], exchange: Exchange, steps: tuple[Step, ...]
) -> None:
    """
    Given  one fixture text and one setup of the evaluation tools
    When   the setup's corrector proofreads the text
    Then   the request bodies are the ones recorded for that text and setup, byte for byte
    """
    text, text_format = fixture
    key = f"{exchange.value}-{len(steps)}-{name}"

    sent = _requests_of(exchange, steps, text, text_format)

    assert [digest_of(body) for body in sent] == list(GOLDENS[key])
    assert [_shape_of(body) for body in sent] == list(SHAPES[key])


def _shape_of(body: dict[str, Any]) -> tuple[Any, ...]:
    """Return the readable part of one request body: model, thinking, options, shape, lengths."""
    return (
        body["model"],
        body["think"],
        body["options"],
        "structured" if body["format"] else None,
        len(body["system"]),
        len(body["prompt"]),
    )
