"""What an Ollama request carries, and what the server reports about the answer."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from ..domain.context_budget import ContextBudget, answers_with_the_same_text
from ..domain.request_figures import RequestFigures
from ..exceptions import OCRError, ResponseTruncatedError

NANOSECONDS = 1e9
"""What one second is in the durations the server reports: it counts nanoseconds."""


def ensure_prompt_fits(
    system: str,
    prompt: str,
    num_ctx: int,
    *,
    answer_tokens: int | None = None,
) -> None:
    """Raise :exc:`~teachers_teammate.exceptions.ResponseTruncatedError` if a request is too long.

    Ollama silently drops the middle of a prompt that is longer than ``num_ctx`` and still reports
    ``done_reason="stop"``, so a prompt overflow cannot be seen in the answer.  (A *long answer*
    can: it ends with ``done_reason="length"``.)  The client library cannot send
    ``truncate=false`` either, so the size is checked here, by estimate, before the request goes
    out.  The rule itself lives in :class:`~teachers_teammate.domain.context_budget.ContextBudget`.

    Args:
        answer_tokens: Tokens reserved for the answer.  ``None`` — the answer repeats (part of)
            the text it was given, so the request may take at most half of the window.
    """
    budget = ContextBudget(num_ctx)
    allowance = answers_with_the_same_text(num_ctx) if answer_tokens is None else answer_tokens
    if not budget.request_fits(len(system) + len(prompt), answer_tokens=allowance):
        raise ResponseTruncatedError()


def rejects_think(exc: OCRError) -> bool:
    """Return whether *exc* is Ollama refusing the ``think`` flag (a 400 that names it)."""
    return exc.status_code == 400 and "think" in str(exc).lower()


def _chat_messages(prompt: str, images: list[str] | None, system: str) -> list[dict]:
    """Return the messages of a chat: the system message when there is one, then the user's."""
    message: dict = {"role": "user", "content": prompt}
    if images:
        message["images"] = images
    return [{"role": "system", "content": system}, message] if system else [message]


def chat_request(
    model: str,
    prompt: str,
    *,
    images: list[str] | None,
    options: dict | None,
    response_format: dict | str | None,
    system: str,
) -> dict:
    """Return the body of one chat request, in the shape the Ollama client takes."""
    request: dict = {
        "model": model,
        "messages": _chat_messages(prompt, images, system),
        "options": options,
    }
    if response_format is not None:
        request["format"] = response_format
    return request


def open_chat_stream(client: Any, request: dict, think: bool | str | None) -> Iterator:
    """Open a streaming chat for *request*; ``think=None`` leaves the argument out."""
    kwargs: dict = {**request, "stream": True}
    if think is not None:
        kwargs["think"] = think
    return client.chat(**kwargs)


@dataclass(frozen=True)
class ChatStats:
    """What Ollama reported about the answer it just finished (defaults when it said nothing).

    Kept so a caller can tell a complete answer from one the context window cut off, and so
    the token counts of a real run are visible in the log and in the model check.
    """

    done_reason: str = ""
    """``"stop"`` for a complete answer, ``"length"`` when the context window was full."""
    prompt_eval_count: int = 0
    """Tokens of the request (system instructions, answer format and text)."""
    eval_count: int = 0
    """Tokens of the answer."""
    total_duration: int = 0
    """Nanoseconds the server spent on the whole request (loading the model included)."""
    load_duration: int = 0
    """Nanoseconds spent loading the model; near zero when it was already in memory."""
    prompt_eval_duration: int = 0
    """Nanoseconds spent reading the request."""
    eval_duration: int = 0
    """Nanoseconds spent writing the answer: ``eval_count`` tokens over this is the speed."""
    waited: bool = False
    """The request waited behind another model of the server, so ``load_duration`` counts that
    wait as well and is no measurement of loading."""

    @property
    def truncated(self) -> bool:
        """Whether the model stopped because it ran out of context, not because it was done."""
        return self.done_reason == "length"

    def figures(
        self, *, model: str, prompt_chars: int = 0, seconds: float | None = None
    ) -> RequestFigures:
        """Return what this answer cost, as a request port reports it.

        The server's own durations are kept apart — reading the request, writing the answer,
        loading the model — because each measures something different.  *model* is the tag the
        request was sent to.  *seconds* is what the whole request took on this computer, the wait
        for the server included; ``None`` takes the server's own total, which is what a caller
        without a clock has.  *prompt_chars* is the size of the request that was sent, in
        characters: tokens over it is one token's worth of text.
        """
        return RequestFigures(
            model=model,
            waited=self.waited,
            done_reason=self.done_reason,
            prompt_tokens=self.prompt_eval_count,
            answer_tokens=self.eval_count,
            prompt_chars=prompt_chars,
            prompt_seconds=self.prompt_eval_duration / NANOSECONDS,
            answer_seconds=self.eval_duration / NANOSECONDS,
            load_seconds=self.load_duration / NANOSECONDS,
            total_seconds=self.total_duration / NANOSECONDS if seconds is None else seconds,
        )


def chunk_stats(chunk: object) -> ChatStats:
    """Return the statistics of one stream chunk (empty ones for a chunk that reports none)."""
    done_reason = getattr(chunk, "done_reason", "")

    def count(name: str) -> int:
        value = getattr(chunk, name, 0)
        return value if isinstance(value, int) else 0

    return ChatStats(
        done_reason=done_reason if isinstance(done_reason, str) else "",
        prompt_eval_count=count("prompt_eval_count"),
        eval_count=count("eval_count"),
        total_duration=count("total_duration"),
        load_duration=count("load_duration"),
        prompt_eval_duration=count("prompt_eval_duration"),
        eval_duration=count("eval_duration"),
    )
