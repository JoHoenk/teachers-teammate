"""A local or school Ollama server, behind the model port.

The server is asked through the app's own HTTP client, so the window it enforces is the one the
request asked for and the figures of the answer are the server's own.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from ...application.ports import PortAnswer, StepRequest
from ...domain.context_budget import BASE_NUM_CTX, ContextBudget
from ...domain.request_figures import RequestFigures, fault_of
from ...domain.request_profile import proofreading_options
from ...exceptions import (
    OCRDeadlineError,
    OCRError,
    ResponseTruncatedError,
    RunStoppedError,
)
from ...messages import message_of
from ..ollama_request import ensure_prompt_fits
from .langchain_port import rejected_request

if TYPE_CHECKING:
    from ...messages import Message
    from ..ollama_client import OllamaClient
    from ..ollama_request import ChatStats

REVIEW_TIMEOUT_CAP = 600.0
"""Upper bound in seconds for a request whose answer is long, whatever the text length is."""


def _figures_of(
    req: StepRequest, stats: ChatStats, *, model: str, seconds: float
) -> RequestFigures:
    """Return what the server reported of *req*'s answer, and this computer's clock.

    The characters of the request are counted here, where the request is: they are what turns
    the server's tokens back into the length of a text a run sent.  *model* is the tag the request
    named, which is what a run files its speed samples under.
    """
    return stats.figures(model=model, prompt_chars=len(req.system) + len(req.user), seconds=seconds)


def _review_timeout(base_timeout: float, text: str) -> float:
    """Return the timeout of a request with a long answer: it needs longer than the OCR timeout.

    The cap bounds the growth with the text, never a timeout the user configured themselves.
    """
    return max(base_timeout, min(REVIEW_TIMEOUT_CAP, 60.0 + 0.05 * len(text)))


class OllamaPort:
    """A local or school Ollama server, asked through the native HTTP API."""

    def __init__(
        self,
        client: OllamaClient,
        model: str,
        *,
        timeout: float = 120.0,
        num_ctx: int = BASE_NUM_CTX,
    ) -> None:
        self._client = client
        self._model = model
        self._timeout = timeout
        self._num_ctx = num_ctx

    def window(self) -> ContextBudget:
        """Return the window this port asks Ollama for and checks every request against."""
        return ContextBudget(self._num_ctx)

    def ask_text(self, req: StepRequest) -> PortAnswer:
        """Send *req* as a plain chat request."""
        return self._send(req, schema=None)

    def ask_structured(self, req: StepRequest) -> PortAnswer:
        """Send *req* with its schema as Ollama's ``format``, which constrains the answer."""
        if req.schema is None:
            raise ValueError("a structured request needs a schema")
        return self._send(req, schema=req.schema.model_json_schema())

    def _send(self, req: StepRequest, *, schema: dict | None) -> PortAnswer:
        """Send *req* and return what came back, with the statistics of this request alone."""
        started = time.perf_counter()
        options = proofreading_options(req.temperature, self._num_ctx, dict(req.options))
        try:
            # A prompt that does not fit the window is refused here, before the statistics are
            # read: the server would drop its middle and still report a complete answer.
            ensure_prompt_fits(req.system, req.user, self._num_ctx, answer_tokens=req.answer_tokens)
            text, stats = self._client.chat_with_stats(
                self._model,
                req.user,
                options=options,
                think=req.think,
                timeout=self._timeout_of(req),
                format=schema,
                system=req.system,
                total_timeout=req.deadline,
            )
        except RunStoppedError:
            raise  # a stop is not a failed request: the caller leaves the stage
        except ResponseTruncatedError:
            return self._cut_off(started)
        except OCRDeadlineError as exc:
            # The request was still writing when its deadline came: a cut-off answer, and the
            # caller can tell from the cause that time, not the window, ended it.
            return self._cut_off(started, cause=message_of(exc))
        except OCRError as exc:
            # The client words its own failures; anything else it raises is a bug, which the
            # process's nets report rather than this port dressing it as a failed request.
            if schema is not None and rejected_request(exc):
                # An older server or a model that refuses ``format``: a plain answer may still
                # work, so this is an unusable answer, not an unreachable server.
                return PortAnswer(failure="invalid", cause=message_of(exc))
            return PortAnswer(
                failure="transport",
                cause=message_of(exc),
                figures=RequestFigures(
                    total_seconds=time.perf_counter() - started, fault=fault_of(exc)
                ),
            )
        if stats.truncated:
            # The window filled: what came back is the beginning of an answer and is not one, but
            # what the server reports of this request — how long it wrote, how many tokens it
            # took — is this request's own.
            return PortAnswer(
                failure="truncated",
                figures=_figures_of(
                    req, stats, model=self._model, seconds=time.perf_counter() - started
                ),
            )
        return PortAnswer(
            raw=text,
            figures=_figures_of(
                req, stats, model=self._model, seconds=time.perf_counter() - started
            ),
        )

    @staticmethod
    def _cut_off(started: float, *, cause: Message | None = None) -> PortAnswer:
        """Return the answer of a request the window or the deadline cut off: no answer at all.

        Half an answer is no answer, and what a partial one cost says nothing about the request:
        the figures of the request before it must not be read as this one's.  The seconds the
        server spent on it are the only number that is this request's own.  *cause* is the
        deadline's message, for a caller that tells the two apart.
        """
        return PortAnswer(
            failure="truncated",
            cause=cause,
            figures=RequestFigures(total_seconds=time.perf_counter() - started),
        )

    def _timeout_of(self, req: StepRequest) -> float:
        """Return the timeout of *req*: a long answer needs longer than the OCR timeout.

        A request that names its own wait keeps it: an evaluation tool asks with the wait it
        measured against, which a text's length must not move.
        """
        if req.timeout is not None:
            return req.timeout
        if req.answer_factor <= 0:
            return self._timeout
        return _review_timeout(self._timeout, req.user)
