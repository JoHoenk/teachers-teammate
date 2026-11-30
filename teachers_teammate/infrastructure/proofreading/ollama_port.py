"""A local or school Ollama server, behind the model port.

The server is asked through the app's own HTTP client, so the window it enforces is the one the
request asked for and the figures of the answer are the server's own.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from ...domain.context_budget import BASE_NUM_CTX, ContextBudget
from ...exceptions import TRUNCATED_MESSAGE, ResponseTruncatedError, RunStoppedError
from ..ollama_request import ensure_prompt_fits, proofreading_options
from .langchain_port import rejected_request
from .port import PortAnswer, StepRequest

if TYPE_CHECKING:
    from ..ollama_client import OllamaClient

REVIEW_TIMEOUT_CAP = 600.0
"""Upper bound in seconds for a request whose answer is long, whatever the text length is."""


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
            )
        except RunStoppedError:
            raise  # a stop is not a failed request: the caller leaves the stage
        except ResponseTruncatedError:
            return self._cut_off(started)
        except Exception as exc:  # noqa: BLE001  # the client may raise any transport error
            if schema is not None and rejected_request(exc):
                # An older server or a model that refuses ``format``: a plain answer may still
                # work, so this is an unusable answer, not an unreachable server.
                return PortAnswer(failure="invalid", error=req.failed(exc))
            return PortAnswer(failure="transport", error=req.failed(exc))
        if stats.truncated:
            return self._cut_off(started)
        return PortAnswer(
            raw=text,
            prompt_tokens=stats.prompt_eval_count,
            answer_tokens=stats.eval_count,
            seconds=time.perf_counter() - started,
        )

    @staticmethod
    def _cut_off(started: float) -> PortAnswer:
        """Return the answer of a request the window cut off, with no figures of its own.

        Half an answer is no answer, and what a partial one cost says nothing about the request:
        the figures of the request before it must not be read as this one's.
        """
        return PortAnswer(
            failure="truncated",
            error=TRUNCATED_MESSAGE,
            seconds=time.perf_counter() - started,
        )

    def _timeout_of(self, req: StepRequest) -> float:
        """Return the timeout of *req*: a long answer needs longer than the OCR timeout."""
        if req.answer_factor <= 0:
            return self._timeout
        return _review_timeout(self._timeout, req.user)
