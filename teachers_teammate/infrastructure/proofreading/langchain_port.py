"""Any LangChain chat model, behind the model port.

The helpers here are the one place a proofreading step or a content review reaches a provider:
they build the ``(system, human)`` chat prompt, ask it, and say how the request ended — the
answer, or the failure the port reports.  A provider imports nothing of the app; the model
arrives as :class:`~langchain_core.language_models.BaseChatModel`.

A cut-off answer is read in one place for every provider (:func:`answer_was_cut_off`): the fact
is reported in the response metadata, under one of three names, and an answer whose metadata
says nothing counts as whole.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import time
from typing import TYPE_CHECKING, Any, cast

from ...application.ports import PortAnswer, StepRequest
from ...domain.proofreading.result import FailureKind
from ...domain.request_figures import RequestFigures
from ...exceptions import TRUNCATED_MESSAGE
from ...messages import message_of
from ...texts.review import ANSWER_NOT_STRUCTURED

if TYPE_CHECKING:
    from langchain_core.language_models import BaseChatModel

    from ...messages import Message


@dataclass(frozen=True)
class InvokeAnswer:
    """What one request to a model returned: the text, and how it ended."""

    text: str = ""
    cause: Message | None = None
    """Why the request did not answer as asked; ``None`` when it did."""
    truncated: bool = False
    """Whether the output limit cut the answer off: its end is missing, so it must not replace
    the text it was asked about."""
    figures: RequestFigures = field(default_factory=RequestFigures)
    """What the request cost: the provider's own token counts, and this computer's clock."""


@dataclass(frozen=True)
class StructuredResult[T]:
    """Outcome of one schema-bound request."""

    parsed: T | None = None
    """The validated answer; ``None`` on any failure."""
    raw: str = ""
    """What the model said, for the repair request (empty when it said nothing usable)."""
    error: str = ""
    """For ``invalid``, the reason to quote back to the model; for ``truncated``, why the answer
    is unusable."""
    failure: FailureKind = ""
    cause: Message | None = None
    """Why a ``transport`` request never got an answer; the caller words it."""
    figures: RequestFigures = field(default_factory=RequestFigures)
    """What the request cost: the provider's own token counts, and this computer's clock."""


#: The finish reasons that say the provider stopped at its output limit rather than because it
#: was done.
_CUT_OFF_REASONS = frozenset({"length", "max_tokens", "MAX_TOKENS"})


def answer_was_cut_off(message: object) -> bool:
    """Return whether the output limit cut *message* off.

    Each provider names the same fact in its own field and its own word: OpenAI and Mistral
    ``finish_reason == "length"``, Anthropic ``stop_reason == "max_tokens"``, Gemini
    ``finish_reason == "MAX_TOKENS"``.  Metadata that says nothing counts as a whole answer, so
    a provider the app cannot read is never reported as cut off.
    """
    metadata = getattr(message, "response_metadata", None) or {}
    if not isinstance(metadata, dict):
        return False
    reasons = (metadata.get("finish_reason"), metadata.get("stop_reason"))
    return any(str(reason) in _CUT_OFF_REASONS for reason in reasons if reason)


def _message_text(message: object) -> str:
    """Return the text of a LangChain message; the arguments of its tool calls if it has none."""
    content = getattr(message, "content", message)
    if isinstance(content, list):  # providers such as Anthropic answer with content blocks
        content = "".join(
            str(cast("dict[str, Any]", part).get("text", ""))
            if isinstance(part, dict)
            else str(part)
            for part in content
        )
    text = str(content or "")
    if text.strip():
        return text
    calls = getattr(message, "tool_calls", None) or []
    return json.dumps([call.get("args", {}) for call in calls]) if calls else ""


#: HTTP statuses of a request the provider understood but will not serve in this shape.
_REJECTED_STATUSES = frozenset({400, 422})


def rejected_request(exc: BaseException) -> bool:
    """Return whether *exc* is the provider rejecting the request itself (HTTP 400 / 422).

    Network failures, timeouts, authentication and rate limits carry other statuses (or none)
    and stay transport errors; the provider SDKs expose the status as ``status_code`` or
    ``code``, and an ``httpx`` error (Mistral) only on its ``response``.
    """
    status = (
        getattr(exc, "status_code", None)
        or getattr(exc, "code", None)
        or getattr(getattr(exc, "response", None), "status_code", None)
    )
    return isinstance(status, int) and status in _REJECTED_STATUSES


def _timed(started: float) -> RequestFigures:
    """Return the figures of a request that carried no answer: the seconds it took, nothing else."""
    return RequestFigures(total_seconds=time.perf_counter() - started)


def _count(value: object) -> int | None:
    """Return *value* when the provider reported a token count, else ``None``."""
    return value if isinstance(value, int) else None


def _figures_of(message: object, *, started: float) -> RequestFigures:
    """Return what one answer cost: the provider's token counts, and this computer's clock.

    A provider that reports its usage names the counts ``input_tokens`` and ``output_tokens``; one
    that reports nothing leaves them as ``None`` rather than as zeroes that look measured.
    """
    usage = getattr(message, "usage_metadata", None)
    counts = usage if isinstance(usage, dict) else {}
    return RequestFigures(
        prompt_tokens=_count(counts.get("input_tokens")),
        answer_tokens=_count(counts.get("output_tokens")),
        total_seconds=time.perf_counter() - started,
    )


def invoke_langchain_chain(
    llm: BaseChatModel,
    *,
    system: str,
    human: str,
    variables: dict[str, str],
    fallback: str,
) -> InvokeAnswer:
    """Build a ``(system, human)`` chain and invoke it.

    The message the provider returned is kept instead of being parsed to its text: the finish
    reason lives in the message, and a parser drops it.  On any provider error, returns
    *fallback* and the error's message, which the caller words.
    """
    from langchain_core.prompts import ChatPromptTemplate  # noqa: PLC0415

    template = ChatPromptTemplate.from_messages([("system", system), ("human", human)])
    started = time.perf_counter()
    try:
        message = (template | llm).invoke(variables)
    except Exception as exc:  # noqa: BLE001  # LangChain raises provider-specific errors; degrade with a warning
        return InvokeAnswer(fallback, cause=message_of(exc), figures=_timed(started))
    return InvokeAnswer(
        _message_text(message),
        truncated=answer_was_cut_off(message),
        figures=_figures_of(message, started=started),
    )


def invoke_langchain_structured[T](
    llm: BaseChatModel,
    *,
    system: str,
    human: str,
    variables: dict[str, str],
    schema: type[T],
    strict: bool = False,
) -> StructuredResult[T]:
    """Invoke *llm* constrained to *schema*.

    ``include_raw=True`` makes the integration return ``{"raw", "parsed", "parsing_error"}``
    instead of raising, so a bad answer arrives here as ``parsed=None`` together with its raw
    text -- which is what the repair retry needs to quote back to the model.  A provider that
    cannot bind a schema at all, like one that refuses the schema it bound, answers nothing
    usable and is reported as ``invalid``: the caller falls back to a plain answer either way.
    A request that never reached the provider carries the error's message, which the caller
    words.
    """
    from langchain_core.prompts import ChatPromptTemplate  # noqa: PLC0415

    try:
        if strict:
            structured = llm.with_structured_output(
                schema, method="json_schema", strict=True, include_raw=True
            )
        else:
            structured = llm.with_structured_output(schema, include_raw=True)
    except Exception as exc:  # noqa: BLE001  # NotImplementedError, TypeError, ValueError, ... all mean "cannot bind a schema"
        return StructuredResult(failure="invalid", cause=message_of(exc))
    template = ChatPromptTemplate.from_messages([("system", system), ("human", human)])
    started = time.perf_counter()
    try:
        answer = (template | structured).invoke(variables)
    except Exception as exc:  # noqa: BLE001  # LangChain raises provider-specific errors; degrade with a warning
        if rejected_request(exc):
            # The provider took the schema when it was bound but refuses it when it is sent
            # (e.g. OpenAI's json_schema on gpt-3.5-turbo): a plain answer may still work.
            return StructuredResult(failure="invalid", cause=message_of(exc))
        return StructuredResult(failure="transport", cause=message_of(exc), figures=_timed(started))
    raw = answer.get("raw") if isinstance(answer, dict) else answer
    figures = _figures_of(raw, started=started)
    if answer_was_cut_off(raw):
        return StructuredResult(error=TRUNCATED_MESSAGE, failure="truncated", figures=figures)
    parsed = answer.get("parsed") if isinstance(answer, dict) else answer
    if parsed is None:
        error = answer.get("parsing_error") if isinstance(answer, dict) else None
        return StructuredResult(
            raw=_message_text(raw),
            error=str(error or ANSWER_NOT_STRUCTURED),
            failure="invalid",
            figures=figures,
        )
    return StructuredResult(parsed=cast("T", parsed), raw=_message_text(raw), figures=figures)


def _escape_braces(text: str) -> str:
    """Escape every brace so *text* is safe inside a LangChain prompt template."""
    return text.replace("{", "{{").replace("}", "}}")


_TEXT_VARIABLE = "{text}"
"""The message of a LangChain request, with the text as a template variable.

A template variable is filled in after the template is parsed, so braces in the text are not
read as template syntax and need no escaping.
"""


class LangChainPort:
    """Any LangChain chat model, asked through its own structured-output support."""

    def __init__(self, llm: BaseChatModel, *, strict: bool = False) -> None:
        self._llm = llm
        self._strict = strict

    def window(self) -> None:
        """Return ``None``: the provider manages the window of its own requests."""
        return None

    def ask_text(self, req: StepRequest) -> PortAnswer:
        """Send *req* as a plain chat request.

        An answer the provider cut off at its output limit is reported as ``truncated``, as the
        Ollama port does: it repeats the text it was asked about, so half of it must not replace
        the whole.
        """
        answer = invoke_langchain_chain(
            self._llm,
            system=_escape_braces(req.system),
            human=_TEXT_VARIABLE,
            variables={"text": req.user},
            fallback="",
        )
        if answer.truncated:
            return PortAnswer(failure="truncated", error=TRUNCATED_MESSAGE, figures=answer.figures)
        if answer.cause is not None:
            return PortAnswer(failure="transport", cause=answer.cause, figures=answer.figures)
        return PortAnswer(raw=answer.text, figures=answer.figures)

    def ask_structured(self, req: StepRequest) -> PortAnswer:
        """Send *req* constrained to its schema, through the provider's own mechanism."""
        if req.schema is None:
            raise ValueError("a structured request needs a schema")
        result = invoke_langchain_structured(
            self._llm,
            system=_escape_braces(req.system),
            human=_TEXT_VARIABLE,
            variables={"text": req.user},
            schema=req.schema,
            strict=self._strict,
        )
        return PortAnswer(
            raw=result.raw,
            parsed=result.parsed,
            failure=result.failure,
            cause=result.cause,
            error=result.error,
            figures=result.figures,
        )
