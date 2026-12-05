"""What one request to a model cost, as the server reported it.

Every answer a model port returns carries them.  A step's report reads the token counts and the
seconds; a run's speed samples are these figures of the requests its steps sent.  A request that
says nothing fills the fields with ``None`` rather than with zeroes that look measured.

Rates are not here: a speed is ``tokens / seconds``, computed where it is needed, so a reader that
wants one does not have to guess which figures it may divide.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from ..exceptions import OCRDeadlineError, OCRTimeoutError, OllamaUnreachableError

RequestFault = Literal["", "timeout", "unreachable", "error"]
"""Why no answer came back: it was not in time, the server could not be used, or the request
failed otherwise; ``""`` when one came back, or the connection does not say."""


def fault_of(error: BaseException | None) -> RequestFault:
    """Return why the request that raised *error* got no answer; ``""`` without an error."""
    if error is None:
        return ""
    if isinstance(error, (OCRTimeoutError, OCRDeadlineError)):
        return "timeout"
    if isinstance(error, OllamaUnreachableError):
        return "unreachable"
    return "error"


@dataclass(frozen=True)
class RequestFigures:
    """One request's numbers: how it ended, what it read and wrote, and how long each part took."""

    model: str = ""
    """The model the request was sent to, as the server knows it: ``""`` when the adapter does not
    name one, which is what an online provider's figures say — a sample of this computer is only
    ever the figures of a request to a server it can reach itself."""
    waited: bool = False
    """The request waited behind another model of the server, so ``load_seconds`` counts that wait
    as well and is no measurement of loading."""
    done_reason: str = ""
    """Why the model stopped: ``"stop"`` for a complete answer, ``"length"`` when it ran out of
    room.  ``""`` when the server does not say."""
    prompt_tokens: int | None = None
    """Tokens of the request — system instructions, answer format and text — when reported."""
    answer_tokens: int | None = None
    """Tokens of the answer, when reported."""
    prompt_seconds: float = 0.0
    """Seconds the server spent reading the request."""
    answer_seconds: float = 0.0
    """Seconds the server spent writing the answer: ``answer_tokens`` over this is the speed."""
    prompt_chars: int = 0
    """Characters the request carried — its system instructions and its text — when it said so.

    ``prompt_chars`` over :attr:`prompt_tokens` is what one token of this model stands for, which
    is what turns tokens into the length of a text; ``0`` when the request was not measured."""
    load_seconds: float = 0.0
    """Seconds spent loading the model; near zero when it was already in memory."""
    total_seconds: float = 0.0
    """Seconds the request took as this computer measured them, the wait for the server included."""
    fault: RequestFault = ""
