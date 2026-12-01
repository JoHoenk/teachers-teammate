"""What one request to a model cost, as the server reported it.

Every answer a model port returns carries them.  A step's report reads the token counts and the
seconds today; a run's speed samples still come from the Ollama client's own statistics until the
run's narrative becomes events.  A request that says nothing fills the fields with ``None`` rather
than with zeroes that look measured.

Rates are not here: a speed is ``tokens / seconds``, computed where it is needed, so a reader that
wants one does not have to guess which figures it may divide.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RequestFigures:
    """One request's numbers: how it ended, what it read and wrote, and how long each part took."""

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
    load_seconds: float = 0.0
    """Seconds spent loading the model; near zero when it was already in memory."""
    total_seconds: float = 0.0
    """Seconds the request took as this computer measured them, the wait for the server included."""
