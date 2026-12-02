"""What the tools keep of the requests the engines send: one port wrapper, no second chat seam.

A measurement needs what a run does not: the seconds each request took, the tokens of its answer,
how it ended, and — for a gate — the answer itself.  All of that is here, wrapped around the app's
own :class:`~teachers_teammate.application.ports.ModelPort`, so the request a tool measures is the
request a teacher's run sends: the exchange builds it, the connection sends it, and this watches.

A :class:`Recorder` is the record of one measured session.  It is handed to the engines as a port
wrapper (:func:`~teachers_teammate.tool_composition.tool_engines`), keeps one
:class:`StepSent` per request for a gate to judge, and the figures of one text at a time for a run's
protocol (:class:`~.measure.MeasuredRun`).

Two things it adds to a request, both the measurement's own: a seed, so a repeat on the same machine
asks the same question — a second try after a cut-off answer gets the next seed, so it samples
afresh instead of repeating the runaway — and the device, for a run that keeps the model off the
graphics card.  A deadline is passed on to the request, never turned into a second way to ask.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
import json
import time
from typing import TYPE_CHECKING

from teachers_teammate.messages import MessageKey

from ..core.constants import CPU_ONLY_OPTIONS
from ..core.performance import RequestStats
from .ports import ServerUnavailableError

if TYPE_CHECKING:
    from teachers_teammate.application.ports import ModelPort, PortAnswer, StepRequest
    from teachers_teammate.domain.context_budget import ContextBudget
    from teachers_teammate.messages import Message

Clock = Callable[[], float]
"""``() -> seconds``; replaced in tests."""

PortFor = Callable[[str], "ModelPort"]
"""``(model) -> the connection to it``: how a check asks one model, whatever runs behind it."""

SERVER_KEYS = frozenset(
    {
        MessageKey.CANNOT_CONNECT,
        MessageKey.CANNOT_REACH,
        MessageKey.CONTACT_FAILED,
        MessageKey.CONNECTION_TIMED_OUT,
        MessageKey.NO_MODELS_INSTALLED,
        MessageKey.UNREACHABLE,
    }
)
"""The failures that say the server cannot be used, so nothing about a model can be judged."""

TIMEOUT_KEYS = frozenset({MessageKey.NO_FIRST_TOKEN})
"""The failures that say no answer began in time: the model did not answer, it did not fail."""

DEADLINE_KEYS = frozenset({MessageKey.ANSWER_ABANDONED})
"""The causes of a cut-off answer that say time ended it, not the model's window."""


def step_of(system: str) -> str:
    """Return the exchange step a request with this system prompt belongs to, or ``""``.

    The three prompts of the exchange are fixed, so the system message says which step a request
    is; a request of the review or of text mode carries another prompt and has no step.  The
    engines need not be told by the caller, which would change the app for the tool.
    """
    from teachers_teammate.domain.correction_prompts import (  # noqa: PLC0415
        CORRECT_SYSTEM,
        CORRECT_VARIANTS,
        EXPLAIN_SYSTEM,
        UNCLEAR_SYSTEM,
    )

    steps = {CORRECT_SYSTEM: "correct", EXPLAIN_SYSTEM: "explain", UNCLEAR_SYSTEM: "unclear"}
    steps.update(dict.fromkeys(CORRECT_VARIANTS.values(), "correct"))
    return steps.get(system, "")


@dataclass(frozen=True)
class StepSent:
    """One request of an exchange: the step, what came back, and what it cost."""

    step: str
    raw: str = ""
    """The answer text, as the model wrote it."""
    failure: str = ""
    """How the request ended: ``""`` answered, ``transport``, ``truncated``, ``invalid``."""
    done_reason: str = ""
    prompt_tokens: int | None = None
    answer_tokens: int | None = None
    seconds: float = 0.0
    valid: bool | None = None
    """Whether a structured answer validated against the shape the exchange asked for."""
    timed_out: bool = False
    """Whether the request failed because no first token arrived in time."""
    deadline_hit: bool = False
    """Whether the answer was still being written when the deadline abandoned it."""


@dataclass
class Recorder:
    """The record of one measured session: every request's answer, and one text's figures.

    Args:
        seed: The seed every request carries, so a repeat asks the same question; ``None`` sends
            none, which is what the app does.
        cpu_only: Keep the model off the graphics card, which makes the seconds other seconds.
        clock: The clock the seconds are measured with.
    """

    seed: int | None = None
    cpu_only: bool = False
    clock: Clock = time.monotonic
    _sent: list[StepSent] = field(default_factory=list, repr=False)
    _figures: list[RequestStats] = field(default_factory=list, repr=False)
    _counted: dict[str, int] = field(default_factory=dict, repr=False)

    def now(self) -> float:
        """Return the time this session measures seconds against."""
        return self.clock()

    @property
    def sent(self) -> tuple[StepSent, ...]:
        """Return every request so far, in the order the exchange asked them."""
        return tuple(self._sent)

    def wrap(self, model: str, port: ModelPort) -> ModelPort:
        """Return *port* recording what it sends to *model* here."""
        return RecordedPort(port, recorder=self, model=model)

    def drain(self) -> tuple[RequestStats, ...]:
        """Return the figures of the requests since the last call and forget them."""
        taken, self._figures = tuple(self._figures), []
        return taken

    def options(self, req: StepRequest) -> dict[str, float | int]:
        """Return the sampling values *req* is sent with, plus the seed and the device."""
        options: dict[str, float | int] = dict(req.options)
        if self.cpu_only:
            options.update(CPU_ONLY_OPTIONS)
        if self.seed is not None:
            options["seed"] = self.seed + self._repeat_of(req, options)
        return options

    def record(
        self,
        *,
        model: str,
        req: StepRequest,
        answer: PortAnswer,
        seconds: float,
    ) -> PortAnswer:
        """Keep what one request of *model* answered and what it cost; refuse an outage.

        Returns:
            *answer*, so a caller can pass it on.

        Raises:
            ServerUnavailableError: the server could not be reached, so the check stops instead of
                failing the model for good.
        """
        step = step_of(req.system)
        cause = answer.cause
        self._sent.append(
            StepSent(
                step,
                raw=answer.raw,
                failure=answer.failure,
                done_reason=answer.figures.done_reason,
                prompt_tokens=answer.figures.prompt_tokens,
                answer_tokens=answer.figures.answer_tokens,
                seconds=seconds,
                valid=_validates(req, answer),
                timed_out=_cause_in(cause, TIMEOUT_KEYS),
                deadline_hit=_cause_in(cause, DEADLINE_KEYS),
            )
        )
        self._figures.append(
            RequestStats.from_figures(
                model,
                answer.figures,
                wall_s=seconds,
                step=step,
                answer=answer.raw,
                failed=bool(answer.failure),
            )
        )
        if cause is not None and cause.key in SERVER_KEYS:
            raise ServerUnavailableError(f"the server could not be used: {cause.key}")
        return answer

    def _repeat_of(self, req: StepRequest, options: dict[str, float | int]) -> int:
        """Return how often this exact request was sent before, and count this send.

        "Exact" is both messages, the answer schema's name and the options without the seed: the
        seed is what this varies.  The first send of a request returns 0, so it keeps the run's.
        """
        key = json.dumps(
            [req.system, req.user, None if req.schema is None else req.schema.__name__, options],
            sort_keys=True,
            ensure_ascii=False,
            default=str,
        )
        seen = self._counted.get(key, 0)
        self._counted[key] = seen + 1
        return seen


class RecordedPort:
    """A model port that keeps what each request answered and cost, and passes it on.

    A request is sent as the exchange built it, with the measurement's own two additions
    (:meth:`Recorder.options`) and the deadline this port was given.  What the connection reports of
    a failure is kept as it came: this wrapper words nothing and decides nothing about the model.
    """

    def __init__(
        self,
        port: ModelPort,
        *,
        recorder: Recorder,
        model: str,
        timeout: float | None = None,
        deadline: float | None = None,
    ) -> None:
        """Watch *port*, the connection to *model*, asking as the tool measured.

        *timeout* is the wait for the first token and *deadline* the bound on a whole answer;
        ``None`` leaves each to the connection, which is what a run does.
        """
        self._port = port
        self._recorder = recorder
        self._model = model
        self._timeout = timeout
        self._deadline = deadline

    def window(self) -> ContextBudget | None:
        """Return the window the underlying connection enforces, if it does."""
        return self._port.window()

    def ask_text(self, req: StepRequest) -> PortAnswer:
        """Send *req* as a plain request and keep its answer."""
        return self._ask(req, self._port.ask_text)

    def ask_structured(self, req: StepRequest) -> PortAnswer:
        """Send *req* to its schema and keep its answer."""
        return self._ask(req, self._port.ask_structured)

    def _ask(self, req: StepRequest, ask: Callable[[StepRequest], PortAnswer]) -> PortAnswer:
        """Send *req* through the connection and record what came back."""
        asked = replace(
            req,
            options=tuple(self._recorder.options(req).items()),
            timeout=self._timeout,
            deadline=self._deadline,
        )
        started = self._recorder.now()
        answer = ask(asked)
        return self._recorder.record(
            model=self._model,
            req=asked,
            answer=answer,
            seconds=self._recorder.now() - started,
        )


def abandoned(answer: PortAnswer) -> bool:
    """Whether *answer* was cut off because its whole answer ran past the deadline.

    The other way to a cut-off answer is the model's window, and the cause tells them apart: a
    check reads it here, where the messages are read, instead of guessing from the failure.
    """
    return _cause_in(answer.cause, DEADLINE_KEYS)


def _cause_in(cause: Message | None, keys: frozenset[str]) -> bool:
    """Return whether *cause* is one of the messages *keys* names."""
    return cause is not None and cause.key in keys


def _validates(req: StepRequest, answer: PortAnswer) -> bool | None:
    """Return whether *answer* validates against the shape *req* asked for, ``None`` for plain."""
    if req.schema is None:
        return None
    if answer.failure:
        return False
    try:
        req.schema.model_validate_json(answer.raw)
    except ValueError:
        return False
    return True


__all__ = [
    "DEADLINE_KEYS",
    "SERVER_KEYS",
    "TIMEOUT_KEYS",
    "Clock",
    "PortFor",
    "RecordedPort",
    "Recorder",
    "StepSent",
    "abandoned",
    "step_of",
]
