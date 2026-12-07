"""What an exchange is: proofreading a text, independent of the connection that carries it.

An exchange decides *what* is asked and what an answer means; a
:class:`~.port.ModelPort` decides *how* it is sent.  The two vary independently, so the same
exchange runs on a local Ollama server and on an online provider, and a second exchange (the
prepared one-request review) needs no new connection.

The result is one domain value: the corrected text in the source notation, the review, the
warnings and the reports of every request.  Nothing above this layer knows which exchange ran.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Protocol

from ...domain.engine_specs import EXPLAIN, FULL_REVIEW, UNCLEAR
from ...domain.formatted_text import TextFormat
from ...domain.proofreading.result import ExchangeCost, StepName, StepReport
from ...domain.proofreading.review import CorrectionReview
from ...domain.request_profile import RequestProfile
from ...messages import Message
from ..ports import ModelPort, NotationReader


@dataclass(frozen=True)
class ProofreadContext:
    """Everything an exchange needs besides the text: the settings of the run."""

    language: str
    """The language *name* of the text, as the teacher set it."""
    explanation_language: str = ""
    """The language of the explanations; empty means the language of the text."""
    level: str = ""
    """The CEFR level of the student."""
    teacher_notes: str = ""
    """What the teacher wants the model to know about this class or this text."""
    text_format: TextFormat = field(kw_only=True)
    """The notation of the text: Markdown is shielded before the request and restored after it."""
    profile: RequestProfile = field(default_factory=RequestProfile)
    """How this model is asked: the exchange, its steps and their settings."""
    steps: tuple[StepName, ...] = FULL_REVIEW
    """The steps that run, in step order.

    The teacher's *Corrections only (faster)* choice leaves step ① alone; a model whose profile
    has no step ③ leaves that one out.  It is a property of the run, not of the exchange: the same
    exchange answers with one request instead of three, and a step that is not asked is not sent
    and leaves no warning.
    """

    @property
    def corrections_only(self) -> bool:
        """Whether step ① is the only step that runs."""
        return EXPLAIN not in self.steps and UNCLEAR not in self.steps

    @property
    def unclear(self) -> bool:
        """Whether step ③ runs."""
        return UNCLEAR in self.steps


@dataclass(frozen=True)
class ExchangeResult:
    """What proofreading a text produced."""

    text: str
    """The corrected text, in the notation of the source."""
    review: CorrectionReview | None = None
    """The explanations and the unclear expressions, or ``None`` when there are none."""
    warnings: tuple[Message, ...] = ()
    """What the teacher should know about this file, in the order it happened."""
    failed: bool = False
    """``True``: keep the source text and store nothing — a half-corrected text is never stored."""
    reports: tuple[StepReport, ...] = ()
    """One entry per request: step, tokens, seconds, failure, counters."""
    left_out: int = 0
    """How many stretches of the text the model left out and the exchange put back."""


class Exchange(Protocol):
    """One way of proofreading a text."""

    id: str
    """Which exchange this is; a profile or a spec names it by this id."""

    def proofread(self, source: str, ctx: ProofreadContext) -> ExchangeResult:
        """Return the corrected text and its review for *source*."""
        ...

    def max_text_chars(self, ctx: ProofreadContext) -> int | None:
        """Return how many characters of text one request can carry, ``None`` for no limit."""
        ...

    def prompts(
        self, profile: RequestProfile, *, steps: tuple[StepName, ...]
    ) -> tuple[tuple[StepName, str], ...]:
        """Return the system prompts of *steps*, as *profile* asks them, in step order.

        The one place that knows what an exchange asks, so the cache key, the dialog and
        *What is sent* cannot drift from the requests.
        """
        ...

    def cost_model(self) -> ExchangeCost:
        """Return what this exchange costs per page and per 100 words."""
        ...


class ExchangeFactory(Protocol):
    """Builds one exchange on a port: an entry of an exchange table.

    A class whose ``__init__`` has this shape (the app's own exchange) and a function with it (a
    tool's baseline) are both one.
    """

    def __call__(
        self,
        port: ModelPort,
        *,
        notation: NotationReader,
        cut_off_tries: int = 1,
        clause_check: Callable[[str, str], bool] | None = None,
    ) -> Exchange:
        """Return the exchange, on *port*."""
        ...


def build_exchange(
    exchange: str,
    port: ModelPort,
    *,
    exchanges: Mapping[str, ExchangeFactory],
    notation: NotationReader,
    cut_off_tries: int = 1,
    clause_check: Callable[[str, str], bool] | None = None,
) -> Exchange:
    """Return the exchange *exchange* names in *exchanges*, on *port*.

    *notation* reads a model's answer back into the notation of the text it answers.  *exchanges*
    is the table the caller runs with — the app's own
    (:data:`~._app_exchanges.APP_EXCHANGES`), or a tool's with its baselines beside them — so which
    exchanges exist is what a caller passes, never what happens to be imported.

    Raises:
        ValueError: *exchanges* names no such exchange.
    """
    factory = exchanges.get(exchange)
    if factory is None:
        known = ", ".join(sorted(exchanges)) or "none"
        raise ValueError(f"unknown exchange {exchange!r} (known: {known})")
    return factory(port, notation=notation, cut_off_tries=cut_off_tries, clause_check=clause_check)
