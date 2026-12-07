"""The correctors the tools build and measure.

A tool proofreads through the app's own engines — :meth:`~TextEngines.proofreader` — so what it
measures is the request a teacher's run sends: the same exchange, chunking and connection.  The
evaluation baseline (the one-request proofreading the app used before) is an exchange of its
own (:mod:`.one_request.exchange`), handed to the engines beside the app's table
(:data:`ENGINE_EXCHANGES`), so it is asked for in the same words as the app's.

The rest of this module is the checks' side: a port that records what it was asked, one that
answers from a saved run, and the exchange as a check reads it.  This module needs no server and
imports nothing from :mod:`.measure`, :mod:`.report` or the command line.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, cast

from teachers_teammate.application.engines import (
    APP_EXCHANGES,
    ExchangeFactory,
    ProofreadText,
    TextEngines,
)
from teachers_teammate.application.ports import Corrector
from teachers_teammate.domain.context_budget import BASE_NUM_CTX, ContextBudget
from teachers_teammate.domain.engine_specs import ProofreadSpec, steps_of
from teachers_teammate.domain.formatted_text import PLAIN
from teachers_teammate.domain.proofreading.result import CorrectionOutcome
from teachers_teammate.domain.providers import OLLAMA_PROVIDER
from teachers_teammate.messages import Message, MessageKey, plain_text
from teachers_teammate.tool_composition import tool_notation

from ..core.modes import ALL_STEPS, Exchange, Setup, Step
from .one_request.exchange import TOOL_EXCHANGES

if TYPE_CHECKING:
    from teachers_teammate.application.engines import ProofreadContext, TextFirstExchange
    from teachers_teammate.application.ports import ModelPort, PortAnswer, StepRequest
    from teachers_teammate.domain.formatted_text import TextFormat
    from teachers_teammate.domain.proofreading.result import FailureKind
    from teachers_teammate.domain.proofreading.review import CorrectionReview
    from teachers_teammate.domain.request_profile import RequestProfile

    from .recording import StepSent


CorrectorFactory = Callable[[str, float], "Corrector"]
"""``(model, temperature) -> corrector``; replaced in tests."""

ONE_REQUEST_EXCHANGES: tuple[Exchange, ...] = (
    Exchange.ONE_REQUEST_REVIEW,
    Exchange.ONE_REQUEST_TEXT,
)
"""The exchanges the one-request corrector answers, and the only ones it can."""

BUILT_EXCHANGES: tuple[Exchange, ...] = (Exchange.TEXT_FIRST, *ONE_REQUEST_EXCHANGES)
"""The exchanges :func:`proofreader_factory` builds a corrector for."""

ENGINE_EXCHANGES: Mapping[str, ExchangeFactory] = MappingProxyType(
    {**APP_EXCHANGES, **TOOL_EXCHANGES}
)
"""The exchanges a measuring tool's engines run: the app's own, and the baselines beside them."""


RUNNABLE_SETUPS: tuple[Setup, ...] = (
    (Exchange.ONE_REQUEST_REVIEW, ALL_STEPS),
    (Exchange.ONE_REQUEST_TEXT, (Step.CORRECT,)),
    (Exchange.TEXT_FIRST, ALL_STEPS),
    (Exchange.TEXT_FIRST, (Step.CORRECT,)),
)
"""Every setup ``evaluate run`` can ask in: the exchanges the tools have a corrector for, with the
steps each of them runs.  The POC's sentence exchanges have no corrector here."""


def steps_that_run(steps: tuple[Step, ...], profile: RequestProfile) -> tuple[Step, ...]:
    """Return the steps of *steps* that *profile* lets run.

    A model whose profile switches the unclear check off never sends step ③, so neither the
    record of the run nor the fingerprint may claim it did.
    """
    return tuple(step for step in steps if step is not Step.UNCLEAR or profile.unclear_check)


def proofread_spec_for(
    exchange: Exchange,
    steps: tuple[Step, ...],
    *,
    model: str,
    temperature: float,
    profile: RequestProfile,
    num_ctx: int = BASE_NUM_CTX,
) -> ProofreadSpec:
    """Return the spec a measured setup asks the engines with.

    The one place the tools turn a setup into a spec, so a test can compare it with the spec a
    run builds for the same settings instead of reading a corrector's insides.
    """
    asked = replace(profile, correct=replace(profile.correct, temperature=temperature))
    return ProofreadSpec(
        provider=OLLAMA_PROVIDER,
        model=model,
        profile=asked,
        steps=tuple(step.value for step in steps_that_run(steps, profile)),
        exchange=exchange.value,
        window=num_ctx,
    )


def proofreader_factory(
    engines: TextEngines,
    *,
    exchange: Exchange,
    steps: tuple[Step, ...],
    profile: RequestProfile,
    num_ctx: int = BASE_NUM_CTX,
) -> CorrectorFactory:
    """Return a factory building the corrector of *exchange* with *steps* on *engines*.

    The proofreader is the app's own — :meth:`~TextEngines.proofreader` — so a tool measures the
    requests a teacher's run sends, not a copy of them.  *steps* is what the setup asks for: the
    exchange sends those steps and leaves the others unsent and unmentioned, exactly as a run
    whose teacher chose *Corrections only* does.

    Args:
        engines: The engines of the measured run, built by the composition root.
        exchange: How the text travels; it names the exchange the engine builds.
        steps: The steps of the exchange that run.
        profile: The request profile of the model and temperature, as a run asks with it.
        num_ctx: The context window the requests are sent at.

    Raises:
        ValueError: if *exchange* is not one this build can run.
    """
    if exchange not in BUILT_EXCHANGES:
        known = ", ".join(item.value for item in Exchange if item in BUILT_EXCHANGES)
        raise ValueError(
            f"no corrector for the exchange {exchange.value!r}: the tools ask in {known}"
        )

    def build(model: str, temperature: float) -> Corrector:
        spec = proofread_spec_for(
            exchange,
            steps,
            model=model,
            temperature=temperature,
            profile=profile,
            num_ctx=num_ctx,
        )
        return EngineCorrector(engines, spec)

    return build


class EngineCorrector(Corrector):
    """The engines' proofreading, as the tools' comparison, warm-up and row read it.

    One unit per language: the engines' proofreader carries the language of the text it proofreads,
    and a test set may hold more than one.
    """

    def __init__(self, engines: TextEngines, spec: ProofreadSpec) -> None:
        self._engines = engines
        self._spec = spec
        self._units: dict[str, ProofreadText] = {}

    def correct(
        self, transcription: str, language: str, *, text_format: TextFormat
    ) -> CorrectionOutcome:
        """Return the corrected text, its review and what the teacher should know."""
        answer = self._unit(language)(transcription, text_format)
        return CorrectionOutcome(
            text=answer.text,
            review=answer.review,
            warnings=answer.warnings,
            failed=answer.outcome.failed,
            left_out=answer.outcome.left_out,
            fell_back=answer.outcome.fell_back,
        )

    def max_text_chars(self, language: str, *, text_format: TextFormat) -> int | None:
        """Return how many characters one request carries, ``None`` when it takes any."""
        return self._unit(language).max_text_chars(text_format)

    def pieces(self, text: str, language: str, *, text_format: TextFormat) -> int | None:
        """Return how many requests proofreading *text* takes."""
        return self._unit(language).pieces(text, text_format)

    def _unit(self, language: str) -> ProofreadText:
        """Return the proofreader of *language*, built once."""
        unit = self._units.get(language)
        if unit is None:
            unit = self._engines.proofreader(replace(self._spec, language=language))
            self._units[language] = unit
        return unit


def pieces_of(corrector: Corrector, source: str, language: str) -> int:
    """Return how many pieces the app splits *source* into: one when it fits one request.

    Read off the corrector that counts, so the figure cannot drift from what the app sends.  A
    corrector that sends any length in one request answers ``None``, which is one piece here.  For
    a text that failed, the pieces after the failed one were not sent; the figure is what the app
    would have done with a text that went through.
    """
    return corrector.pieces(source, language, text_format=PLAIN) or 1


# ── the exchange itself, for a check that asks the app's questions ────────────


def text_first_exchange(port: ModelPort, *, cut_off_tries: int = 1) -> TextFirstExchange:
    """Return the app's text-first exchange on *port*."""
    from teachers_teammate.application.engines import (  # noqa: PLC0415
        TextFirstExchange,
    )

    return TextFirstExchange(port, notation=tool_notation(), cut_off_tries=cut_off_tries)


class BudgetPort:
    """A port with a window and no answers: the exchange is asked what fits, not for a text."""

    def __init__(self, budget: ContextBudget) -> None:
        self._budget = budget

    def window(self) -> ContextBudget:
        """Return the window the exchange must fit its requests into."""
        return self._budget

    def ask_text(self, req: StepRequest) -> PortAnswer:
        """Fail: a budget is measured from the requests, and none of them is sent."""
        raise AssertionError(f"the budget needs no answer, but step {req.step!r} was asked")

    def ask_structured(self, req: StepRequest) -> PortAnswer:
        """Fail: a budget is measured from the requests, and none of them is sent."""
        raise AssertionError(f"the budget needs no answer, but step {req.step!r} was asked")


def exchange_budget(
    language: str, text_format: TextFormat, profile: RequestProfile, *, num_ctx: int
) -> int:
    """Return how many characters of text one request of the exchange carries at *num_ctx*.

    Measured on the exchange's own requests, so the figure cannot drift from what is sent: the
    smallest limit of the steps that run.
    """
    exchange = text_first_exchange(BudgetPort(ContextBudget(num_ctx)))
    budget = exchange.max_text_chars(_context(language, text_format, profile))
    assert budget is not None  # a port with a window always has a figure
    return budget


def exchange_systems(profile: RequestProfile) -> tuple[str, ...]:
    """Return the system prompts of the exchange's steps for *profile*, step ① first."""
    exchange = text_first_exchange(BudgetPort(ContextBudget(BASE_NUM_CTX)))
    steps = steps_of(review=True, unclear=profile.unclear_check)
    return tuple(system for _step, system in exchange.prompts(profile, steps=steps))


def _context(language: str, text_format: TextFormat, profile: RequestProfile) -> ProofreadContext:
    """Return the context the exchange is asked with: the text's language, notation and profile."""
    from teachers_teammate.application.engines import (  # noqa: PLC0415
        ProofreadContext,
    )

    return ProofreadContext(
        language=language,
        text_format=text_format,
        profile=profile,
        steps=steps_of(review=True, unclear=profile.unclear_check),
    )


def warning_text(message: Message) -> str:
    """Return one remark as a run file holds it: a foreign failure's own words, or its key.

    The tools word no sentence of their own here: what the app said it failed with is passed on
    as it stands, and a remark of the app's own is named by its key and the values it carries.
    """
    if message.key is MessageKey.DETAIL:
        return str(message.args.get("text", ""))
    return plain_text(message)


def warnings_text(warnings: tuple[Message, ...]) -> str:
    """Return what a run file says of an answer's remarks, one per line."""
    return "\n".join(warning_text(warning) for warning in warnings)


@dataclass(frozen=True)
class ExchangeRun:
    """What one run of the exchange produced, as the tools read it."""

    text: str
    """The corrected text, in the notation of the source."""
    failed: bool = False
    """``True``: step ① did not produce a usable text, so the source is kept."""
    review: CorrectionReview | None = None
    """The explanations and the unclear expressions, or ``None`` when there are none."""
    warnings: tuple[str, ...] = ()
    """What the exchange reported about the steps after ①."""
    left_out: int = 0
    """How many stretches of the text the model left out and the exchange put back."""


def run_exchange(
    source: str,
    *,
    language: str,
    text_format: TextFormat,
    profile: RequestProfile,
    port: ModelPort,
    cut_off_tries: int = 1,
) -> ExchangeRun:
    """Proofread *source* with the app's text-first exchange on *port*.

    What the exchange sent is the caller's record, not this one's: a :class:`~.recording.Recorder`
    behind *port* keeps every request for a gate to judge, and a :class:`ScriptedPort` is handed the
    saved answers a replay judges.
    """
    result = text_first_exchange(port, cut_off_tries=cut_off_tries).proofread(
        source, _context(language, text_format, profile)
    )
    return ExchangeRun(
        text=result.text,
        failed=result.failed,
        review=result.review,
        warnings=tuple(warning_text(warning) for warning in result.warnings),
        left_out=result.left_out,
    )


class ScriptedPort:
    """The steps of an exchange as they were saved: each request is answered in turn.

    An answer file holds what the model wrote, step by step.  Replaying them through the exchange
    judges a saved run by the code that judged the live one, and sends nothing.
    """

    def __init__(self, steps: Sequence[StepSent], *, window: ContextBudget | None = None) -> None:
        self._steps = list(steps)
        self._window = window

    def window(self) -> ContextBudget | None:
        """Return the window the live run was sent at."""
        return self._window

    def ask_text(self, req: StepRequest) -> PortAnswer:
        """Return the saved answer of this step."""
        return self._next(req)

    def ask_structured(self, req: StepRequest) -> PortAnswer:
        """Return the saved answer of this step."""
        return self._next(req)

    def _next(self, req: StepRequest) -> PortAnswer:
        """Return the next saved answer, refusing one that belongs to another step."""
        from teachers_teammate.application.ports import PortAnswer  # noqa: PLC0415
        from teachers_teammate.domain.request_figures import RequestFigures  # noqa: PLC0415

        if not self._steps:
            raise ValueError(
                f"the saved answers hold no {req.step!r} request, but the exchange asks one: "
                "the answers were made by another version of the exchange"
            )
        saved = self._steps.pop(0)
        if saved.step != str(req.step):
            raise ValueError(
                f"the saved answers hold a {saved.step!r} request where the exchange asks "
                f"{req.step!r}: the answers were made by another version of the exchange"
            )
        return PortAnswer(
            raw=saved.raw,
            # The saved failure was a ``PortAnswer``'s when it was written.
            failure=cast("FailureKind", saved.failure),
            figures=RequestFigures(
                prompt_tokens=saved.prompt_tokens,
                answer_tokens=saved.answer_tokens,
                total_seconds=saved.seconds,
            ),
        )


def text_mode_request(language: str, text_format: TextFormat, text: str) -> tuple[str, str]:
    """Return ``(system, user)`` of the one-request text answer for *text*.

    The smoke check of the ``one-request-text`` setup sends this request, which is the one that
    setup's corrector sends.
    """
    from .one_request.correction import request_messages  # noqa: PLC0415

    return request_messages(text, language, text_format=text_format, mode="text")
