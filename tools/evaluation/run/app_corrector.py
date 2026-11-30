"""The correctors the tools build and measure.

A teacher's run builds an
:class:`~teachers_teammate.infrastructure.proofreading.corrector.ExchangeCorrector` over the
exchange and wraps it in
:class:`~teachers_teammate.infrastructure.proofreading.chunking.ChunkingCorrector`
(``stage_builder._chunked``).  The evaluation baseline is the one-request review the app used
before (:mod:`.one_request`), and the comparison and the protocol fingerprint build that chain
here, so what they measure and hash is the request a saved run was made with.  This module needs
no server and imports nothing from :mod:`.measure`, :mod:`.report` or the command line.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import time
from typing import TYPE_CHECKING, cast

from teachers_teammate.domain.context_budget import BASE_NUM_CTX, ContextBudget
from teachers_teammate.domain.formatted_text import PLAIN
from teachers_teammate.interfaces import Corrector

from ..core.modes import ALL_STEPS, ONE_REQUEST_OUTPUT, Exchange, Setup, Step

if TYPE_CHECKING:
    from teachers_teammate.domain.formatted_text import TextFormat
    from teachers_teammate.domain.proofreading.result import CorrectionOutcome
    from teachers_teammate.domain.proofreading.review import CorrectionReview
    from teachers_teammate.domain.request_profile import RequestProfile
    from teachers_teammate.infrastructure.ollama_client import OllamaClient
    from teachers_teammate.infrastructure.proofreading.exchanges.base import ProofreadContext
    from teachers_teammate.infrastructure.proofreading.exchanges.text_first import (
        TextFirstExchange,
    )
    from teachers_teammate.infrastructure.proofreading.port import (
        FailureKind,
        ModelPort,
        PortAnswer,
        StepRequest,
    )

    from .ports import ChatPort


CorrectorFactory = Callable[[str, float], "Corrector"]
"""``(model, temperature) -> corrector``; replaced in tests."""

ONE_REQUEST_EXCHANGES: tuple[Exchange, ...] = (
    Exchange.ONE_REQUEST_REVIEW,
    Exchange.ONE_REQUEST_TEXT,
)
"""The exchanges the one-request corrector answers, and the only ones it can."""

BUILT_EXCHANGES: tuple[Exchange, ...] = (Exchange.TEXT_FIRST, *ONE_REQUEST_EXCHANGES)
"""The exchanges :func:`app_corrector_factory` builds a corrector for."""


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


def app_corrector_factory(
    client: OllamaClient,
    *,
    timeout: float,
    exchange: Exchange,
    steps: tuple[Step, ...],
    num_ctx: int = BASE_NUM_CTX,
    profile: RequestProfile | None = None,
) -> CorrectorFactory:
    """Return a factory building the corrector of *exchange* with *steps* on *client*.

    The exchange decides which corrector: the app's proofreading exchange
    (:class:`~teachers_teammate.infrastructure.proofreading.corrector.ExchangeCorrector`) for
    ``text-first``, the one-request baseline the saved runs were measured with
    (``NativeOllamaCorrector``) for the two one-request exchanges.  Either is wrapped in
    ``ChunkingCorrector``, as ``stage_builder._chunked`` wraps every corrector with a bounded
    request window, so a text longer than one request is proofread in pieces here too.
    ``test_app_corrector.py`` compares the chains, so a change of that wrapping is found.

    Args:
        client: The Ollama client the requests go through (a recording one in a measured run).
        timeout: Seconds one request may take.
        exchange: How the text travels; it decides which corrector is built.
        steps: The steps of the exchange that run.  A step that is not asked for fails at the
            port without a request, so the exchange's own code path, prompt and text budget are
            the ones measured.
        num_ctx: The context window the corrector asks for; the app's proofreading window by
            default.
        profile: The request profile the corrector asks with (the compact-JSON rule, the
            temperature and the sampling values); the default for a model the catalog does not
            know.

    Raises:
        ValueError: if *exchange* is not one the tools have a corrector for.
    """
    if exchange in ONE_REQUEST_EXCHANGES:
        return _one_request_factory(
            client,
            timeout=timeout,
            exchange=exchange,
            num_ctx=num_ctx,
            profile=profile,
        )
    if exchange is Exchange.TEXT_FIRST:
        return _exchange_factory(
            client, timeout=timeout, steps=steps, num_ctx=num_ctx, profile=profile
        )
    raise ValueError(
        f"no corrector for the exchange {exchange.value!r}: "
        f"the tools ask in {', '.join(item.value for item in Exchange if item in BUILT_EXCHANGES)}"
    )


def _one_request_factory(
    client: OllamaClient,
    *,
    timeout: float,
    exchange: Exchange,
    num_ctx: int,
    profile: RequestProfile | None,
) -> CorrectorFactory:
    """Return a factory building the one-request corrector of *exchange* on *client*."""
    from teachers_teammate.domain.request_profile import DEFAULT_REQUEST_PROFILE  # noqa: PLC0415
    from teachers_teammate.infrastructure.proofreading.chunking import (  # noqa: PLC0415
        ChunkingCorrector,
    )

    from .one_request.correction import (  # noqa: PLC0415
        CorrectionSettings,
        NativeOllamaCorrector,
    )

    chosen = DEFAULT_REQUEST_PROFILE if profile is None else profile
    output_mode = ONE_REQUEST_OUTPUT[exchange]

    def build(model: str, temperature: float) -> Corrector:
        return ChunkingCorrector(
            NativeOllamaCorrector(
                model,
                client,
                timeout=timeout,
                temperature=temperature,
                settings=CorrectionSettings(output_mode=output_mode, num_ctx=num_ctx),
                profile=chosen,
            )
        )

    return build


def _exchange_factory(
    client: OllamaClient,
    *,
    timeout: float,
    steps: tuple[Step, ...],
    num_ctx: int,
    profile: RequestProfile | None,
) -> CorrectorFactory:
    """Return a factory building the app's exchange corrector for *steps* on *client*.

    The temperature and the thinking of each step come from *profile*; the temperature the
    factory is asked for is not used, because ``--temperature`` is already the profile's step ①.
    """
    from teachers_teammate.domain.request_profile import DEFAULT_REQUEST_PROFILE  # noqa: PLC0415
    from teachers_teammate.infrastructure.proofreading.chunking import (  # noqa: PLC0415
        ChunkingCorrector,
    )
    from teachers_teammate.infrastructure.proofreading.corrector import (  # noqa: PLC0415
        ollama_exchange_corrector,
    )
    from teachers_teammate.infrastructure.proofreading.ollama_port import (  # noqa: PLC0415
        OllamaPort,
    )

    chosen = DEFAULT_REQUEST_PROFILE if profile is None else profile
    asked = frozenset(step.value for step in steps)
    every = frozenset(step.value for step in ALL_STEPS)

    def build(model: str, temperature: float) -> Corrector:  # noqa: ARG001  # see the docstring
        port = (
            None
            if asked >= every
            else OnlyStepsPort(OllamaPort(client, model, timeout=timeout, num_ctx=num_ctx), asked)
        )
        inner = ollama_exchange_corrector(
            client, model, timeout=timeout, num_ctx=num_ctx, profile=chosen, port=port
        )
        if Step.EXPLAIN not in steps:
            inner = NoExplanationCorrector(inner)
        return ChunkingCorrector(inner)

    return build


SKIPPED_STEP = "step skipped by the evaluation"
"""The reason the port gives for a step a correct-only run does not send; never reaches a row."""


class OnlyStepsPort:
    """A model port that sends the requests of some steps and fails the others at once.

    Step ① of the exchange needs nothing from the later steps, and the exchange treats a failed
    step ② or ③ as "no explanations, no unclear list" without failing the file.  So a port that
    refuses those two steps gives the exchange's own corrected text for the time of step ① alone:
    the code path, the prompt, the cut-off handling and the text budget are the exchange's, none
    of them is copied here.
    """

    def __init__(self, port: ModelPort, steps: frozenset[str]) -> None:
        self._port = port
        self._steps = steps

    def window(self) -> ContextBudget | None:
        """Return the window of the real port, so a text is split exactly as in the exchange."""
        return self._port.window()

    def ask_text(self, req: StepRequest) -> PortAnswer:
        """Send *req* when its step is asked for, else fail it without a request."""
        return self._port.ask_text(req) if req.step in self._steps else self._skipped()

    def ask_structured(self, req: StepRequest) -> PortAnswer:
        """Send *req* when its step is asked for, else fail it without a request."""
        return self._port.ask_structured(req) if req.step in self._steps else self._skipped()

    @staticmethod
    def _skipped() -> PortAnswer:
        from teachers_teammate.infrastructure.proofreading.port import (  # noqa: PLC0415
            PortAnswer,
        )

        return PortAnswer(failure="transport", error=SKIPPED_STEP)


class NoExplanationCorrector(Corrector):
    """The exchange's corrector as a run that does not ask for explanations sees it.

    What the skipped step ② leaves behind (unexplained edits, a warning that explanations are
    missing) is not part of the answer to "what does step ① correct", so it is dropped; a file
    whose step ① failed keeps its failure and its warning, and text step ① left out and the app
    put back stays counted (``left_out``), because the drop was step ①'s own.
    """

    def __init__(self, inner: Corrector) -> None:
        self._inner = inner

    def correct(
        self, raw_text: str, language: str, *, text_format: TextFormat = "plain"
    ) -> CorrectionOutcome:
        """Return the corrected text with nothing from the steps that did not run."""
        from teachers_teammate.domain.proofreading.result import (  # noqa: PLC0415
            CorrectionOutcome,
        )

        outcome = self._inner.correct(raw_text, language, text_format=text_format)
        if outcome.failed:
            return outcome
        return CorrectionOutcome(
            text=outcome.text, left_out=outcome.left_out, fell_back=outcome.left_out > 0
        )

    def max_text_chars(self, language: str, *, text_format: TextFormat = "plain") -> int | None:
        """Return the budget of the exchange, so the pieces are the exchange's pieces."""
        return self._inner.max_text_chars(language, text_format=text_format)

    def pieces(self, text: str, language: str, *, text_format: TextFormat = "plain") -> int | None:
        """Return the pieces of the exchange, so the count is the exchange's count."""
        return self._inner.pieces(text, language, text_format=text_format)


def innermost(corrector: Corrector) -> Corrector:
    """Return the corrector that handles one piece: look through the chunking wrapper.

    Only that wrapper is looked through, so a corrector of another kind (a scripted one in a
    test) is returned as it is.
    """
    from teachers_teammate.infrastructure.proofreading.chunking import (  # noqa: PLC0415
        ChunkingCorrector,
    )

    while isinstance(corrector, ChunkingCorrector):
        corrector = corrector.inner
    return corrector


def pieces_of(corrector: Corrector, source: str, language: str) -> int:
    """Return how many pieces the app splits *source* into: one when it fits one request.

    Asks the corrector itself
    (:meth:`~teachers_teammate.interfaces.Corrector.pieces`), so the count cannot drift from what
    it does.  A corrector that sends any length in one request answers ``None``.  For a text that
    failed, the pieces after the failed one were not sent; the figure is what the app would have
    done with a text that went through.
    """
    return corrector.pieces(source, language, text_format=PLAIN) or 1


# ── the exchange itself, for a check that asks the app's questions ────────────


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


class RecordedPort:
    """A port that keeps what it was asked, so the steps of a run can be judged and saved."""

    def __init__(self) -> None:
        self._sent: list[StepSent] = []

    @property
    def sent(self) -> tuple[StepSent, ...]:
        """Return every request so far, in the order the exchange asked them."""
        return tuple(self._sent)


def text_first_exchange(port: ModelPort, *, cut_off_tries: int = 1) -> TextFirstExchange:
    """Return the app's text-first exchange on *port*."""
    from teachers_teammate.infrastructure.proofreading.exchanges.text_first import (  # noqa: PLC0415
        TextFirstExchange,
    )

    return TextFirstExchange(port, cut_off_tries=cut_off_tries)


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
    return tuple(system for _step, system in exchange.prompts(profile))


def _context(language: str, text_format: TextFormat, profile: RequestProfile) -> ProofreadContext:
    """Return the context the exchange is asked with: the text's language, notation and profile."""
    from teachers_teammate.infrastructure.proofreading.exchanges.base import (  # noqa: PLC0415
        ProofreadContext,
    )

    return ProofreadContext(language=language, text_format=text_format, profile=profile)


@dataclass(frozen=True)
class ExchangeRun:
    """What one run of the exchange produced, as the tools read it."""

    text: str
    """The corrected text, in the notation of the source."""
    steps: tuple[StepSent, ...]
    """Every request the exchange made, in order, with its answer."""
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
    port: ExchangePort | ScriptedPort,
    cut_off_tries: int = 1,
) -> ExchangeRun:
    """Proofread *source* with the app's text-first exchange on *port*."""
    result = text_first_exchange(port, cut_off_tries=cut_off_tries).proofread(
        source, _context(language, text_format, profile)
    )
    return ExchangeRun(
        text=result.text,
        steps=port.sent,
        failed=result.failed,
        review=result.review,
        warnings=result.warnings,
        left_out=result.left_out,
    )


@dataclass(frozen=True)
class _Facts:
    """What the check's chat port said about one request, beside the answer the app reads."""

    raw: str = ""
    done_reason: str = ""
    prompt_tokens: int | None = None
    answer_tokens: int | None = None
    timed_out: bool = False
    deadline_hit: bool = False
    outage: BaseException | None = None
    """The error of a server that could not be used, which stops the check."""
    bug: BaseException | None = None
    """An error no server or model can cause: the tool's own, which reaches the developer."""


class _GateClient:
    """The check's chat port, in the shape the app's ``OllamaPort`` asks its client in.

    It adds what the check needs and the app does not: the deadline for a whole answer, and the
    facts of each request, which :class:`ExchangePort` records.  A runaway past the deadline is a
    cut-off answer, as far as a teacher is concerned.
    """

    def __init__(self, chat: ChatPort, *, deadline: float | None) -> None:
        self._chat = chat
        self._deadline = deadline
        self.last = _Facts()

    def chat_with_stats(
        self,
        model: str,
        prompt: str,
        *,
        options: dict | None = None,
        think: bool | str = False,
        timeout: float = 120.0,
        format: dict | str | None = None,
        system: str = "",
    ) -> tuple[str, object]:
        """Send one request through the check's chat port and keep its facts."""
        from teachers_teammate.exceptions import (  # noqa: PLC0415
            OCRDeadlineError,
            OCRError,
            OCRTimeoutError,
            OllamaUnreachableError,
            ResponseTruncatedError,
            RunStoppedError,
        )
        from teachers_teammate.infrastructure.proofreading.langchain_port import (  # noqa: PLC0415
            rejected_request,
        )

        try:
            raw, stats = self._chat.chat_with_stats(
                model,
                prompt,
                system=system,
                options=options,
                think=think,
                timeout=timeout,
                format=format,
                total_timeout=self._deadline,
            )
        except OCRDeadlineError as error:
            self.last = _Facts(done_reason="length", deadline_hit=True)
            raise ResponseTruncatedError from error
        except OCRTimeoutError:
            self.last = _Facts(timed_out=True)
            raise
        except OllamaUnreachableError as error:
            # A server that refuses the answer format failed this model, as in the app; any other
            # outage says nothing about the model.
            self.last = _Facts() if rejected_request(error) else _Facts(outage=error)
            raise
        except OCRError, RunStoppedError:
            raise
        except Exception as error:
            # The app's port takes any error for a failed request; here it is the tool's bug.
            self.last = _Facts(bug=error)
            raise
        self.last = _Facts(
            raw=raw,
            done_reason=stats.done_reason,
            prompt_tokens=stats.prompt_eval_count,
            answer_tokens=stats.eval_count,
        )
        return raw, stats


class ExchangePort(RecordedPort):
    """The app's own ``OllamaPort`` over a check's chat port, with every request recorded.

    The request, its window check, its timeout and what a failure means are the app's: the port is
    the one a teacher's run proofreads through.  Beneath it the check's :class:`~.ports.ChatPort`
    adds the deadline for a whole answer; above it each request is recorded, so a gate can judge
    each step and save each answer.  An outage stops the check instead of failing the model.
    """

    def __init__(  # one keyword shape, as the chat port's own
        self,
        chat: ChatPort,
        model: str,
        *,
        num_ctx: int,
        timeout: float,
        deadline: float | None = None,
    ) -> None:
        from teachers_teammate.infrastructure.proofreading.ollama_port import (  # noqa: PLC0415
            OllamaPort,
        )

        super().__init__()
        self._client = _GateClient(chat, deadline=deadline)
        self._port = OllamaPort(
            cast("OllamaClient", self._client), model, timeout=timeout, num_ctx=num_ctx
        )

    def window(self) -> ContextBudget:
        """Return the window the requests are sent at."""
        return self._port.window()

    def ask_text(self, req: StepRequest) -> PortAnswer:
        """Send *req* as the app sends a plain request."""
        return self._ask(req, self._port.ask_text)

    def ask_structured(self, req: StepRequest) -> PortAnswer:
        """Send *req* as the app sends a structured request, and see whether it validates."""
        return self._ask(req, self._port.ask_structured)

    def _ask(self, req: StepRequest, ask: Callable[[StepRequest], PortAnswer]) -> PortAnswer:
        """Send *req* through the app's port and record what came back."""
        from .ports import ServerUnavailableError  # noqa: PLC0415

        self._client.last = _Facts()
        started = time.monotonic()
        answer = ask(req)
        facts = self._client.last
        if facts.bug is not None:
            raise facts.bug
        if facts.outage is not None:
            raise ServerUnavailableError(str(facts.outage)) from facts.outage
        self._sent.append(
            StepSent(
                step=str(req.step),
                raw=answer.raw or facts.raw,
                failure=answer.failure,
                done_reason=facts.done_reason,
                prompt_tokens=facts.prompt_tokens,
                answer_tokens=facts.answer_tokens,
                seconds=answer.seconds or (time.monotonic() - started),
                valid=_validates(req, answer),
                timed_out=facts.timed_out,
                deadline_hit=facts.deadline_hit,
            )
        )
        return answer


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


class ScriptedPort(RecordedPort):
    """The steps of an exchange as they were saved: each request is answered in turn.

    An answer file holds what the model wrote, step by step.  Replaying them through the exchange
    judges a saved run by the code that judged the live one, and sends nothing.
    """

    def __init__(self, steps: Sequence[StepSent], *, window: ContextBudget | None = None) -> None:
        super().__init__()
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
        from teachers_teammate.infrastructure.proofreading.port import PortAnswer  # noqa: PLC0415

        if not self._steps:
            raise ValueError(
                f"the saved answers hold no {req.step!r} request, but the exchange asks one: "
                "the answers were made by another version of the exchange"
            )
        saved = self._steps.pop(0)
        self._sent.append(saved)
        if saved.step != str(req.step):
            raise ValueError(
                f"the saved answers hold a {saved.step!r} request where the exchange asks "
                f"{req.step!r}: the answers were made by another version of the exchange"
            )
        return PortAnswer(
            raw=saved.raw,
            # The saved failure was a ``PortAnswer``'s when it was written.
            failure=cast("FailureKind", saved.failure),
            prompt_tokens=saved.prompt_tokens,
            answer_tokens=saved.answer_tokens,
            seconds=saved.seconds,
        )


def text_mode_request(language: str, text_format: TextFormat, text: str) -> tuple[str, str]:
    """Return ``(system, user)`` of the one-request text answer for *text*.

    The smoke check of the ``one-request-text`` setup sends this request, which is the one that
    setup's corrector sends.
    """
    from .one_request.correction import request_messages  # noqa: PLC0415

    return request_messages(text, language, text_format=text_format, mode="text")
