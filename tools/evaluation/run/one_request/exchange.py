"""The one-request baseline as an exchange, so the tools measure it the app's way.

Before the app proofread through an exchange, it sent one request: the corrected text, or a
structured review with the corrections and their explanations.  The evaluation tools still
measure that request — a saved run was made with it — so it is an exchange of its own, handed to
the engines beside the app's table, instead of being assembled beside them.

Two ids, one per answer mode: :data:`ONE_REQUEST_REVIEW` asks for the review and falls back to
text mode for a file whose review answer cannot be used, :data:`ONE_REQUEST_TEXT` asks for the
corrected text alone.  The engine's step runner, chunking and connections are the app's own, so
only the request itself and the reading of its answer live here.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING

from teachers_teammate.application.engines import (
    ExchangeFactory,
    ExchangeResult,
    ProofreadContext,
    StepAnswer,
    StepRunner,
)
from teachers_teammate.application.ports import StepRequest
from teachers_teammate.domain.context_budget import REVIEW_ANSWER_FACTOR
from teachers_teammate.domain.formatted_text import TextFormat
from teachers_teammate.domain.proofreading.result import ExchangeCost, StepName, StepReport
from teachers_teammate.domain.proofreading.review import CorrectionReview
from teachers_teammate.domain.request_profile import RequestProfile
from teachers_teammate.messages import Message, detail

from ...core.modes import Step
from .correction import request_messages
from .correction_schema import CorrectionAnswer, clean_answer, to_review, validate_answer
from .edit_review import edit_review
from .sentence_review import splice

if TYPE_CHECKING:
    from teachers_teammate.application.ports import ModelPort, NotationReader

ONE_REQUEST_REVIEW = "one-request-review"
"""The id of the baseline that asks for a structured review."""

ONE_REQUEST_TEXT = "one-request-text"
"""The id of the baseline that asks for the corrected text alone."""

FALLBACK_WARNING = (
    "Explanations could not be produced for this file; only the corrections are shown."
)
"""Warning shown when a review answer failed and the file was corrected in text mode."""

_PROVIDER_ERROR = "Correction failed; keeping original text."
"""What a file says whose request never reached the model."""

_TRUNCATED = "The text was too long for the model's working memory."
"""What a record says whose answer the model's window cut off.

The words a run stores for that answer, repeated here because the tools word nothing through
``texts``: a record made here is comparable with a stored one only if it says the same.
"""


class OneRequestExchange:
    """The app's one-request proofreading, asked as any other exchange."""

    def __init__(
        self,
        port: ModelPort,
        *,
        exchange: str,
        notation: NotationReader,
        cut_off_tries: int = 1,
        clause_check: Callable[[str, str], bool] | None = None,
    ) -> None:
        self.id = exchange
        self._port = port
        self._notation = notation
        self._mode = "review" if exchange == ONE_REQUEST_REVIEW else "text"
        # The baseline's own retry rule, from the versions already recorded: a cut-off review
        # answer is asked once more (it is usually a runaway, and a second try answers), a cut-off
        # text answer is not (the answer is the text, so a retry would be as long).  The app's
        # cut-off policy is not this exchange's.
        _ = cut_off_tries
        self._runner = StepRunner(port, cut_off_tries=2 if self._mode == "review" else 1)
        # The baseline never asks the clause check: it measures one request, and the clause rules
        # were written for the exchange the app runs today.
        _ = clause_check

    def proofread(self, source: str, ctx: ProofreadContext) -> ExchangeResult:
        """Return the proofread text, or the source with the reason it could not be produced."""
        if self._mode == "review":
            answered = self._review(source, ctx)
            if answered is not None:
                return answered
        return self._text(source, ctx)

    def max_text_chars(self, ctx: ProofreadContext) -> int | None:
        """Return how many characters one request of this exchange can carry.

        Counted against the review prompt even in text mode: a review answer is several times the
        length of the text, so the baseline has always sent a text in the pieces a review request
        carries.
        """
        window = self._port.window()
        if window is None:
            return None
        system, user = self._messages("", ctx, mode="review")
        return window.max_text_chars(len(system) + len(user), answer_factor=REVIEW_ANSWER_FACTOR)

    def prompts(
        self, profile: RequestProfile, *, steps: tuple[StepName, ...]
    ) -> tuple[tuple[StepName, str], ...]:
        """Return the system prompt of the one request this exchange sends.

        *steps* is not read: the id says which answer this exchange asks for, so its prompt is
        the same whatever steps a spec names.
        """
        del steps
        ctx = ProofreadContext(language="", text_format="plain", profile=profile)
        return ((self._step, self._messages("", ctx, mode=self._mode)[0]),)

    def cost_model(self) -> ExchangeCost:
        """Return no estimate: this exchange measures the app, it is not a run of it."""
        return ExchangeCost()

    @property
    def _step(self) -> StepName:
        """Return the name of the one request: a review, or the correction of the text."""
        return "review" if self._mode == "review" else Step.CORRECT.value

    def _messages(self, text: str, ctx: ProofreadContext, *, mode: str) -> tuple[str, str]:
        """Return ``(system, user)``: the messages a request of *mode* carries."""
        return request_messages(
            text,
            ctx.language,
            level=ctx.level,
            text_format=ctx.text_format,
            mode=mode,
            compact_json=ctx.profile.compact_json,
            explanation_language=ctx.explanation_language,
        )

    def _request(self, text: str, ctx: ProofreadContext, *, mode: str) -> StepRequest:
        """Return the request of *mode* for *text*."""
        system, user = self._messages(text, ctx, mode=mode)
        review = mode == "review"
        return StepRequest(
            step="review" if review else Step.CORRECT.value,
            system=system,
            user=user,
            schema=CorrectionAnswer if review else None,
            temperature=ctx.profile.temperature,
            think=ctx.profile.think,
            answer_factor=REVIEW_ANSWER_FACTOR if review else 1.0,
        )

    def _review(self, source: str, ctx: ProofreadContext) -> ExchangeResult | None:
        """Return the answer of the review request, or ``None`` when text mode must answer.

        A cut-off or unusable review answer does not fail the file: text mode answers with about
        the length of the text, so it often fits where the review did not.  A provider error
        does fail the file — text mode would meet the same unreachable server.
        """
        outcome: StepAnswer[CorrectionAnswer] = self._runner.run(
            self._request(source, ctx, mode="review"), validate_answer
        )
        if outcome.failure == "transport":
            return ExchangeResult(
                text=source,
                warnings=(detail(_failure(outcome)),),
                failed=True,
                reports=outcome.reports,
            )
        if outcome.value is None:
            return None
        return _placed(outcome.value, source, ctx.text_format, outcome.reports, self._notation)

    def _text(self, source: str, ctx: ProofreadContext) -> ExchangeResult:
        """Return the answer of a text-mode request, worded as this exchange's mode needs."""
        outcome: StepAnswer[str] = self._runner.run(
            self._request(source, ctx, mode="text"), _plain_answer
        )
        if outcome.value is None:
            return _text_result(
                source,
                _failure(outcome),
                reports=outcome.reports,
                fell_back=self._mode == "review",
            )
        return _text_result(
            _tidied(outcome.value, source, ctx.text_format, self._notation),
            None,
            reports=outcome.reports,
            fell_back=self._mode == "review",
        )


def _failure(outcome: StepAnswer) -> str:
    """Return what a file says whose request gave no answer: the reason, worded as it was.

    A cut-off answer is asked about first: the port reports the failure alone, and the sentence
    is the one a run stores for it, so a record made here stays comparable with a stored one.
    """
    if outcome.failure == "truncated":
        return _TRUNCATED
    if outcome.error:
        return outcome.error
    if outcome.cause is not None:
        return f"Correction failed ({outcome.cause})."
    return _PROVIDER_ERROR


def _plain_answer(text: str) -> tuple[str, str]:
    """Return a plain-text answer as it is: text mode has no schema to validate."""
    return text, ""


def _tidied(answer: str, source: str, text_format: TextFormat, notation: NotationReader) -> str:
    """Return a proofreading answer brought into the notation of *source*."""
    return notation.normalize(answer, text_format=text_format, source=source)


def _placed(
    answer: CorrectionAnswer,
    source: str,
    text_format: TextFormat,
    reports: tuple[StepReport, ...],
    notation: NotationReader,
) -> ExchangeResult | None:
    """Return *answer* spliced into *source*, or ``None`` when not one sentence could be placed.

    The answer is cleaned first: markup a model added to a plain text, a ``corrected`` that is not
    the sentence and a change that changes nothing would otherwise reach the teacher's text.
    """
    answer, _repairs = clean_answer(answer, text_format, notation)
    sentences = to_review(answer)
    corrected, unplaced = splice(source, sentences.sentences)
    if sentences.sentences and len(unplaced) == len(sentences.sentences):
        return None
    warnings: tuple[Message, ...] = ()
    if unplaced:
        count = len(unplaced)
        noun = "suggestion" if count == 1 else "suggestions"
        warnings = (detail(f"{count} {noun} could not be placed in the text."),)
    review: CorrectionReview = edit_review(source, corrected, sentences, text_format)
    return ExchangeResult(text=corrected, review=review, warnings=warnings, reports=reports)


def _text_result(
    text: str,
    warning: str | None,
    *,
    reports: tuple[StepReport, ...],
    fell_back: bool,
) -> ExchangeResult:
    """Return the answer of a text-mode request, saying when it answered in place of a review."""
    if fell_back:
        merged = FALLBACK_WARNING if warning is None else f"{FALLBACK_WARNING} {warning}"
        return ExchangeResult(
            text=text,
            warnings=(detail(merged),),
            failed=warning is not None,
            reports=reports,
        )
    return ExchangeResult(
        text=text,
        warnings=(detail(warning),) if warning else (),
        failed=warning is not None,
        reports=reports,
    )


def _review_baseline(
    port: ModelPort,
    *,
    notation: NotationReader,
    cut_off_tries: int = 1,
    clause_check: Callable | None = None,
) -> OneRequestExchange:
    """Return the review-asking baseline on *port*."""
    # The baseline asks no clause: it measures one request, and the clause rules belong to the
    # exchange the app runs today.
    del clause_check
    return OneRequestExchange(
        port, exchange=ONE_REQUEST_REVIEW, notation=notation, cut_off_tries=cut_off_tries
    )


def _text_baseline(
    port: ModelPort,
    *,
    notation: NotationReader,
    cut_off_tries: int = 1,
    clause_check: Callable | None = None,
) -> OneRequestExchange:
    """Return the text-asking baseline on *port*."""
    del clause_check  # see _review_baseline
    return OneRequestExchange(
        port, exchange=ONE_REQUEST_TEXT, notation=notation, cut_off_tries=cut_off_tries
    )


TOOL_EXCHANGES: Mapping[str, ExchangeFactory] = MappingProxyType(
    {
        ONE_REQUEST_REVIEW: _review_baseline,
        ONE_REQUEST_TEXT: _text_baseline,
    }
)
"""The tools' own exchanges, by id: what a caller passes beside the app's own table."""

__all__ = [
    "FALLBACK_WARNING",
    "ONE_REQUEST_REVIEW",
    "ONE_REQUEST_TEXT",
    "TOOL_EXCHANGES",
    "OneRequestExchange",
]
