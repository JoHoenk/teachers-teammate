"""The exchange, seen as the corrector the pipeline and the evaluation tools already run.

The pipeline asks a :class:`~teachers_teammate.interfaces.Corrector` for a
:class:`~teachers_teammate.domain.proofreading.result.CorrectionOutcome`; the exchange answers
with an :class:`~.exchanges.base.ExchangeResult`.  :class:`ExchangeCorrector` is the one adapter
between the two, so the stage builder, ``ChunkingCorrector`` (which splits a long text by
:meth:`ExchangeCorrector.max_text_chars`) and the evaluation tools do not know there is a new
shape underneath.  The review it returns is the exchange's own, unchanged: the edit-based review
whose offsets are in the plain text of the transcription.

The three functions beside it answer what a run sends without sending anything:
:func:`exchange_identity` is the cache-key part, :func:`exchange_prompts` is what the dialog and
*What is sent* show, and :func:`exchange_cost` is what the time estimate is worked out from.
"""

from __future__ import annotations

from collections.abc import Callable
import hashlib
from typing import TYPE_CHECKING

from ...domain.correction_prompts import PROMPT_VERSION
from ...domain.engine_specs import ProofreadSpec
from ...domain.proofreading.result import (
    CorrectionOutcome,
    ExchangeCost,
    StepName,
    stored_exchange_id,
)
from ...domain.request_figures import RequestFigures
from ...domain.request_profile import RequestProfile
from ...domain.stages import Stage
from ...exceptions import StageError, StageErrorKind
from ...interfaces import Corrector
from ...texts.review import (
    EXPLANATIONS_MISSING,
    PROOFREADING_FAILED,
    PROOFREADING_NO_ANSWER,
    UNCLEAR_FAILED,
)
from ..ports import ModelPort, NotationReader
from ._exchanges import Exchange, ProofreadContext, build_exchange

if TYPE_CHECKING:
    from ...domain.formatted_text import TextFormat

_PARTIAL_WARNINGS: frozenset[str] = frozenset({EXPLANATIONS_MISSING, UNCLEAR_FAILED})
"""The warnings of the steps whose failure costs part of the answer instead of the file."""


class ExchangeCorrector(Corrector):
    """A :class:`~teachers_teammate.interfaces.Corrector` that proofreads through an exchange."""

    def __init__(
        self,
        exchange: Exchange,
        *,
        spec: ProofreadSpec | None = None,
        on_figures: Callable[[RequestFigures], None] | None = None,
    ) -> None:
        self._exchange = exchange
        self._spec = spec or ProofreadSpec()
        self._on_figures = on_figures

    @property
    def exchange(self) -> Exchange:
        """Return the exchange this corrector runs."""
        return self._exchange

    def _context(self, language: str, text_format: TextFormat) -> ProofreadContext:
        """Return what the exchange needs besides the text."""
        return ProofreadContext(
            language=language,
            explanation_language=self._spec.explanation_language,
            level=self._spec.level,
            teacher_notes=self._spec.teacher_notes,
            text_format=text_format,
            profile=self._spec.profile,
            steps=self._spec.steps,
        )

    def correct(
        self, transcription: str, language: str, *, text_format: TextFormat
    ) -> CorrectionOutcome:
        """Return the proofread text, its review and what the teacher should know.

        An answer that cannot be used (the model added or dropped text, or answered twice with a
        remark around it) is an outcome with ``failed`` set: the source text and the reason.

        Raises:
            :exc:`~teachers_teammate.exceptions.StageError`: when a request never reached the
                model, so there was no answer to judge.
        """
        result = self._exchange.proofread(transcription, self._context(language, text_format))
        if self._on_figures is not None:
            for report in result.reports:
                self._on_figures(report.figures)
        warning = "\n".join(result.warnings) or None
        if result.failed:
            if any(report.failure == "transport" for report in result.reports):
                raise StageError(
                    warning or PROOFREADING_NO_ANSWER,
                    kind=StageErrorKind.PROVIDER,
                    stage=Stage.CORRECTION,
                )
            return CorrectionOutcome(
                text=transcription, review=None, warning=warning or PROOFREADING_FAILED, failed=True
            )
        return CorrectionOutcome(
            text=result.text,
            review=result.review,
            warning=warning,
            left_out=result.left_out,
            # A repaired answer is shorter than a complete one, like one whose step ② failed.
            fell_back=_partial(result.warnings) or result.left_out > 0,
        )

    def max_text_chars(self, language: str, *, text_format: TextFormat) -> int | None:
        """Return how many characters one request of the exchange can carry."""
        return self._exchange.max_text_chars(self._context(language, text_format))


def _partial(warnings: tuple[str, ...]) -> bool:
    """Whether step ② or ③ ended without its answer.

    The answer then lacks what that step was asked for, so it is shorter than a complete one:
    the speed sample of such a file would undercount the answer length and is dropped.  The
    exchange's own warnings say so; a failed request that a retry recovered does not count.
    """
    return any(warning in _PARTIAL_WARNINGS for warning in warnings)


class _NullPort:
    """A port that sends nothing: for asking an exchange what it asks and what it costs."""

    def ask_text(self, _req: object) -> object:
        """Refuse: nothing is sent to ask an exchange about itself."""
        raise RuntimeError("this port sends no request")

    def ask_structured(self, _req: object) -> object:
        """Refuse: nothing is sent to ask an exchange about itself."""
        raise RuntimeError("this port sends no request")

    def window(self) -> None:
        """Return ``None``: an exchange asked about itself has no window to check."""
        return None


class _NullNotation:
    """A notation reader that reads nothing: an exchange asked about itself gets no answer."""

    def pages(self, _pages: object, *, label_pages: bool = True) -> object:
        """Refuse: nothing is read to ask an exchange about itself."""
        del label_pages
        raise RuntimeError("this notation reader reads no answer")

    def normalize(self, _answer: str, *, text_format: object, source: str) -> str:
        """Refuse: nothing is read to ask an exchange about itself."""
        del text_format, source
        raise RuntimeError("this notation reader reads no answer")


def _exchange_of(exchange: str) -> Exchange:
    """Return the exchange *exchange* without a connection, for its prompts and its cost."""
    return build_exchange(
        exchange,
        _NullPort(),  # ty: ignore[invalid-argument-type]
        notation=_NullNotation(),  # ty: ignore[invalid-argument-type]
    )


def exchange_prompts(
    profile: RequestProfile, *, steps: tuple[StepName, ...], exchange: str = ""
) -> tuple[tuple[StepName, str], ...]:
    """Return the system prompts of *steps*, in step order.

    What the *Options…* dialog shows read-only and what *What is sent* lists, taken from the
    exchange itself so neither can drift from the requests.  *exchange* is an exchange's id;
    empty takes the one *profile* names.
    """
    return _exchange_of(exchange or profile.exchange.value).prompts(profile, steps=steps)


def exchange_identity(
    profile: RequestProfile, *, steps: tuple[StepName, ...], exchange: str = ""
) -> str:
    """Return what names this exchange's requests in a cache key.

    The exchange, the version of its fixed prompts, a hash of the system prompts of *steps* (so
    an edited prompt invalidates the stored results), and the model's request profile (which
    carries every temperature, the thinking and the sampling values).
    """
    prompts = exchange_prompts(profile, steps=steps, exchange=exchange)
    digest = hashlib.sha256("\n".join(text for _step, text in prompts).encode("utf-8")).hexdigest()
    own = exchange in ("", profile.exchange.value)
    return "|".join(
        [
            stored_exchange_id(profile.exchange) if own else exchange,
            f"prompts-{PROMPT_VERSION}",
            digest[:12],
            profile.fingerprint(),
        ]
    )


def exchange_cost(exchange: str) -> ExchangeCost:
    """Return what the exchange *exchange* names costs per page and per 100 words."""
    return _exchange_of(exchange).cost_model()


def build_exchange_corrector(
    port: ModelPort,
    *,
    notation: NotationReader,
    spec: ProofreadSpec | None = None,
    cut_off_tries: int = 1,
    clause_check: Callable[[str, str], bool] | None = None,
    on_figures: Callable[[RequestFigures], None] | None = None,
) -> ExchangeCorrector:
    """Return the corrector of the exchange *spec* names, on *port*.

    The port is the connection: an :class:`~.ollama_port.OllamaPort` for a local server, a
    :class:`~.langchain_port.LangChainPort` for an online provider, or a recording one in a test.
    """
    the_spec = spec or ProofreadSpec()
    exchange = build_exchange(
        the_spec.exchange_id,
        port,
        notation=notation,
        cut_off_tries=cut_off_tries,
        clause_check=clause_check,
    )
    return ExchangeCorrector(exchange, spec=the_spec, on_figures=on_figures)
