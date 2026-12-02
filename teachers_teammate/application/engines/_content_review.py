"""The content review: one request about corrected text, over a connection to a model.

:class:`PortEvaluator` asks through a
:class:`~teachers_teammate.application.ports.ModelPort`, the same port
proofreading sends its steps over.  A local Ollama server and an online provider therefore get
exactly the same messages, and both report a cut-off answer the same way.  It implements
:class:`~teachers_teammate.interfaces.Evaluator`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

    from ...domain.formatted_text import TextFormat
    from ...domain.request_figures import RequestFigures
    from ...messages import Message
    from ..ports import ModelPort

from ...domain.context_budget import EVALUATION_ANSWER_TOKENS
from ...domain.evaluation import EvaluationOutcome
from ...domain.ocr_text import clean_llm_answer
from ...domain.proofreading.result import FailureKind
from ...domain.review_prompts import review_message, review_system
from ...interfaces import Evaluator
from ...settings_schema import DEFAULTS
from ...texts.review import TOO_LONG_FOR_REVIEW_WARNING, evaluation_failed
from ..ports import StepRequest


class PortEvaluator(Evaluator):
    """Asks the review prompt about corrected text, over the run's connection to a model."""

    def __init__(
        self,
        port: ModelPort,
        prompt: str = "",
        *,
        temperature: float = 0.0,
        think: bool | str = False,
        on_figures: Callable[[RequestFigures], None] | None = None,
    ) -> None:
        self._port = port
        self._prompt = prompt or DEFAULTS["evaluate_prompt"]
        self._temperature = temperature
        self._think = think
        self._on_figures = on_figures

    def evaluate(
        self, corrected: str, language: str, *, text_format: TextFormat
    ) -> EvaluationOutcome:
        answer = self._port.ask_text(
            StepRequest(
                step="review",
                system=review_system(self._prompt, text_format),
                user=review_message(language, corrected),
                temperature=self._temperature,
                think=self._think,
                # A review's answer is short and fixed, so the text gets the rest of the window:
                # a content review cannot be split into pieces the way proofreading can.
                answer_factor=0.0,
                answer_tokens=EVALUATION_ANSWER_TOKENS,
            )
        )
        if self._on_figures is not None:
            self._on_figures(answer.figures)
        if answer.failure:
            # A review is optional: one that could not be written is a warning on the file, and
            # the proofreading it was asked about is stored all the same.
            return EvaluationOutcome(
                warning=_warning_of(answer.failure, answer.error, answer.cause)
            )
        return EvaluationOutcome(text=clean_llm_answer(answer.raw))


def _warning_of(failure: FailureKind, error: str, cause: Message | None) -> str:
    """Return what a teacher is told about a review that did not come back whole.

    A request that never reached the model is worded here, as a review: the connection reports
    only what failed.  A cut-off answer says why it cannot be reviewed instead, and an answer the
    provider refused keeps the reason it gave.
    """
    if failure == "truncated":
        return TOO_LONG_FOR_REVIEW_WARNING
    if cause is not None:
        return evaluation_failed(cause)
    return error
