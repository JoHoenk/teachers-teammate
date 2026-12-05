"""The content-review stage: one file's corrected text reviewed, or the review a run stored."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path

from ...domain.anonymization import AnonymizationMap
from ...domain.document_texts import DocumentTexts
from ...domain.evaluation import EvaluationOutcome
from ...domain.performance_estimate import SpeedStep
from ...domain.run_events import StepSource, StepStarted
from ...domain.stages import Stage
from ...domain.text import text_of
from ...exceptions import RunStoppedError
from ...messages import Message, kind_of
from ..ports import Evaluator
from ._freshness import CacheContext
from ._names import NameHiding
from ._proofreading import Proofread
from ._results import Stopped, stopped_result
from ._shared import StageShared

_logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Reviewed:
    """What the review found: the reviewed text, and what is worth a warning about it."""

    text: str
    """The text the review wrote; ``""`` when it had nothing to say."""
    warnings: tuple[Message, ...] = ()
    """What the review could not do, or what it left unsaid."""


class ReviewStage:
    """Reviews the content of one file, or serves the review an earlier run stored."""

    def __init__(
        self, shared: StageShared, *, evaluation: Evaluator | None, names: NameHiding
    ) -> None:
        self._shared = shared
        self._evaluation = evaluation
        self._names = names

    def run(
        self,
        file: Path,
        texts: DocumentTexts,
        preview_img: str,
        *,
        proofread: Proofread,
    ) -> Reviewed:
        """Run the content review, or return the cached one.

        The review is made from the current corrected text — the teacher's where they changed
        it: it judges the student's content, which their corrections hardly change.

        *proofread* is what the review is made from, and what a file stopped here hands back
        with the stored correction, so its row keeps the explanations of the proofreading.
        """
        ctx = proofread.ctx
        corrected = texts.corrected
        if self._evaluation is None or not corrected:
            return Reviewed(text="")

        cache_state = ctx.state
        if cache_state.evaluation_done and cache_state.evaluation_text:
            self._shared.events(
                StepStarted(step=Stage.EVALUATION, source=StepSource.STORED, file=file)
            )
            return Reviewed(
                text=cache_state.evaluation_text, warnings=cache_state.evaluation_warnings
            )

        stored = cache_state.correction_done
        review, review_warnings = proofread.review, proofread.warnings

        def stopped() -> Stopped:
            return stopped_result(
                Stage.EVALUATION,
                preview_img=preview_img,
                transcription=texts.transcription,
                corrected=text_of(corrected, texts.format) if stored else None,
                answer_review=review if stored else None,
                answer_warnings=review_warnings if stored else (),
            )

        # Before the anonymization: it is a spaCy pass that a stop should not wait for.
        if self._shared.stopping():
            raise stopped()
        self._shared.events(StepStarted(step=Stage.EVALUATION, source=StepSource.RUN, file=file))
        # The proofread text has its real names back, so hide them again: the review may
        # run on an online service just like proofreading.
        text_for_evaluation, anon_map = self._names.hide(
            corrected, stage=Stage.EVALUATION, before_model=True
        )
        if self._shared.stopping():
            raise stopped()
        self._shared.sampler.begin_sample(SpeedStep.REVIEW)
        try:
            evaluation = self._evaluation.evaluate(
                text_for_evaluation,
                self._shared.language,
                text_format=texts.format,
            )
        except RunStoppedError as exc:
            raise stopped() from exc
        self._shared.sampler.finish_sample(
            words=len(text_for_evaluation.split()), usable=evaluation.warning is None
        )
        eval_text, eval_warnings = self._record_review(
            file, ctx, evaluation=evaluation, anon_map=anon_map
        )
        return Reviewed(text=eval_text, warnings=eval_warnings)

    def _record_review(
        self,
        file: Path,
        ctx: CacheContext,
        *,
        evaluation: EvaluationOutcome,
        anon_map: AnonymizationMap,
    ) -> tuple[str, tuple[Message, ...]]:
        """Give the review its names back, say what it left unsaid, and store it."""
        eval_text = self._names.restore(evaluation.text or "", anon_map, stage=Stage.EVALUATION)
        remarks = (evaluation.warning, self._names.left_hidden(eval_text, anon_map))
        eval_warnings = tuple(remark for remark in remarks if remark is not None)
        if eval_text:
            try:
                self._shared.cache_service.record_evaluation(
                    file,
                    ctx,
                    evaluation_text=eval_text,
                    evaluation_warnings=eval_warnings,
                    names_hidden=len(anon_map),
                )
            except OSError as exc:
                _logger.warning("Evaluation state of %s not saved: %s", file.name, kind_of(exc))
        return eval_text, eval_warnings
