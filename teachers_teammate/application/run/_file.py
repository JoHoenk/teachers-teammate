"""One file through all pipeline stages: the stages in order, and the one way to report it.

The work of a stage is in its own module — ``_reading``, ``_proofreading``, ``_review`` — and
what they write is ``_output``.  This module builds them from :class:`FileProcessorDeps` and
turns every way out into a
:class:`~teachers_teammate.application.run._results.ProcessingResult`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
import logging
from pathlib import Path
import threading

from ...domain.formatted_text import TextFormat
from ...domain.task_text import Segment, locate
from ...domain.text import Text
from ...exceptions import FileSkipped, RunStoppedError, StageError, StageErrorKind
from ...messages import file_gone, input_read_failed, message_of
from ...texts import report as report_text
from ..engines import PageReadingService, ProofreadText, ScanPlaces
from ..ports import (
    DocumentWriter,
    Evaluator,
    InputReader,
    NameHider,
    OnOcrDoneFn,
    OnStageStartedFn,
    Reporter,
)
from ._freshness import CacheContext, CacheReconciliationService
from ._names import NameHiding
from ._output import OutputPlan, OutputTexts, OutputWriter
from ._preprocess import PreprocessService
from ._proofreading import CorrectionStage
from ._reading import ReadingStage
from ._results import ProcessingResult, Stopped
from ._review import ReviewStage
from ._samples import RunStatsCollector, StepSampler
from ._shared import StageShared, stage_error

_logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FileProcessorDeps:
    """Construction-time dependencies for :class:`FileProcessor`."""

    output_dir: Path
    language: str
    cache_service: CacheReconciliationService
    reader: InputReader
    """Reads what one file holds: the hash that keys the teacher's work on it, and its pages."""
    reporter: Reporter
    """Where the file's lines, its warnings and its failure go; a run words none of them."""
    writer: DocumentWriter
    """Writes the output files of this run: the Word document and the text files."""
    preprocess_service: PreprocessService
    page_reading: PageReadingService
    """Reads the prepared pages of a file: the run's engine, its notation and the lines' places."""
    correction: ProofreadText | None
    evaluation: Evaluator | None
    plan: OutputPlan
    """What the run writes beside each file, and how."""
    anonymizer: NameHider | None = None
    scan_places: ScanPlaces | None = None
    """Makes where the lines of a scan stand in the text read from it; ``None`` when the run
    keeps no places (switched off, or the built-in reader's models are not there)."""
    text_anonymizer: NameHider | None = None
    """Set to save the extracted text with personal data replaced as ``<name>_anonymized.txt``."""
    recognize: bool = True
    """Whether scans are read.  Off, a file that needs text recognition is skipped; text files,
    PDFs with a text layer and files whose recognised text is already stored are not."""
    stop_event: threading.Event | None = None
    on_ocr_done: OnOcrDoneFn | None = None
    on_stage_started: OnStageStartedFn | None = None
    stats: RunStatsCollector | None = None
    """Turns the requests of each step into a sample of how fast this machine is; ``None``
    when nothing measures the run (a test, a tool)."""


class FileProcessor:
    """Executes all pipeline stages for a single input file.

    Receives pre-built services and optional components; returns a
    :class:`ProcessingResult` to the coordinator for dispatch.
    """

    def __init__(self, config: FileProcessorDeps) -> None:
        shared = StageShared(
            reporter=config.reporter,
            sampler=StepSampler(config.stats),
            cache_service=config.cache_service,
            language=config.language,
            stop_event=config.stop_event,
            on_stage_started=config.on_stage_started,
        )
        self._shared = shared
        self._text_anonymizer = config.text_anonymizer
        self._correction = config.correction
        self._names = NameHiding(anonymizer=config.anonymizer, reporter=config.reporter)
        self._reading = ReadingStage(
            shared,
            preprocess_service=config.preprocess_service,
            page_reading=config.page_reading,
            scan_places=config.scan_places,
            recognize=config.recognize,
            on_ocr_done=config.on_ocr_done,
        )
        self._proofreading = CorrectionStage(
            shared, correction=config.correction, names=self._names
        )
        self._review = ReviewStage(shared, evaluation=config.evaluation, names=self._names)
        # One writer per processor, i.e. per run: the claims of its outputs span every file.
        self._reader = config.reader
        self._outputs = OutputWriter(
            output_dir=config.output_dir,
            writer=config.writer,
            plan=config.plan,
            text_anonymizer=config.text_anonymizer,
        )

    def process(self, file: Path) -> ProcessingResult:
        """Process *file* through all pipeline stages.

        Every stage reads the texts the document has *now*: the teacher's transcription where
        they fixed or checked it, their corrections where they apply to the stored answer.
        The machine's own texts stay in the cache untouched.

        One failure contract: a stage that could not do its work raises
        :exc:`~teachers_teammate.exceptions.StageError`, which ends this file with the message
        that says why — the stages before it keep what they stored, and the next file runs.  A
        file that is left out (:exc:`~teachers_teammate.exceptions.FileSkipped`) and one the
        teacher stopped (:class:`~teachers_teammate.application.run._results.Stopped`) are
        neither a success nor a failure.
        """
        return self._guarded(lambda: self._process(file))

    def read(self, file: Path) -> ProcessingResult | None:
        """Read *file* up to its transcription, and keep it; ``None`` when it was read.

        The reading pass of a run: nothing is proofread, and the reading is not announced as
        done, because the file's turn reads it from what this one stored and reports all of it.
        Otherwise the result is what its turn reports without reading it again: a failure, a
        file left out, or a stop.
        """
        return self._guarded(lambda: self._read_only(file))

    def _read_only(self, file: Path) -> None:
        """Read *file* up to its transcription; a way out of it raises."""
        self._reading.run(file, self._prepare_cache(file), announce=False)

    def _process(self, file: Path) -> ProcessingResult:
        """Run every stage of *file*; a way out of it raises (see :meth:`process`)."""
        reading = self._reading.run(file, self._prepare_cache(file))
        texts = reading.ctx.texts

        # The extracted text is anonymized once, and only when something asks for it: a
        # proofreading that is not served from the cache.  Without proofreading nothing
        # else would ask, so it runs here to fill the session cache the previews read.
        anonymized = self._names.lazy(texts.transcription.source)
        if self._correction is None and self._names.enabled and not self._shared.stopping():
            anonymized("")  # the anonymized text file, not one stage's request

        proofread = self._proofreading.run(
            file, texts, reading.preview_img, reading.ctx, anonymized
        )
        # Again: a new proofreading makes the teacher's corrections part not apply.
        texts = proofread.ctx.texts
        reviewed = self._review.run(file, texts, reading.preview_img, proofread=proofread)
        result = self._outputs.write(
            file,
            OutputTexts(
                texts.transcription.source,
                texts.corrected,
                reviewed.text,
                task=self._task_segments(proofread.ctx, texts.corrected, texts.format),
            ),
            reading.preview_img,
            reading.source_image,
            proofread.warnings + reviewed.warnings,
            text_format=texts.format,
            review=proofread.review,
            anonymized_transcription=self._names.reusable_text(anonymized, self._text_anonymizer),
        )
        return replace(result, answer_warning=proofread.stored_warning)

    def _guarded[T](self, work: Callable[[], T]) -> T | ProcessingResult:
        """Return what *work* returns, or the result each way out of a file ends in."""
        try:
            return work()
        except RunStoppedError:
            # A cancelled request that no stage turned into a result itself: nothing of that
            # step was stored, and the steps before it already are.
            return ProcessingResult.stopped_at()
        except Stopped as stopped:
            return stopped.result
        except FileSkipped as left_out:
            return ProcessingResult.left_out(message_of(left_out))
        except StageError as exc:
            self._shared.sampler.finish_sample(usable=False)  # a failed step's requests say nothing
            # The kind here, the message in the file's own row: a log line holds no document's
            # words, and a stage error's message can quote them.
            _logger.warning("%s stage failed (%s)", exc.stage or "pipeline", exc.kind)
            return ProcessingResult.failure(message_of(exc))

    # ── Stage helpers ─────────────────────────────────────────────────────

    @staticmethod
    def _task_segments(
        ctx: CacheContext, corrected: str, text_format: TextFormat
    ) -> tuple[Segment, ...]:
        """Return where the printed text stands in the plain *corrected* text, for the Word file.

        The corrected text has had the student's stretches changed, so the marks are matched in
        it again; nothing when the run leaves no text alone.
        """
        if not corrected or not (ctx.task_marks or ctx.not_task):
            return ()
        return locate(Text.parse(corrected, text_format).plain, ctx.task_marks, ctx.not_task)

    def _prepare_cache(self, file: Path) -> CacheContext:
        try:
            return self._shared.cache_service.prepare(
                file, source_hash=self._reader.content_hash(file)
            )
        except OSError as exc:
            if isinstance(exc, FileNotFoundError) and not self._reader.is_present(file):
                gone = file_gone()
                self._shared.reporter.status(report_text.file_skipped(str(gone)))
                raise FileSkipped(gone) from exc
            raise stage_error(input_read_failed, exc, StageErrorKind.STORAGE) from exc
