"""Unit tests for teachers_teammate.application.run._file."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
import json
import logging
import threading
from pathlib import Path
from typing import Any, cast
from unittest.mock import MagicMock

import pytest

from teachers_teammate.domain.language import Language
from teachers_teammate.messages import (
    MessageKey,
    detail,
    pdf_text_layer_page,
    review_does_not_fit,
    review_unmatched,
)
from teachers_teammate.domain.engine_specs import CORRECTIONS_ONLY, ProofreadSpec, steps_of
from teachers_teammate.domain.formatted_text import MARKDOWN, TextFormat
from teachers_teammate.domain.proofreading.edits import EditPart, edits
from teachers_teammate.domain.evaluation import EvaluationOutcome
from teachers_teammate.domain.proofreading.result import CorrectionOutcome
from teachers_teammate.domain.proofreading.review import CorrectionReview, EditNote, edit_note
from teachers_teammate.domain.pdf_text_layer import TextLayerFault
from teachers_teammate.domain.page_layout import LAYOUT_VERSION, PageReading, ReadLine
from teachers_teammate.domain.performance_estimate import SpeedStep
from teachers_teammate.domain.run_events import (
    Events,
    PlacingLines,
    ReadingDone,
    StepSource,
    StepStarted,
)
from teachers_teammate.domain.stages import ProgressStage, Stage
from teachers_teammate.domain.text import Text
from teachers_teammate.domain.teacher_work import text_identity
from teachers_teammate.application.engines import (
    ChunkingCorrector,
    ExchangeCorrector,
    PageReadingService,
    ProofreadText,
    ScanPlaces,
    TextFirstExchange,
)
from teachers_teammate.domain.request_figures import RequestFigures
from teachers_teammate.infrastructure.speed_store import FileSpeedStore
from teachers_teammate.application.run import RunStatsCollector, StepSampler
from teachers_teammate.domain.speed_records import RunSample, SampleKey
from teachers_teammate.domain.document_state import DocumentState, document_texts_of
from teachers_teammate.domain.text import text_of
from teachers_teammate.infrastructure.ocr_formats import OcrOutputPostprocessor
from teachers_teammate.infrastructure.document_writer import OutputFiles
from teachers_teammate.application.run._freshness import CacheContext
from teachers_teammate.application.run._preprocess import PreparedInput
from teachers_teammate.exceptions import (
    OCRError,
    RunStoppedError,
    StageError,
    StageErrorKind,
)
from teachers_teammate.application.ports import (
    Corrector,
    DocumentWriter,
    InputFile,
    NotationReader,
    PortAnswer,
    StepRequest,
)
from teachers_teammate.application.run._file import (
    FileProcessor,
    FileProcessorDeps,
)
from teachers_teammate.application.run._names import NameHiding
from teachers_teammate.application.run._output import OutputPlan
from teachers_teammate.texts import report as report_text
from teachers_teammate.texts.run import output_replaces_another
from tests.fakes.fake_page_reader import FakePagePreparer, FakePageReader
from tests.fakes.recorded_events import RecordedEvents
from tests.fakes.fake_port import FakePort, answer
from tests.fakes.fake_document_writer import FakeDocumentWriter
from tests.fakes.fake_input_reader import FakeInputReader

NOTATION = OcrOutputPostprocessor()
"""The notation reader a run reads a model's answer with."""


# ── Helpers ────────────────────────────────────────────────────────────────


def _source(text: Text | None) -> str:
    """The stored form of *text*, or ``""`` when the result carries none."""
    return "" if text is None else text.source


def _steps_per_page(steps: list[str], pages: int) -> list[tuple[str, ...]]:
    """The steps of a whole input as the first page's, which is what the stubs report."""
    return ([(tuple(steps)), *[() for _ in range(pages - 1)]]) if pages else []


@dataclass
class _StubReturns:
    """Return values for the mocked services built by `_make_processor`."""

    cache_ctx: CacheContext | None = None
    preprocess_return: (
        tuple[list[Path], list[str], Path | None, str | None] | PreparedInput | None
    ) = None
    ocr_return: list[str] = field(default_factory=lambda: ["extracted text"])
    ocr_lines: tuple[ReadLine, ...] = ()


def _make_state(
    *,
    ocr_done: bool = False,
    reading: str = "",
    correction_done: bool = False,
    answer_text: str = "",
    evaluation_done: bool = False,
    evaluation_text: str = "",
    preview_img: str = "",
    source_image: str = "",
) -> DocumentState:
    return DocumentState(
        schema_version=2,
        source_path="doc.png",
        source_hash="h",
        text_format="plain",
        ocr_done=ocr_done,
        reading=reading,
        correction_done=correction_done,
        answer_text=answer_text,
        evaluation_done=evaluation_done,
        evaluation_text=evaluation_text,
        page_images=[preview_img] if preview_img else [],
        source_image=source_image,
    )


def _make_ctx(state: DocumentState) -> CacheContext:
    return CacheContext(
        state=state,
        texts=document_texts_of(state, None, text_of),
        source_hash="h",
        ocr_prompt="Transcribe.",
        ocr_config_hash="ocr_h",
        correction_config_hash="corr_h",
        eval_config_hash="eval_h",
        preview_config_hash="prev_h",
    )


def _record_ocr(_file: Path, ctx: CacheContext, **kwargs: Any) -> CacheContext:
    layout = kwargs.get("layout", ())
    return _make_ctx(
        dataclasses.replace(
            ctx.state,
            ocr_done=True,
            reading=kwargs["reading"],
            text_format=kwargs.get("text_format", "plain"),
            reading_layout=[box.to_dict() for box in layout],
            layout_version=LAYOUT_VERSION if layout else 0,
            layout_source=text_identity(kwargs["reading"]) if layout else "",
        )
    )


def _record_correction(_file: Path, ctx: CacheContext, **kwargs: Any) -> CacheContext:
    return _make_ctx(
        dataclasses.replace(
            ctx.state,
            correction_done=True,
            answer_text=kwargs["answer_text"],
            answer_review=kwargs.get("answer_review"),
            answer_warnings=kwargs.get("answer_warnings", ()),
            answer_source_hash=text_identity(kwargs.get("source_text", "")),
        )
    )


def _record_evaluation(_file: Path, ctx: CacheContext, **kwargs: Any) -> CacheContext:
    return _make_ctx(
        dataclasses.replace(
            ctx.state, evaluation_done=True, evaluation_text=kwargs["evaluation_text"]
        )
    )


class _ListEvents:
    """The events a file's processing sends, and the lines they word, for assertions."""

    def __init__(self) -> None:
        self.events: list[Any] = []
        self.lines: list[str] = []

    def __call__(self, event: Any) -> None:
        self.events.append(event)
        self.lines.extend(line.text.strip() for line in report_text.lines(event))

    def of[T](self, kind: type[T]) -> list[T]:
        """Return every event of *kind*, in the order it came."""
        return [event for event in self.events if isinstance(event, kind)]


def _begun(events: _ListEvents | RecordedEvents) -> list[tuple[Path, ProgressStage | Stage]]:
    """Return the ``(file, step)`` of every step the run itself began, in order."""
    return [
        (event.file, event.step)
        for event in events.of(StepStarted)
        if event.source is StepSource.RUN and event.file is not None
    ]


def _make_processor(  # noqa: PLR0913  # one keyword per part a test varies
    tmp_path: Path,
    *,
    returns: _StubReturns | None = None,
    corrector: Corrector | MagicMock | None = None,
    evaluator: MagicMock | None = None,
    writer: DocumentWriter | None = None,
    write_docx: bool = True,
    stop_event: threading.Event | None = None,
    events: Events | None = None,
    notation: NotationReader | None = None,
    input_file: InputFile | None = None,
    input_dir: Path | None = None,
    recursive: bool = True,
    write_text: bool = False,
    docx_layout: str = "table",
    labels_language: str = "",
    **config_extras: Any,
) -> tuple[FileProcessor, MagicMock, MagicMock, FakePageReader]:
    returns = returns or _StubReturns()
    if isinstance(corrector, MagicMock) and isinstance(corrector.pieces.return_value, MagicMock):
        # A stand-in corrector sends any length in one request, as an online provider does.
        corrector.pieces.return_value = None
    cache_service = MagicMock()
    preprocess_service = MagicMock()
    page_reader = FakePageReader(texts=returns.ocr_return, lines=returns.ocr_lines)
    page_reading = PageReadingService(
        preparer=FakePagePreparer(),
        recipe=None,
        reader=page_reader,
        notation=notation or OcrOutputPostprocessor(),
        language=Language("English"),
        stop_event=stop_event,
    )

    default_state = _make_state()
    cache_ctx = returns.cache_ctx or _make_ctx(default_state)
    cache_service.prepare.return_value = cache_ctx
    cache_service.persist_preview_artifact.return_value = ("preview.png", cache_ctx)
    # The real service hands back the state it just wrote; the processor reads the texts from
    # there, so the fake records what it is given.
    cache_service.record_ocr.side_effect = _record_ocr
    cache_service.record_correction.side_effect = _record_correction
    cache_service.record_evaluation.side_effect = _record_evaluation

    preprocess_return = returns.preprocess_return or (
        [tmp_path / "img.png"],
        [],
        tmp_path / "img.png",
        None,
    )
    if isinstance(preprocess_return, PreparedInput):
        prepared = preprocess_return
    else:
        ocr_inputs, steps, source_image, text_hint = preprocess_return
        prepared = PreparedInput(
            ocr_inputs, _steps_per_page(steps, len(ocr_inputs)), source_image, text_hint, None
        )
    preprocess_service.preprocess_input.return_value = prepared
    events = events or _ListEvents()

    correction = (
        None
        if corrector is None
        else ProofreadText(
            cast(Corrector, corrector),
            config_extras.get("anonymizer"),
            "English",
            events=events,
            sampler=StepSampler(config_extras.get("stats")),
        )
    )
    cfg = FileProcessorDeps(
        output_dir=tmp_path / "output",
        language=Language("English"),
        cache_service=cache_service,
        preprocess_service=preprocess_service,
        page_reading=page_reading,
        correction=correction,
        evaluation=evaluator,
        input_file=input_file or FakeInputReader(),
        events=events,
        writer=writer or OutputFiles(),
        plan=OutputPlan(
            write_docx=write_docx,
            write_text=write_text,
            docx_layout=docx_layout,
            labels_language=labels_language,
            input_dir=input_dir,
            recursive=recursive,
        ),
        stop_event=stop_event,
        **config_extras,  # anonymizer, stats
    )
    (tmp_path / "output").mkdir(parents=True, exist_ok=True)
    fp = FileProcessor(cfg)
    return fp, cache_service, preprocess_service, page_reader


# ── Cache hit path ─────────────────────────────────────────────────────────


def test_cache_hit_restoring_preview_keeps_recorded_original_and_steps(tmp_path: Path) -> None:
    """
    Given  cached OCR whose preview image is missing but source_image, original_img and
           preprocess_steps are recorded
    When   process() re-persists the preview from source_image
    Then   the recorded original and steps are passed along instead of being reset
    """
    source_image = tmp_path / "page.png"
    source_image.write_bytes(b"png")
    state = dataclasses.replace(
        _make_state(ocr_done=True, reading="cached text", source_image=str(source_image)),
        original_images=[str(tmp_path / "doc_original.png")],
        preprocess_steps=["grayscale"],
    )
    ctx = _make_ctx(state)
    file = tmp_path / "doc.png"
    file.write_bytes(b"data")

    fp, cache_svc, _, _ = _make_processor(tmp_path, returns=_StubReturns(cache_ctx=ctx))
    fp.process(file)

    cache_svc.persist_preview_artifact.assert_called_once_with(
        file,
        ctx,
        source_image,
        original_paths=[tmp_path / "doc_original.png"],
        preprocess_steps=["grayscale"],
    )


@pytest.mark.criterion("Batch_OCR_Processing_Gone_Page_Fails_Its_File")
def test_cache_hit_without_its_page_uses_the_stored_text(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """
    Given  cached OCR whose preview image is missing, and whose source page is gone too
    When   process() tries to store the preview again
    Then   the stored text is used, and no warning is logged
    """
    state = _make_state(
        ocr_done=True, reading="cached text", source_image=str(tmp_path / "gone.png")
    )
    ctx = _make_ctx(state)
    file = tmp_path / "doc.png"
    file.write_bytes(b"data")
    fp, cache_svc, _, _ = _make_processor(
        tmp_path, returns=_StubReturns(cache_ctx=ctx), write_docx=False
    )
    cache_svc.persist_preview_artifact.side_effect = FileNotFoundError("gone")

    result = fp.process(file)

    assert result.ok
    assert not [record for record in caplog.records if record.levelname == "WARNING"]


@pytest.mark.criterion("Batch_OCR_Processing_Gone_Page_Fails_Its_File")
def test_a_prepared_page_that_is_gone_fails_the_file(tmp_path: Path) -> None:
    """
    Given  a file whose prepared page is gone when its preview is stored
    When   process() is called
    Then   the file fails with the reason, and nothing is read
    """
    file = tmp_path / "doc.png"
    file.write_bytes(b"data")
    fp, cache_svc, _, ocr_svc = _make_processor(tmp_path)
    cache_svc.persist_preview_artifact.side_effect = FileNotFoundError("gone")

    result = fp.process(file)

    assert not result.ok
    assert result.message is not None
    assert result.message.key is MessageKey.PREVIEW_SAVE_FAILED
    assert ocr_svc.calls == []


@pytest.mark.criterion("Config_Aware_Cache_Reuse_Unchanged_Run_Asks_Nothing_Again")
def test_cache_hit_skips_ocr_and_returns_cached_text(tmp_path: Path) -> None:
    """
    Given  a file whose OCR is already cached (ocr_done=True, reading non-empty)
    When   process() is called
    Then   OCR stage is skipped and the cached reading is returned in the result tuple
    """
    state = _make_state(ocr_done=True, reading="cached text", preview_img="p.png")
    ctx = _make_ctx(state)
    file = tmp_path / "doc.png"
    file.write_bytes(b"data")

    fp, _, preprocess_svc, ocr_svc = _make_processor(tmp_path, returns=_StubReturns(cache_ctx=ctx))
    result = fp.process(file)

    assert result.ok is True
    assert _source(result.transcription) == "cached text"
    preprocess_svc.preprocess_input.assert_not_called()
    assert ocr_svc.calls == []


def test_cache_hit_says_the_reading_is_done(tmp_path: Path) -> None:
    """
    Given  a cached file, whose pages are not read again
    When   process() is called
    Then   one ReadingDone event names the file, and no page was read now
    """
    state = _make_state(ocr_done=True, reading="text", preview_img="p.png")
    ctx = _make_ctx(state)
    file = tmp_path / "doc.png"
    file.write_bytes(b"data")
    events = RecordedEvents()

    fp, _, _, _ = _make_processor(tmp_path, returns=_StubReturns(cache_ctx=ctx), events=events)
    fp.process(file)

    assert [(event.file, event.pages) for event in events.of(ReadingDone)] == [(file, 0)]


# ── Error paths ────────────────────────────────────────────────────────────


def test_oserror_on_prepare_returns_false(tmp_path: Path) -> None:
    """
    Given  cache_service.prepare raises OSError
    When   process() is called
    Then   result is (False, 'Could not read input file: ...', '', '', '', '')
    """
    file = tmp_path / "doc.png"
    fp, cache_svc, _, _ = _make_processor(tmp_path)
    cache_svc.prepare.side_effect = OSError("file not found")

    result = fp.process(file)

    assert result.ok is False
    assert "Could not read input file" in str(result.message)
    assert (
        result.preview_img
        == _source(result.transcription)
        == _source(result.corrected)
        == result.evaluation_text
        == ""
    )


def test_a_file_that_is_gone_is_skipped_not_failed(tmp_path: Path) -> None:
    """
    Given  a queued file that was deleted before its turn
    When   process() is called
    Then   the file is skipped, not failed, and nothing else ran
    """
    doc = tmp_path / "doc.png"
    fp, cache_svc, _, _ = _make_processor(tmp_path, input_file=FakeInputReader(gone=[doc]))
    cache_svc.prepare.side_effect = FileNotFoundError("gone")

    result = fp.process(doc)

    assert result.skipped is True
    assert result.ok is False
    assert str(result.message) == "The file is no longer there."


def test_a_missing_file_other_than_the_input_fails_the_document(tmp_path: Path) -> None:
    """
    Given  an input file that is there, and a preparation that finds another file missing
    When   process() is called
    Then   the document fails with the cause; it is not reported as gone
    """
    fp, cache_svc, _, _ = _make_processor(tmp_path)
    doc = tmp_path / "doc.png"
    doc.write_bytes(b"png")
    cache_svc.prepare.side_effect = FileNotFoundError("model.onnx")

    result = fp.process(doc)

    assert result.skipped is False
    assert result.ok is False
    assert "model.onnx" in str(result.message)


def test_preprocessing_failure_returns_false(tmp_path: Path) -> None:
    """
    Given  preprocess_service.preprocess_input raises an exception
    When   process() is called
    Then   result is (False, 'Preprocessing failed: ...', '', '', '', '')
    """
    file = tmp_path / "doc.png"
    fp, _, preprocess_svc, _ = _make_processor(tmp_path)
    preprocess_svc.preprocess_input.side_effect = RuntimeError("corrupt image")

    result = fp.process(file)

    assert result.ok is False
    assert "Preprocessing failed" in str(result.message)
    assert (
        result.preview_img
        == _source(result.transcription)
        == _source(result.corrected)
        == result.evaluation_text
        == ""
    )


def test_persist_preview_oserror_returns_false(tmp_path: Path) -> None:
    """
    Given  cache_service.persist_preview_artifact raises OSError
    When   process() is called
    Then   result is (False, 'Could not persist preview image: ...', ...)
    """
    file = tmp_path / "doc.png"
    fp, cache_svc, _, _ = _make_processor(tmp_path)
    cache_svc.persist_preview_artifact.side_effect = OSError("disk full")

    result = fp.process(file)

    assert result.ok is False
    assert "Could not persist preview image" in str(result.message)


# ── Stop event ─────────────────────────────────────────────────────────────


def test_stop_event_before_ocr_returns_stopped(tmp_path: Path) -> None:
    """
    Given  stop_event is already set before OCR begins
    When   process() is called
    Then   the file is stopped (not failed) before the text was read and OCR is not run
    """
    file = tmp_path / "doc.png"
    stop = threading.Event()
    stop.set()

    fp, _cache_svc, _, ocr_svc = _make_processor(tmp_path, stop_event=stop)
    result = fp.process(file)

    assert result.stopped is True
    assert result.ok is False
    assert result.message is None
    assert result.stopped_stage == "ocr"
    assert _source(result.transcription) == ""
    assert _source(result.corrected) == ""
    assert result.evaluation_text == ""
    assert ocr_svc.calls == []


def test_stop_during_ocr_request_returns_stopped(tmp_path: Path) -> None:
    """
    Given  the OCR stage raises RunStoppedError because "Stop now" cut the request off
    When   process() is called
    Then   the file is stopped before recognition, with the preview kept, and nothing is stored
    """
    fp, cache_svc, _, ocr_svc = _make_processor(tmp_path)
    ocr_svc.error = RunStoppedError()

    result = fp.process(tmp_path / "doc.png")

    assert result.stopped is True
    assert result.message is None
    assert result.stopped_stage == "ocr"
    assert result.preview_img == "preview.png"
    cache_svc.record_ocr.assert_not_called()


def test_stop_after_ocr_without_proofreading_still_completes(tmp_path: Path) -> None:
    """
    Given  recognition only (no corrector) and stop_event set while OCR was running
    When   process() is called
    Then   the file is a success: every step the run asked for was done
    """
    file = tmp_path / "doc.png"
    stop = threading.Event()

    def set_stop_after_ocr(file: Path, ctx: CacheContext, **kwargs: Any) -> CacheContext:
        stop.set()
        return _record_ocr(file, ctx, **kwargs)

    fp, cache_svc, _, _ = _make_processor(tmp_path, stop_event=stop)
    cache_svc.record_ocr.side_effect = set_stop_after_ocr

    result = fp.process(file)

    assert result.ok is True
    assert result.stopped is False
    assert _source(result.transcription) == "extracted text"


def test_stop_after_ocr_skips_proofreading_and_keeps_the_text(tmp_path: Path) -> None:
    """
    Given  a corrector and stop_event set after OCR finished
    When   process() is called
    Then   the file is stopped before proofreading, carries the stored text, and the corrector
           is never asked
    """
    stop = threading.Event()
    corrector = MagicMock()

    def set_stop_after_ocr(file: Path, ctx: CacheContext, **kwargs: Any) -> CacheContext:
        stop.set()
        return _record_ocr(file, ctx, **kwargs)

    fp, cache_svc, _, _ = _make_processor(tmp_path, stop_event=stop, corrector=corrector)
    cache_svc.record_ocr.side_effect = set_stop_after_ocr

    result = fp.process(tmp_path / "doc.png")

    assert result.stopped is True
    assert result.message is None
    assert result.stopped_stage == "correction"
    assert _source(result.transcription) == "extracted text"
    assert _source(result.corrected) == ""
    corrector.correct.assert_not_called()


def test_a_failed_proofreading_is_a_failure_even_when_stop_was_pressed(tmp_path: Path) -> None:
    """
    Given  a corrector that fails for its own reason while "Stop now" was pressed
    When   process() is called
    Then   the failure is not turned into a stop (only RunStoppedError says the stop cut the
           request off), and nothing is stored as a correction
    """
    stop = threading.Event()
    corrector = MagicMock()

    def correct(*_args: object, **_kwargs: object) -> CorrectionOutcome:
        stop.set()
        raise StageError(
            detail("Correction failed"), kind=StageErrorKind.PROVIDER, stage="correction"
        )

    corrector.correct.side_effect = correct
    fp, cache_svc, _, _ = _make_processor(tmp_path, stop_event=stop, corrector=corrector)

    result = fp.process(tmp_path / "doc.png")

    assert result.stopped is False
    assert result.ok is False
    assert str(result.message) == "Correction failed"
    cache_svc.record_correction.assert_not_called()


def test_proofreading_raising_run_stopped_is_stopped(tmp_path: Path) -> None:
    """
    Given  a corrector that raises RunStoppedError
    When   process() is called
    Then   the file is stopped before proofreading
    """
    corrector = MagicMock()
    corrector.correct.side_effect = RunStoppedError
    fp, cache_svc, _, _ = _make_processor(tmp_path, corrector=corrector)

    result = fp.process(tmp_path / "doc.png")

    assert result.stopped is True
    assert _source(result.transcription) == "extracted text"
    cache_svc.record_correction.assert_not_called()


def test_stop_before_review_keeps_the_stored_proofreading(tmp_path: Path) -> None:
    """
    Given  proofreading finished and was stored, then "Stop now" is pressed
    When   process() reaches the review
    Then   the file is stopped before the review and still carries the proofread text
    """
    stop = threading.Event()
    evaluator = MagicMock()
    corrector = MagicMock()

    def correct(*_args: object, **_kwargs: object) -> CorrectionOutcome:
        stop.set()
        return CorrectionOutcome("proofread")

    corrector.correct.side_effect = correct
    fp, cache_svc, _, _ = _make_processor(
        tmp_path, stop_event=stop, corrector=corrector, evaluator=evaluator
    )
    cache_svc.record_correction.return_value = _make_ctx(
        _make_state(correction_done=True, answer_text="proofread")
    )

    result = fp.process(tmp_path / "doc.png")

    assert result.stopped is True
    assert result.message is None
    assert result.stopped_stage == "evaluation"
    assert _source(result.corrected) == "proofread"
    evaluator.evaluate.assert_not_called()


def test_review_cut_off_by_stop_is_stopped_and_not_stored(tmp_path: Path) -> None:
    """
    Given  the evaluator is cut off by "Stop now" (it raises RunStoppedError)
    When   process() is called
    Then   the file is stopped at the review and no evaluation is stored
    """
    corrector = MagicMock()
    corrector.correct.return_value = CorrectionOutcome("proofread")
    evaluator = MagicMock()
    evaluator.evaluate.side_effect = RunStoppedError
    fp, cache_svc, _, _ = _make_processor(tmp_path, corrector=corrector, evaluator=evaluator)
    cache_svc.record_correction.return_value = _make_ctx(
        _make_state(correction_done=True, answer_text="proofread")
    )

    result = fp.process(tmp_path / "doc.png")

    assert result.stopped is True
    assert result.message is None
    assert result.stopped_stage == "evaluation"
    cache_svc.record_evaluation.assert_not_called()


def test_a_file_stopped_at_the_review_keeps_the_stored_review_and_warning(
    tmp_path: Path,
) -> None:
    """
    Given  a stored proofreading with a review and a warning, then "Stop now" at the review
    When   process() is called
    Then   the stopped result carries the correction, its review and its warning, so the row
           keeps its badge and explanations
    """
    review = CorrectionReview(
        edits=(
            EditNote(
                id=1,
                parts=(EditPart(raw_start=0, raw_end=1, original="a", corrected="b"),),
                sentences=(0,),
                category="grammar",
                explanation="why",
            ),
        )
    )
    corrector = MagicMock()
    corrector.correct.return_value = CorrectionOutcome(
        "proofread", review, (detail("only corrections"),)
    )
    evaluator = MagicMock()
    evaluator.evaluate.side_effect = RunStoppedError
    fp, cache_svc, _, _ = _make_processor(tmp_path, corrector=corrector, evaluator=evaluator)
    cache_svc.record_correction.return_value = _make_ctx(
        _make_state(correction_done=True, answer_text="proofread")
    )

    result = fp.process(tmp_path / "doc.png")

    assert result.stopped is True
    assert _source(result.corrected) == "proofread"
    assert result.answer_review == review
    assert result.answer_warnings == (detail("only corrections"),)


def test_a_stop_before_proofreading_does_not_wait_for_the_anonymizer(tmp_path: Path) -> None:
    """
    Given  "Stop now" pressed while the text was being read, and anonymization on
    When   process() is called
    Then   the file is stopped before proofreading without running the (slow) anonymizer
    """
    stop = threading.Event()
    corrector = MagicMock()
    anonymizer = MagicMock()
    fp, _, _, ocr = _make_processor(
        tmp_path, stop_event=stop, corrector=corrector, anonymizer=anonymizer
    )

    ocr.on_read = lambda _page: stop.set()

    result = fp.process(tmp_path / "doc.png")

    assert result.stopped is True
    assert result.stopped_stage == "correction"
    anonymizer.anonymize.assert_not_called()
    corrector.correct.assert_not_called()


def test_a_stop_before_the_review_does_not_anonymize_for_it(tmp_path: Path) -> None:
    """
    Given  "Stop now" pressed while proofreading ran, and anonymization on
    When   process() reaches the review
    Then   the file is stopped before the review and the anonymizer ran only for proofreading
    """
    stop = threading.Event()
    corrector = MagicMock()
    corrector.correct.side_effect = lambda *_a, **_k: (stop.set(), CorrectionOutcome("done"))[1]
    evaluator = MagicMock()
    anonymizer = MagicMock()
    anonymizer.anonymize.side_effect = lambda text: (text, {})
    fp, cache_svc, _, _ = _make_processor(
        tmp_path, stop_event=stop, corrector=corrector, evaluator=evaluator, anonymizer=anonymizer
    )
    cache_svc.record_correction.return_value = _make_ctx(
        _make_state(correction_done=True, answer_text="done")
    )

    result = fp.process(tmp_path / "doc.png")

    assert result.message is None
    assert result.stopped_stage == "evaluation"
    assert anonymizer.anonymize.call_count == 1
    evaluator.evaluate.assert_not_called()


def test_the_anonymizer_pre_pass_is_skipped_when_stopping(tmp_path: Path) -> None:
    """
    Given  no proofreading, anonymization on and "Stop now" pressed while the text was read
    When   process() is called
    Then   the pre-pass that only fills the preview cache does not run
    """
    stop = threading.Event()
    anonymizer = MagicMock()
    fp, _, _, ocr = _make_processor(tmp_path, stop_event=stop, anonymizer=anonymizer)
    ocr.on_read = lambda _page: stop.set()

    fp.process(tmp_path / "doc.png")

    anonymizer.anonymize.assert_not_called()


# ── Text input path ────────────────────────────────────────────────────────


@pytest.mark.criterion("TXT_Ingestion_Without_OCR_Text_File_Is_Taken_As_It_Is")
def test_text_input_skips_ocr_stage(tmp_path: Path) -> None:
    """
    Given  preprocess_service returns a raw_text_hint (text input, not image)
    When   process() is called
    Then   the run's engine is not asked and the hint text is used
    """
    file = tmp_path / "doc.txt"
    preprocess_return = ([], [], None, "plain text content")
    fp, _, _, ocr_svc = _make_processor(
        tmp_path, returns=_StubReturns(preprocess_return=preprocess_return)
    )

    result = fp.process(file)

    assert result.ok is True
    assert _source(result.transcription) == "plain text content"
    assert ocr_svc.calls == []


def test_pdf_text_layer_skips_ocr_and_reports_embedded_text(tmp_path: Path) -> None:
    """
    Given  preprocess_service returns the embedded text of a PDF (text_origin="pdf_text_layer")
    When   process() is called
    Then   OCR is not run and the status line says embedded PDF text was used
    """
    events = _ListEvents()
    prepared = PreparedInput(
        [], [], tmp_path / "page.png", "typed worksheet text", "pdf_text_layer"
    )
    fp, _, _, ocr_svc = _make_processor(
        tmp_path, returns=_StubReturns(preprocess_return=prepared), events=events
    )

    result = fp.process(tmp_path / "doc.pdf")

    assert result.ok is True
    assert _source(result.transcription) == "typed worksheet text"
    assert ocr_svc.calls == []
    assert "→ Embedded PDF text used (OCR skipped)" in events.lines


def test_pdf_text_layer_fallback_reports_reason_before_ocr(tmp_path: Path) -> None:
    """
    Given  a PDF whose text layer was rejected (text_layer_note set)
    When   process() is called
    Then   the status line names the reason and OCR runs
    """
    events = _ListEvents()
    prepared = PreparedInput(
        [tmp_path / "page.png"],
        [],
        tmp_path / "page.png",
        None,
        None,
        pdf_text_layer_page(2, TextLayerFault.IMAGES),
    )
    fp, _, _, ocr_svc = _make_processor(
        tmp_path,
        returns=_StubReturns(preprocess_return=prepared, ocr_return=["scanned"]),
        events=events,
    )

    result = fp.process(tmp_path / "doc.pdf")

    assert result.ok is True
    assert len(ocr_svc.calls) == 1
    assert "→ PDF page 2: contains images (scanned or pasted) — using OCR" in events.lines


# ── Fresh OCR ─────────────────────────────────────────────────────────────


def test_fresh_ocr_single_page(tmp_path: Path) -> None:
    """
    Given  a fresh file with a single OCR page result
    When   process() is called
    Then   reading equals the single-page text without any page prefix
    """
    file = tmp_path / "doc.png"
    fp, _, _, _ = _make_processor(tmp_path, returns=_StubReturns(ocr_return=["hello world"]))

    result = fp.process(file)

    assert result.ok is True
    assert _source(result.transcription) == "hello world"


@pytest.mark.criterion("Batch_OCR_Processing_Pages_Of_A_Pdf_Become_One_Text")
def test_fresh_ocr_multi_page_joins_with_prefix(tmp_path: Path) -> None:
    """
    Given  a fresh file with two OCR pages
    When   process() is called
    Then   reading contains 'Page 1:' and 'Page 2:' prefixes
    """
    file = tmp_path / "doc.png"
    fp, _, _, _ = _make_processor(
        tmp_path, returns=_image_returns(tmp_path, [], pages=2, ocr_pages=["first", "second"])
    )

    result = fp.process(file)

    assert result.ok is True
    assert "Page 1:" in _source(result.transcription)
    assert "Page 2:" in _source(result.transcription)
    assert "first" in _source(result.transcription)
    assert "second" in _source(result.transcription)


def test_fresh_ocr_error_returns_false(tmp_path: Path) -> None:
    """
    Given  the engine fails the page with the reading stage's error
    When   process() is called
    Then   the file fails with that sentence and carries no texts
    """
    file = tmp_path / "doc.png"
    fp, _, _, ocr_svc = _make_processor(tmp_path)
    ocr_svc.error = StageError(
        detail("OCR model timed out"), kind=StageErrorKind.ENGINE, stage="ocr"
    )

    result = fp.process(file)

    assert result.ok is False
    assert str(result.message) == "OCR model timed out"
    assert (
        _source(result.transcription) == _source(result.corrected) == result.evaluation_text == ""
    )


def test_empty_ocr_response_returns_false(tmp_path: Path) -> None:
    """
    Given  the engine answers the page with an empty string
    When   process() is called
    Then   result is (False, 'Empty response from OCR model.', ...)
    """
    file = tmp_path / "doc.png"
    fp, _, _, _ = _make_processor(tmp_path, returns=_StubReturns(ocr_return=[""]))

    result = fp.process(file)

    assert result.ok is False
    assert str(result.message) == "Empty response from OCR model."


# ── Correction ─────────────────────────────────────────────────────────────


@pytest.mark.criterion("Config_Aware_Cache_Reuse_Unchanged_Run_Asks_Nothing_Again")
def test_correction_cache_hit_skips_corrector(tmp_path: Path) -> None:
    """
    Given  correction_done=True and non-empty answer_text in cached state
    When   process() is called
    Then   corrector.correct is NOT called and cached text appears in the result
    """
    state = _make_state(
        ocr_done=True,
        reading="raw",
        correction_done=True,
        answer_text="corrected cached",
        preview_img="p.png",
    )
    ctx = _make_ctx(state)
    ctx_after_ocr = _make_ctx(state)

    corrector = MagicMock()
    file = tmp_path / "doc.png"
    fp, cache_svc, _, _ = _make_processor(
        tmp_path, returns=_StubReturns(cache_ctx=ctx), corrector=corrector
    )
    cache_svc.record_ocr.return_value = ctx_after_ocr

    result = fp.process(file)

    assert result.ok is True
    assert _source(result.corrected) == "corrected cached"
    corrector.correct.assert_not_called()


def test_fresh_correction_calls_corrector_and_records(tmp_path: Path) -> None:
    """
    Given  correction_done=False and a corrector is provided
    When   process() is called
    Then   corrector.correct is called and the result appears as answer_text
    """
    corrector = MagicMock()
    corrector.correct.return_value = CorrectionOutcome("freshly corrected")
    file = tmp_path / "doc.png"

    fp, cache_svc, _, _ = _make_processor(tmp_path, corrector=corrector)
    updated_ctx = _make_ctx(_make_state(correction_done=True, answer_text="freshly corrected"))
    cache_svc.record_correction.return_value = updated_ctx

    result = fp.process(file)

    assert result.ok is True
    assert _source(result.corrected) == "freshly corrected"
    corrector.correct.assert_called_once()


def test_fallback_warning_is_stored_with_the_correction(tmp_path: Path) -> None:
    """
    Given  a corrector that fell back to corrections only and says why
    When   process() is called
    Then   the warning is shown now and handed to the cache with the correction
    """
    corrector = MagicMock()
    corrector.correct.return_value = CorrectionOutcome("fixed", None, (detail("no explanations"),))
    fp, cache_svc, _, _ = _make_processor(tmp_path, corrector=corrector)
    cache_svc.record_correction.return_value = _make_ctx(
        _make_state(correction_done=True, answer_text="fixed")
    )

    result = fp.process(tmp_path / "doc.png")

    assert result.answer_warnings == (detail("no explanations"),)
    assert cache_svc.record_correction.call_args.kwargs["answer_warnings"] == (
        detail("no explanations"),
    )


def test_cached_correction_replays_its_stored_warning(tmp_path: Path) -> None:
    """
    Given  a cached correction that was produced by the fallback and stored its warning
    When   process() is called again
    Then   the corrector is not asked again and the warning still reaches the result
    """
    state = dataclasses.replace(
        _make_state(
            ocr_done=True,
            reading="raw",
            correction_done=True,
            answer_text="fixed",
            preview_img="p.png",
        ),
        answer_warnings=(detail("no explanations"),),
    )
    corrector = MagicMock()
    fp, cache_svc, _, _ = _make_processor(
        tmp_path, returns=_StubReturns(cache_ctx=_make_ctx(state)), corrector=corrector
    )
    cache_svc.record_ocr.return_value = _make_ctx(state)

    result = fp.process(tmp_path / "doc.png")

    corrector.correct.assert_not_called()
    assert result.answer_warnings == (detail("no explanations"),)


def test_a_cached_review_that_no_longer_fits_is_dropped_and_left_stored(tmp_path: Path) -> None:
    """
    Given  a stored proofreading whose review quotes a word the transcription no longer holds
    When   process() serves that answer from the cache
    Then   the corrected text is written, the explanations are dropped with a warning, and
           nothing is written over the stored review
    """
    made_from = "Der braune Hund bellt laut."
    review = CorrectionReview(
        edits=(
            edit_note(
                edits(made_from, "Der bunte Hund bellt laut.")[0],
                category="word_choice",
                explanation="Farbe.",
            ),
        )
    )
    state = dataclasses.replace(
        _make_state(
            ocr_done=True,
            reading="Der bunte Hund bellt laut.",  # the transcription it was made from is gone
            correction_done=True,
            answer_text="Der bunte Hund bellt laut.",
        ),
        answer_review=review.to_dict(),
    )
    writer = FakeDocumentWriter()
    fp, cache_svc, _, _ = _make_processor(
        tmp_path,
        returns=_StubReturns(cache_ctx=_make_ctx(state)),
        corrector=MagicMock(),
        writer=writer,
    )

    result = fp.process(tmp_path / "doc.png")

    assert result.ok is True
    assert _source(result.corrected) == "Der bunte Hund bellt laut."
    assert result.answer_review is None
    assert result.answer_warnings == (review_does_not_fit(),)
    assert writer.written[0].review is None
    cache_svc.record_correction.assert_not_called()


def test_personal_data_left_hidden_is_stored_with_the_correction(tmp_path: Path) -> None:
    """
    Given  a proofreading that gave back a stand-in the run could not put back
    When   process() is called
    Then   the warning is shown now and handed to the cache, so a later run replays it
    """
    corrector = MagicMock()
    corrector.correct.return_value = CorrectionOutcome("Hallo PERSON_1.")
    anonymizer = MagicMock()
    anonymizer.anonymize.side_effect = lambda text: (text, {"[PERSON_1]": "Anna"})
    anonymizer.restore.side_effect = lambda text, mapping: text
    fp, cache_svc, _, _ = _make_processor(tmp_path, corrector=corrector, anonymizer=anonymizer)
    cache_svc.record_correction.return_value = _make_ctx(
        _make_state(correction_done=True, answer_text="Hallo PERSON_1.")
    )

    result = fp.process(tmp_path / "doc.png")

    assert any("[PERSON_1]" in str(said) for said in result.answer_warnings)
    assert cache_svc.record_correction.call_args.kwargs["answer_warnings"] == result.answer_warnings


def test_cached_evaluation_replays_its_stored_warning(tmp_path: Path) -> None:
    """
    Given  a cached content review that stored a warning
    When   process() is called again
    Then   the evaluator is not asked again and the warning still reaches the result
    """
    state = dataclasses.replace(
        _make_state(
            ocr_done=True,
            reading="raw",
            correction_done=True,
            answer_text="corrected",
            evaluation_done=True,
            evaluation_text="eval cached",
            preview_img="p.png",
        ),
        evaluation_warnings=(detail("still hidden"),),
    )
    evaluator = MagicMock()
    corrector = MagicMock()
    corrector.correct.return_value = CorrectionOutcome("corrected")
    fp, _, _, _ = _make_processor(
        tmp_path,
        returns=_StubReturns(cache_ctx=_make_ctx(state)),
        corrector=corrector,
        evaluator=evaluator,
    )

    result = fp.process(tmp_path / "doc.png")

    evaluator.evaluate.assert_not_called()
    assert result.warnings == (detail("still hidden"),)


# ── Evaluation ─────────────────────────────────────────────────────────────


def test_evaluation_cache_hit_skips_evaluator(tmp_path: Path) -> None:
    """
    Given  evaluation_done=True and non-empty evaluation_text
    When   process() is called with correction and evaluation
    Then   evaluator.evaluate is NOT called
    """
    state = _make_state(
        ocr_done=True,
        reading="raw",
        correction_done=True,
        answer_text="corrected",
        evaluation_done=True,
        evaluation_text="eval cached",
        preview_img="p.png",
    )
    ctx = _make_ctx(state)

    evaluator = MagicMock()
    corrector = MagicMock()
    corrector.correct.return_value = CorrectionOutcome("corrected")
    file = tmp_path / "doc.png"

    fp, _, _, _ = _make_processor(
        tmp_path, returns=_StubReturns(cache_ctx=ctx), corrector=corrector, evaluator=evaluator
    )

    result = fp.process(file)

    assert result.ok is True
    assert result.evaluation_text == "eval cached"
    evaluator.evaluate.assert_not_called()


@pytest.mark.criterion("PII_Anonymization_Before_Correction_Real_Values_Come_Back")
@pytest.mark.criterion("PII_Anonymization_Before_Correction_Stand_Ins_Before_Anything_Is_Sent")
def test_evaluation_never_sees_real_names_when_anonymizing(tmp_path: Path) -> None:
    """
    Given  anonymization is on and the proofread text contains a real name
    When   process() runs the content review
    Then   the evaluator receives the placeholder text, and the stored review has the
           real name restored
    """
    corrector = MagicMock()
    corrector.correct.return_value = CorrectionOutcome("Anna Weber wrote this.")
    evaluator = MagicMock()
    evaluator.evaluate.return_value = EvaluationOutcome("[PERSON_1] writes clearly.", None)
    anonymizer = MagicMock()
    anonymizer.anonymize.side_effect = lambda text: (
        text.replace("Anna Weber", "[PERSON_1]"),
        {"[PERSON_1]": "Anna Weber"},
    )
    anonymizer.restore.side_effect = lambda text, mapping: text.replace(
        "[PERSON_1]", mapping["[PERSON_1]"]
    )
    fp, cache, _, _ = _make_processor(
        tmp_path, corrector=corrector, evaluator=evaluator, anonymizer=anonymizer
    )

    result = fp.process(tmp_path / "doc.png")

    sent_to_evaluator = evaluator.evaluate.call_args.args[0]
    assert "Anna Weber" not in sent_to_evaluator
    assert "[PERSON_1]" in sent_to_evaluator
    assert result.evaluation_text == "Anna Weber writes clearly."
    assert cache.record_evaluation.call_args.kwargs["evaluation_text"] == (
        "Anna Weber writes clearly."
    )


def test_failed_restore_after_evaluation_is_a_clean_failure(tmp_path: Path) -> None:
    """
    Given  anonymization is on and restoring names into the review fails
    When   process() runs the content review
    Then   the file fails with a "PII restore failed" sentence and carries no text
    """
    corrector = MagicMock()
    corrector.correct.return_value = CorrectionOutcome("Anna Weber wrote this.")
    evaluator = MagicMock()
    evaluator.evaluate.return_value = EvaluationOutcome("[PERSON_1] writes clearly.", None)
    anonymizer = MagicMock()
    anonymizer.anonymize.side_effect = lambda text: (
        text.replace("Anna Weber", "[PERSON_1]"),
        {"[PERSON_1]": "Anna Weber"},
    )
    restored = iter(["Anna Weber wrote this.", ValueError("bad placeholder")])

    def restore(_text: str, _mapping: dict) -> str:
        outcome = next(restored)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    anonymizer.restore.side_effect = restore
    fp, _, _, _ = _make_processor(
        tmp_path, corrector=corrector, evaluator=evaluator, anonymizer=anonymizer
    )

    result = fp.process(tmp_path / "doc.png")

    assert result.ok is False
    assert "PII restore failed" in str(result.message)
    assert _source(result.corrected) == result.evaluation_text == ""


def test_evaluation_text_is_unchanged_without_anonymizer(tmp_path: Path) -> None:
    """
    Given  no anonymizer is configured
    When   process() runs the content review
    Then   the evaluator receives the proofread text as it is
    """
    corrector = MagicMock()
    corrector.correct.return_value = CorrectionOutcome("Anna Weber wrote this.")
    evaluator = MagicMock()
    evaluator.evaluate.return_value = EvaluationOutcome("fine", None)
    fp, _, _, _ = _make_processor(tmp_path, corrector=corrector, evaluator=evaluator)

    fp.process(tmp_path / "doc.png")

    assert evaluator.evaluate.call_args.args[0] == "Anna Weber wrote this."


# ── What was sent ─────────────────────────────────────────────────────────


def test_the_text_that_was_sent_is_stored_with_the_proofreading(tmp_path: Path) -> None:
    """
    Given  anonymization is on and the extracted text holds a name
    When   process() runs the proofreading
    Then   the corrector receives the placeholder text, and exactly that text with its map
           is stored with the result
    """
    corrector = MagicMock()
    corrector.correct.return_value = CorrectionOutcome("[PERSON_1] wrote this.")
    anonymizer = MagicMock()
    anonymizer.anonymize.side_effect = lambda text: (
        text.replace("Anna Weber", "[PERSON_1]"),
        {"[PERSON_1]": "Anna Weber"},
    )
    anonymizer.restore.side_effect = lambda text, mapping: text.replace(
        "[PERSON_1]", mapping["[PERSON_1]"]
    )
    fp, cache, _, _ = _make_processor(
        tmp_path,
        returns=_StubReturns(ocr_return=["Anna Weber wrote this."]),
        corrector=corrector,
        anonymizer=anonymizer,
    )

    fp.process(tmp_path / "doc.png")

    sent_to_corrector = corrector.correct.call_args.args[0]
    kwargs = cache.record_correction.call_args.kwargs
    assert kwargs["sent_text"] == sent_to_corrector
    assert kwargs["sent_map"] == {"[PERSON_1]": "Anna Weber"}


def test_the_sent_text_is_stored_when_hiding_found_nothing(tmp_path: Path) -> None:
    """
    Given  anonymization is on and the extracted text holds no name
    When   process() runs the proofreading
    Then   the text that was sent is stored without a map, so the window can show it after the
           transcription changes
    """
    corrector = MagicMock()
    corrector.correct.return_value = CorrectionOutcome("It was fine.")
    anonymizer = MagicMock()
    anonymizer.anonymize.side_effect = lambda text: (text, {})
    fp, cache, _, _ = _make_processor(
        tmp_path,
        returns=_StubReturns(ocr_return=["It was fine."]),
        corrector=corrector,
        anonymizer=anonymizer,
    )

    fp.process(tmp_path / "doc.png")

    kwargs = cache.record_correction.call_args.kwargs
    assert kwargs["sent_text"] == "It was fine."
    assert kwargs["sent_map"] is None


def test_nothing_is_copied_when_names_went_as_written(tmp_path: Path) -> None:
    """
    Given  no anonymizer is configured
    When   process() runs the proofreading and the review
    Then   no copy of the text is stored and both records count no hidden names
    """
    corrector = MagicMock()
    corrector.correct.return_value = CorrectionOutcome("corrected")
    evaluator = MagicMock()
    evaluator.evaluate.return_value = EvaluationOutcome("fine", None)
    fp, cache, _, _ = _make_processor(tmp_path, corrector=corrector, evaluator=evaluator)

    fp.process(tmp_path / "doc.png")

    correction = cache.record_correction.call_args.kwargs
    assert correction["sent_text"] == ""
    assert correction["sent_map"] is None
    assert cache.record_evaluation.call_args.kwargs["names_hidden"] == 0


def test_the_review_records_how_many_names_were_hidden(tmp_path: Path) -> None:
    """
    Given  anonymization is on and the proofread text holds two names
    When   process() runs the content review
    Then   the record stored with the review counts the two placeholders
    """
    corrector = MagicMock()
    corrector.correct.return_value = CorrectionOutcome("Anna Weber and Ben wrote this.")
    evaluator = MagicMock()
    evaluator.evaluate.return_value = EvaluationOutcome("fine", None)
    anonymizer = MagicMock()
    anonymizer.anonymize.side_effect = lambda text: (
        text.replace("Anna Weber", "[PERSON_1]").replace("Ben", "[PERSON_2]"),
        {"[PERSON_1]": "Anna Weber", "[PERSON_2]": "Ben"},
    )
    anonymizer.restore.side_effect = lambda text, _mapping: text
    fp, cache, _, _ = _make_processor(
        tmp_path, corrector=corrector, evaluator=evaluator, anonymizer=anonymizer
    )

    fp.process(tmp_path / "doc.png")

    assert cache.record_evaluation.call_args.kwargs["names_hidden"] == 2


@pytest.mark.criterion("Automatic_Content_Evaluation_Run_Reviews_After_Proofreading")
def test_fresh_evaluation_calls_evaluator(tmp_path: Path) -> None:
    """
    Given  evaluation_done=False and an evaluator is provided with correction present
    When   process() is called
    Then   evaluator.evaluate is called and its result appears in the tuple
    """
    corrector = MagicMock()
    corrector.correct.return_value = CorrectionOutcome("corrected text")
    evaluator = MagicMock()
    evaluator.evaluate.return_value = EvaluationOutcome("quality: high", None)
    file = tmp_path / "doc.png"

    fp, _, _, _ = _make_processor(tmp_path, corrector=corrector, evaluator=evaluator)

    result = fp.process(file)

    assert result.ok is True
    assert result.evaluation_text == "quality: high"
    evaluator.evaluate.assert_called_once()


def test_evaluation_skipped_when_no_correction_text(tmp_path: Path) -> None:
    """
    Given  an evaluator is provided but answer_text ends up empty
    When   process() is called
    Then   evaluator.evaluate is NOT called
    """
    corrector = MagicMock()
    corrector.correct.return_value = CorrectionOutcome("")  # empty → no answer_text
    evaluator = MagicMock()
    file = tmp_path / "doc.png"

    fp, _, _, _ = _make_processor(tmp_path, corrector=corrector, evaluator=evaluator)
    fp.process(file)

    evaluator.evaluate.assert_not_called()


def test_evaluation_skipped_when_no_evaluator(tmp_path: Path) -> None:
    """
    Given  evaluator=None
    When   process() is called even with answer_text present
    Then   no evaluation is performed and evaluation_text in result is empty
    """
    corrector = MagicMock()
    corrector.correct.return_value = CorrectionOutcome("corrected")
    file = tmp_path / "doc.png"

    fp, _, _, _ = _make_processor(tmp_path, corrector=corrector, evaluator=None)

    result = fp.process(file)

    assert result.ok is True
    assert result.evaluation_text == ""


# ── DOCX ───────────────────────────────────────────────────────────────────


def test_docx_creation_error_returns_false(tmp_path: Path) -> None:
    """
    Given  the output writer raises an exception
    When   process() is called
    Then   result is (False, 'DOCX creation failed: ...', ...)
    """
    writer = FakeDocumentWriter()
    writer.error = RuntimeError("template error")
    file = tmp_path / "doc.png"

    fp, _, _, _ = _make_processor(tmp_path, writer=writer)

    result = fp.process(file)

    assert result.ok is False
    assert "DOCX creation failed" in str(result.message)


def test_record_ocr_oserror_returns_false(tmp_path: Path) -> None:
    """
    Given  cache_service.record_ocr raises OSError while persisting fresh OCR output
    When   process() is called
    Then   result is (False, 'Could not persist OCR cache state: ...', ...)
    """
    file = tmp_path / "doc.png"
    fp, cache_svc, _, _ = _make_processor(tmp_path)
    cache_svc.record_ocr.side_effect = OSError("disk full")

    result = fp.process(file)

    assert result.ok is False
    assert "persist OCR cache state" in str(result.message)


def test_fresh_ocr_says_the_reading_is_done(tmp_path: Path) -> None:
    """
    Given  a fresh file, whose pages are read now
    When   process() runs the OCR stage
    Then   one ReadingDone event names the file and how many pages were read
    """
    file = tmp_path / "doc.png"
    events = RecordedEvents()
    fp, _, _, _ = _make_processor(tmp_path, events=events)

    fp.process(file)

    assert [(event.file, event.pages) for event in events.of(ReadingDone)] == [(file, 1)]


def test_correction_record_oserror_is_nonfatal(tmp_path: Path) -> None:
    """
    Given  the corrector succeeds but cache_service.record_correction raises OSError
    When   process() is called
    Then   the file still succeeds (non-fatal) and the corrected text is returned
    """
    corrector = MagicMock()
    corrector.correct.return_value = CorrectionOutcome("corrected")
    file = tmp_path / "doc.png"
    fp, cache_svc, _, _ = _make_processor(tmp_path, corrector=corrector)
    cache_svc.record_correction.side_effect = OSError("disk full")

    result = fp.process(file)

    assert result.ok is True
    assert _source(result.corrected) == "corrected"


def test_evaluation_record_oserror_is_nonfatal(tmp_path: Path) -> None:
    """
    Given  the evaluator succeeds but cache_service.record_evaluation raises OSError
    When   process() is called
    Then   the file still succeeds (non-fatal) and the evaluation text is returned
    """
    corrector = MagicMock()
    corrector.correct.return_value = CorrectionOutcome("corrected")
    evaluator = MagicMock()
    evaluator.evaluate.return_value = EvaluationOutcome("quality: good", None)
    file = tmp_path / "doc.png"
    fp, cache_svc, _, _ = _make_processor(tmp_path, corrector=corrector, evaluator=evaluator)
    cache_svc.record_evaluation.side_effect = OSError("disk full")

    result = fp.process(file)

    assert result.ok is True
    assert result.evaluation_text == "quality: good"


def test_no_output_written_names_no_file(tmp_path: Path) -> None:
    """
    Given  a run that writes no Word document
    When   process() is called
    Then   the result names no output file, so the run says the results were only cached
    """
    state = _make_state()
    ctx = _make_ctx(state)

    cache_svc = MagicMock()
    cache_svc.prepare.return_value = ctx
    cache_svc.persist_preview_artifact.return_value = ("p.png", ctx)
    cache_svc.record_ocr.return_value = ctx

    preprocess_svc = MagicMock()
    preprocess_svc.preprocess_input.return_value = PreparedInput(
        [tmp_path / "img.png"], [], tmp_path / "img.png", None, None
    )

    page_reading = PageReadingService(
        preparer=FakePagePreparer(),
        recipe=None,
        reader=FakePageReader(texts=("text",)),
        notation=OcrOutputPostprocessor(),
        language=Language("English"),
    )

    (tmp_path / "output").mkdir(parents=True, exist_ok=True)
    cfg = FileProcessorDeps(
        output_dir=tmp_path / "output",
        language=Language("English"),
        cache_service=cache_svc,
        preprocess_service=preprocess_svc,
        page_reading=page_reading,
        correction=None,
        evaluation=None,
        input_file=FakeInputReader(),
        events=RecordedEvents(),
        writer=FakeDocumentWriter(),
        plan=OutputPlan(write_docx=False, docx_layout="table", labels_language=""),
    )
    fp = FileProcessor(cfg)

    file = tmp_path / "doc.png"
    result = fp.process(file)

    assert result.ok is True
    assert result.saved == ()


# ── Output paths & text files ──────────────────────────────────────────────


def test_docx_keeps_input_subfolder(tmp_path: Path) -> None:
    """
    Given  an input file in a subfolder of the input folder
    When   process() writes the DOCX
    Then   it goes into the same subfolder below the output folder
    """
    input_dir = tmp_path / "in"
    file = input_dir / "class1" / "essay.png"
    file.parent.mkdir(parents=True)
    file.write_bytes(b"png")
    fp, _, _, _ = _make_processor(tmp_path, input_dir=input_dir)

    result = fp.process(file)

    assert result.ok is True
    assert (tmp_path / "output" / "class1" / "essay.docx").is_file()


def test_same_named_files_in_subfolders_do_not_collide(tmp_path: Path) -> None:
    """
    Given  two inputs with the same name in different subfolders and text output on
    When   both are processed
    Then   each text file lands in its own subfolder, so neither replaces the other
    """
    input_dir = tmp_path / "in"
    files = [input_dir / name / "essay.png" for name in ("class1", "class2")]
    for file in files:
        file.parent.mkdir(parents=True)
        file.write_bytes(b"png")
    fp, _, _, _ = _make_processor(tmp_path, input_dir=input_dir, write_text=True)

    for file in files:
        assert fp.process(file).ok is True

    for name in ("class1", "class2"):
        assert (tmp_path / "output" / name / "essay.txt").read_text(encoding="utf-8") == (
            "extracted text"
        )


def test_two_documents_that_write_one_output_file(tmp_path: Path) -> None:
    """
    Given  two inputs of the same name, which would write the same output files, and
           outputs on
    When   the run processes the second one after the first
    Then   it fails with the sentence naming what would replace what, and the first
           document's text file keeps its text
    """
    input_dir = tmp_path / "in"
    input_dir.mkdir()
    first, second = input_dir / "essay.png", input_dir / "essay.pdf"
    for file in (first, second):
        file.write_bytes(b"data")
    fp, _, _, _ = _make_processor(tmp_path, input_dir=input_dir, write_text=True)

    assert fp.process(first).ok is True
    result = fp.process(second)

    assert result.ok is False
    assert str(result.message) == (
        f"Output files not saved: {output_replaces_another('essay.docx', 'essay.png')}"
    )
    assert (tmp_path / "output" / "essay.txt").read_text(encoding="utf-8") == "extracted text"


def test_a_document_may_write_its_outputs_again(tmp_path: Path) -> None:
    """
    Given  one document the same run processes twice
    When   the writer meets its own output files again
    Then   it writes them instead of refusing them as another document's
    """
    file = tmp_path / "essay.png"
    fp, _, _, _ = _make_processor(tmp_path, write_text=True)

    assert fp.process(file).ok is True
    assert fp.process(file).ok is True


def test_text_files_plain_and_anonymized(tmp_path: Path) -> None:
    """
    Given  plain and anonymized text output enabled
    When   process() finishes
    Then   name.txt holds the OCR text, name_anonymized.txt the anonymized text,
           and the result names every written file
    """
    anonymizer = MagicMock()
    anonymizer.anonymize.return_value = ("[PERSON_1] wrote this", {"[PERSON_1]": "Anna"})
    file = tmp_path / "essay.png"
    fp, _, _, _ = _make_processor(
        tmp_path,
        returns=_StubReturns(ocr_return=["Anna wrote this"]),
        write_text=True,
        text_anonymizer=anonymizer,
    )

    result = fp.process(file)

    assert result.ok is True
    out = tmp_path / "output"
    assert (out / "essay.txt").read_text(encoding="utf-8") == "Anna wrote this"
    assert (out / "essay_anonymized.txt").read_text(encoding="utf-8") == ("[PERSON_1] wrote this")
    anonymizer.anonymize.assert_called_once_with("Anna wrote this")
    assert result.saved == ("essay.docx", "essay.txt", "essay_anonymized.txt")


def test_text_file_never_replaces_text_input(tmp_path: Path) -> None:
    """
    Given  a TXT input and text output into the same folder
    When   process() would write essay.txt over the input essay.txt
    Then   the file fails with a message and the input is untouched
    """
    out = tmp_path / "output"
    out.mkdir()
    file = out / "essay.txt"
    file.write_text("original", encoding="utf-8")
    fp, _, _, _ = _make_processor(tmp_path, write_text=True)

    result = fp.process(file)

    assert result.ok is False
    assert "Output files not saved" in str(result.message)
    assert "essay.txt is the input document" in str(result.message)
    assert file.read_text(encoding="utf-8") == "original"


def test_anonymizer_error_fails_the_file(tmp_path: Path) -> None:
    """
    Given  plain and anonymized text output whose anonymizer raises
    When   process() writes the outputs
    Then   the file fails with a text-file message instead of crashing the run, the message
           names the DOCX that was already saved, and no text file is left half-written
    """
    anonymizer = MagicMock()
    anonymizer.anonymize.side_effect = OSError("spaCy model missing")
    fp, _, _, _ = _make_processor(tmp_path, write_text=True, text_anonymizer=anonymizer)

    result = fp.process(tmp_path / "essay.png")

    assert result.ok is False
    assert "spaCy model missing" in str(result.message)
    assert "already saved: essay.docx" in str(result.message)
    assert not (tmp_path / "output" / "essay.txt").exists()


def test_markdown_text_is_written_without_markup_after_anonymizing(tmp_path: Path) -> None:
    """
    Given  OCR text stored as Markdown and plain plus anonymized text output
    When   process() writes the text files
    Then   the anonymizer sees the Markdown as stored and both files hold it without markup
    """
    anonymizer = MagicMock()
    anonymizer.anonymize.return_value = ("**[PERSON_1]** wrote", {})
    ctx = _markdown_ctx(ocr_done=True, reading="**Anna** wrote", preview_img="p.png")
    fp, _, _, _ = _make_processor(
        tmp_path,
        returns=_StubReturns(cache_ctx=ctx),
        write_text=True,
        text_anonymizer=anonymizer,
    )

    result = fp.process(tmp_path / "essay.png")

    assert result.ok is True
    anonymizer.anonymize.assert_called_once_with("**Anna** wrote")
    out = tmp_path / "output"
    assert (out / "essay.txt").read_text(encoding="utf-8") == "Anna wrote"
    assert (out / "essay_anonymized.txt").read_text(encoding="utf-8") == "[PERSON_1] wrote"


def test_text_file_where_the_run_reads_inputs_is_refused(tmp_path: Path) -> None:
    """
    Given  an input folder inside the output folder, with a subfolder of the same name
    When   process() would save a text file into the input folder
    Then   the file fails before anything is written, so no input is replaced or created
    """
    input_dir = tmp_path / "output" / "in"
    file = input_dir / "in" / "essay.png"
    file.parent.mkdir(parents=True)
    file.write_bytes(b"png")
    writer = FakeDocumentWriter()
    fp, _, _, _ = _make_processor(tmp_path, writer=writer, input_dir=input_dir, write_text=True)

    result = fp.process(file)

    assert result.ok is False
    assert "Output files not saved" in str(result.message)
    assert "output folder outside the input folder" in str(result.message)
    assert not (input_dir / "essay.txt").exists()
    assert writer.written == []


def test_text_file_below_input_subfolder_is_fine_when_not_recursive(tmp_path: Path) -> None:
    """
    Given  a run that does not read subfolders and text output in a folder below the inputs
    When   process() saves the text file
    Then   it is written, because the next run would not look there
    """
    input_dir = tmp_path
    file = input_dir / "essay.png"
    fp, _, _, _ = _make_processor(tmp_path, input_dir=input_dir, recursive=False, write_text=True)

    result = fp.process(file)

    assert result.ok is True
    assert (tmp_path / "output" / "essay.txt").read_text(encoding="utf-8") == "extracted text"


@pytest.mark.parametrize(
    ("first", "second", "clash"),
    [
        ("essay.png", "essay.pdf", "essay.docx"),
        ("essay.png", "essay_anonymized.png", "essay_anonymized.txt"),
    ],
)
def test_two_documents_writing_the_same_output_file_fail_the_second(
    tmp_path: Path, first: str, second: str, clash: str
) -> None:
    """
    Given  two inputs of one folder whose output files have the same name
    When   both are processed in one run
    Then   the first keeps its file and the second fails naming the clash, writing nothing
    """
    anonymizer = MagicMock()
    anonymizer.anonymize.return_value = ("anonymized", {})
    writer = FakeDocumentWriter()
    fp, _, _, _ = _make_processor(
        tmp_path,
        writer=writer,
        input_dir=tmp_path / "in",
        write_text=True,
        text_anonymizer=anonymizer,
    )

    ok_first = fp.process(tmp_path / "in" / first)
    written_before = len(writer.written)
    result = fp.process(tmp_path / "in" / second)

    assert ok_first.ok is True
    assert result.ok is False
    assert f"{clash} would replace the output of {first}" in str(result.message)
    assert len(writer.written) == written_before


def test_processing_the_same_document_again_is_not_a_collision(tmp_path: Path) -> None:
    """
    Given  a document that was already processed by this processor
    When   it is processed again (a re-run of the same file)
    Then   it may write its output files again
    """
    fp, _, _, _ = _make_processor(tmp_path, input_dir=tmp_path / "in", write_text=True)

    assert fp.process(tmp_path / "in" / "essay.png").ok is True
    assert fp.process(tmp_path / "in" / "essay.png").ok is True


def test_same_text_is_anonymized_once_for_correction_and_text_file(tmp_path: Path) -> None:
    """
    Given  anonymization before correction and an anonymized text file from the same anonymizer
    When   process() runs
    Then   the text is analysed once and both uses get that result
    """
    corrector = MagicMock()
    corrector.correct.return_value = CorrectionOutcome("fixed")
    anonymizer = MagicMock()
    anonymizer.anonymize.return_value = ("[PERSON_1] wrote", {"[PERSON_1]": "Anna"})
    anonymizer.restore.side_effect = lambda text, _mapping: text
    fp, _, _, _ = _make_processor(
        tmp_path, corrector=corrector, anonymizer=anonymizer, text_anonymizer=anonymizer
    )

    result = fp.process(tmp_path / "essay.png")

    assert result.ok is True
    anonymizer.anonymize.assert_called_once_with("extracted text")
    assert (tmp_path / "output" / "essay_anonymized.txt").read_text(encoding="utf-8") == (
        "[PERSON_1] wrote"
    )


# ── Progress narrative & stage callbacks ───────────────────────────────────


def _image_returns(
    tmp_path: Path, steps: list[str], pages: int = 1, ocr_pages: list[str] | None = None
) -> _StubReturns:
    page_paths = [tmp_path / f"img{i}.png" for i in range(pages)]
    raw = tmp_path / "raw.png"
    originals = [raw, *(tmp_path / f"raw{i}.png" for i in range(1, pages))]
    return _StubReturns(
        preprocess_return=PreparedInput(
            page_paths, _steps_per_page(steps, pages), raw, None, None, None, (), tuple(originals)
        ),
        ocr_return=ocr_pages or ["text"] * pages,
    )


def test_process_reports_preprocessing_and_ocr_progress_in_order(tmp_path: Path) -> None:
    """
    Given  a single-page image with grayscale preprocessing
    When   process() is called
    Then   the log announces preprocessing, its completion, OCR start and OCR completion in order
    """
    events = _ListEvents()
    fp, *_ = _make_processor(
        tmp_path,
        returns=_image_returns(tmp_path, ["grayscale"]),
        events=events,
    )

    fp.process(tmp_path / "doc.png")

    assert events.lines == [
        "→ Preprocessing...",
        "→ Preprocessing done: grayscale (1 page(s))",
        "→ Running OCR...",
        "→ OCR done (1 page(s))",
    ]


def test_process_reports_preprocessing_skipped_for_method_none(tmp_path: Path) -> None:
    """
    Given  an image input where no preprocessing steps were applied (method none)
    When   process() is called
    Then   the log says preprocessing was skipped instead of staying silent
    """
    events = _ListEvents()
    fp, *_ = _make_processor(tmp_path, returns=_image_returns(tmp_path, []), events=events)

    fp.process(tmp_path / "doc.png")

    assert "→ Preprocessing applied no steps" in events.lines
    assert not any(line.startswith("→ Preprocessing done") for line in events.lines)


def test_process_text_input_reports_skip_without_preprocessing_start(tmp_path: Path) -> None:
    """
    Given  a .txt input (text hint, no images)
    When   process() is called
    Then   no "Preprocessing..." start line or step event is emitted and the log notes that
           preprocessing was skipped for text input
    """
    events = _ListEvents()
    fp, *_ = _make_processor(
        tmp_path,
        returns=_StubReturns(preprocess_return=([], [], None, "hello")),
        events=events,
    )

    fp.process(tmp_path / "doc.txt")

    assert "→ Preprocessing..." not in events.lines
    assert "→ Preprocessing skipped (text input)" in events.lines
    assert not any("Running OCR" in line for line in events.lines)
    assert _begun(events) == []


def test_process_says_the_preparation_then_the_reading_begins(tmp_path: Path) -> None:
    """
    Given  an image input
    When   process() is called
    Then   a StepStarted event says the preparation, then one says the reading, of that file
    """
    events = RecordedEvents()
    fp, *_ = _make_processor(
        tmp_path, returns=_image_returns(tmp_path, ["grayscale"]), events=events
    )
    file = tmp_path / "doc.png"

    fp.process(file)

    assert [(event.file, event.step) for event in events.of(StepStarted)] == [
        (file, ProgressStage.PREPROCESSING),
        (file, ProgressStage.OCR),
    ]


def test_process_says_the_proofreading_begins(tmp_path: Path) -> None:
    """
    Given  a file whose OCR output is cached, and a corrector
    When   process() is called
    Then   the only step begun is the proofreading, so the window's clock starts with it
    """
    state = _make_state(ocr_done=True, reading="cached", preview_img="p.png")
    corrector = MagicMock()
    corrector.correct.return_value = CorrectionOutcome("proofread")
    events = RecordedEvents()
    fp, *_ = _make_processor(
        tmp_path,
        returns=_StubReturns(cache_ctx=_make_ctx(state)),
        corrector=corrector,
        events=events,
    )
    file = tmp_path / "doc.png"

    fp.process(file)

    assert _begun(events) == [(file, ProgressStage.CORRECTION)]


def test_process_a_cached_reading_says_no_step_begins(tmp_path: Path) -> None:
    """
    Given  a file whose OCR output is already cached and that is not proofread
    When   process() is called
    Then   no step is said to begin: neither the preparation nor the reading runs
    """
    state = _make_state(ocr_done=True, reading="cached", preview_img="p.png")
    events = RecordedEvents()
    fp, *_ = _make_processor(
        tmp_path, returns=_StubReturns(cache_ctx=_make_ctx(state)), events=events
    )

    fp.process(tmp_path / "doc.png")

    assert _begun(events) == []


def test_process_multi_page_passes_page_progress_callback(tmp_path: Path) -> None:
    """
    Given  a two-page PDF
    When   process() is called and the OCR service reports each page
    Then   the log contains "OCR page 1/2..." and "OCR page 2/2..."
    """
    events = _ListEvents()
    fp, _cache, _prep, ocr_svc = _make_processor(
        tmp_path, returns=_image_returns(tmp_path, ["grayscale"], pages=2), events=events
    )

    fp.process(tmp_path / "doc.pdf")

    assert "→ OCR page 1/2..." in events.lines
    assert "→ OCR page 2/2..." in events.lines
    assert "→ Preprocessing done: grayscale (2 page(s))" in events.lines


def test_process_single_page_logs_no_page_number(tmp_path: Path) -> None:
    """
    Given  a single-page image
    When   process() is called and the OCR service reports the page
    Then   no per-page line is logged: "page 1/1" would only be noise
    """
    events = _ListEvents()
    fp, _cache, _prep, ocr_svc = _make_processor(
        tmp_path, returns=_image_returns(tmp_path, ["grayscale"]), events=events
    )

    fp.process(tmp_path / "doc.png")

    assert not [line for line in events.lines if "OCR page" in line]


def test_process_persists_original_when_preprocessing_changed_the_page(tmp_path: Path) -> None:
    """
    Given  an image whose raw page exists and differs from the preprocessed output
    When   process() is called with applied steps
    Then   persist_preview_artifact receives the raw page as original_paths and the steps
    """
    raw = tmp_path / "raw.png"
    raw.write_bytes(b"raw")
    fp, cache_svc, *_ = _make_processor(
        tmp_path, returns=_image_returns(tmp_path, ["grayscale", "deskew"])
    )

    fp.process(tmp_path / "doc.png")

    kwargs = cache_svc.persist_preview_artifact.call_args.kwargs
    assert kwargs["original_paths"] == (raw,)
    assert kwargs["preprocess_steps"] == ("grayscale", "deskew")


def test_process_keeps_no_original_when_no_steps_applied(tmp_path: Path) -> None:
    """
    Given  an image input with preprocessing method none (no steps)
    When   process() is called
    Then   no original copy is requested and no step is recorded
    """
    (tmp_path / "raw.png").write_bytes(b"raw")
    fp, cache_svc, *_ = _make_processor(tmp_path, returns=_image_returns(tmp_path, []))

    fp.process(tmp_path / "doc.png")

    kwargs = cache_svc.persist_preview_artifact.call_args.kwargs
    assert kwargs["original_paths"] == ()
    assert kwargs["preprocess_steps"] == ()


def test_process_stores_the_pages_of_a_text_layer_pdf(tmp_path: Path) -> None:
    """
    Given  a PDF read through its text layer, whose pages are rendered but not OCR'd
    When   process() is called
    Then   persist_preview_artifact receives every rendered page for the scan
    """
    pages = [tmp_path / f"typed_page{num}.png" for num in range(3)]
    for page in pages:
        page.write_bytes(b"png")
    prepared = PreparedInput([], [], pages[0], "typed text", "pdf_text_layer", None, tuple(pages))
    fp, cache_svc, *_ = _make_processor(tmp_path, returns=_StubReturns(preprocess_return=prepared))

    fp.process(tmp_path / "typed.pdf")

    persist_call = cache_svc.persist_preview_artifact.call_args
    assert persist_call.args[2] == pages[0]
    assert persist_call.kwargs["pages"] == tuple(pages)
    assert persist_call.kwargs["preprocess_steps"] is None


# ── Text notation (plain / markdown) ──────────────────────────────────────


def _markdown_ctx(**state_kwargs: Any) -> CacheContext:
    """A cache context whose OCR text is stored as Markdown."""
    state = dataclasses.replace(_make_state(**state_kwargs), text_format="markdown")
    return _make_ctx(state)


def test_the_notations_text_and_format_are_recorded(tmp_path: Path) -> None:
    """
    Given  a notation that makes the page text into Markdown
    When   process() reads the file
    Then   the Markdown is what gets recorded and returned, with its format
    """
    notation = MagicMock()
    notation.pages.return_value = Text.parse("~~a~~ b", MARKDOWN)
    ctx = _markdown_ctx()
    fp, cache_svc, _, _ = _make_processor(
        tmp_path,
        returns=_StubReturns(cache_ctx=ctx, ocr_return=["<del>a</del> b"]),
        notation=notation,
    )

    result = fp.process(tmp_path / "doc.png")

    assert result.ok is True
    assert _source(result.transcription) == "~~a~~ b"
    assert result.transcription is not None and result.transcription.format == "markdown"
    notation.pages.assert_called_once_with(("<del>a</del> b",))
    record_kwargs = cache_svc.record_ocr.call_args.kwargs
    assert record_kwargs["reading"] == "~~a~~ b"
    assert record_kwargs["text_format"] == "markdown"


def test_a_text_input_is_recorded_as_plain_without_reading_it(tmp_path: Path) -> None:
    """
    Given  a .txt input (raw_text_hint)
    When   process() is called
    Then   no page is read and the text is recorded as plain
    """
    fp, cache_svc, _, reader = _make_processor(
        tmp_path,
        returns=_StubReturns(preprocess_return=([], [], None, "**not markdown**")),
    )

    result = fp.process(tmp_path / "doc.txt")

    assert _source(result.transcription) == "**not markdown**"
    assert reader.calls == []
    assert cache_svc.record_ocr.call_args.kwargs["text_format"] == "plain"


def test_the_pages_are_joined_with_page_labels(tmp_path: Path) -> None:
    """
    Given  two pages of one document
    When   process() is called
    Then   the pages are joined with "Page N:" labels and recorded as plain text
    """
    fp, cache_svc, _, _ = _make_processor(
        tmp_path, returns=_image_returns(tmp_path, [], pages=2, ocr_pages=["one", "two"])
    )

    result = fp.process(tmp_path / "doc.pdf")

    assert _source(result.transcription) == "Page 1:\none\nPage 2:\ntwo"
    assert cache_svc.record_ocr.call_args.kwargs["text_format"] == "plain"


def test_markdown_text_format_reaches_corrector_evaluator_and_docx(tmp_path: Path) -> None:
    """
    Given  cached OCR text stored as Markdown, a corrector, an evaluator and a doc creator
    When   process() is called
    Then   each of them is told the text is Markdown and the result carries the format
    """
    ctx = _markdown_ctx(ocr_done=True, reading="~~a~~ b", preview_img="p.png")
    corrector = MagicMock()
    corrector.correct.return_value = CorrectionOutcome("~~a~~ b!")
    evaluator = MagicMock()
    evaluator.evaluate.return_value = EvaluationOutcome("fine", None)
    writer = FakeDocumentWriter()
    fp, cache_svc, _, _ = _make_processor(
        tmp_path,
        returns=_StubReturns(cache_ctx=ctx),
        corrector=corrector,
        evaluator=evaluator,
        writer=writer,
    )

    result = fp.process(tmp_path / "doc.png")

    assert corrector.correct.call_args.kwargs == {"text_format": "markdown"}
    assert evaluator.evaluate.call_args.kwargs == {"text_format": "markdown"}
    assert writer.written[0].text_format == "markdown"
    assert result.transcription is not None and result.transcription.format == "markdown"
    assert cache_svc.record_correction.call_args.kwargs == {
        "answer_text": "~~a~~ b!",
        "answer_review": None,
        "answer_warnings": (),
        # No anonymizer in this run: the text that was sent is the extracted text itself.
        "sent_text": "",
        "sent_map": None,
        # The transcription the answer was made from, so a proofreading made from a text the
        # document no longer has is stale.
        "source_text": "~~a~~ b",
    }


def test_plain_text_is_corrected_with_plain_format(tmp_path: Path) -> None:
    """
    Given  OCR text stored as plain text and a corrector
    When   process() is called
    Then   the corrector is told text_format="plain" (so its prompt stays unchanged)
    """
    corrector = MagicMock()
    corrector.correct.return_value = CorrectionOutcome("fixed")
    fp, _, _, _ = _make_processor(tmp_path, corrector=corrector)

    fp.process(tmp_path / "doc.png")

    assert corrector.correct.call_args.kwargs == {"text_format": "plain"}


def _anonymizing_review_processor(tmp_path: Path, restore, *, original: str = "have"):
    """Return a processor whose corrector answers with a review quoting a placeholder name.

    The name is shorter than its placeholder, so every offset after it moves when the names are
    put back: a review that is not remapped would point at the wrong words.  *original* is what
    the note quotes of the text sent; the default is the word the model corrected.
    """
    review = CorrectionReview(
        edits=(
            EditNote(
                id=1,
                parts=(EditPart(raw_start=11, raw_end=15, original=original, corrected="has"),),
                sentences=(0,),
                category="grammar",
                explanation="[PERSON_1] is third person.",
            ),
        )
    )
    corrector = MagicMock()
    corrector.correct.return_value = CorrectionOutcome("[PERSON_1] has gone.", review)
    anonymizer = MagicMock()
    anonymizer.anonymize.side_effect = lambda text: (
        text.replace("Anna", "[PERSON_1]"),
        {"[PERSON_1]": "Anna"},
    )
    anonymizer.restore.side_effect = restore
    return _make_processor(
        tmp_path,
        returns=_StubReturns(ocr_return=["Anna have gone."]),
        corrector=corrector,
        anonymizer=anonymizer,
    )


def test_names_are_restored_in_every_text_field_of_the_review(tmp_path: Path) -> None:
    """
    Given  anonymization is on and the review quotes the placeholder in a note
    When   process() runs the proofreading
    Then   the review stored in the cache and returned has the real name, and its offsets still
           point at the words it quotes after the shorter name moved them
    """
    fp, cache, _, _ = _anonymizing_review_processor(
        tmp_path, lambda text, mapping: text.replace("[PERSON_1]", mapping["[PERSON_1]"])
    )

    result = fp.process(tmp_path / "doc.png")

    assert result.answer_review is not None
    note = result.answer_review.edits[0]
    assert note.explanation == "Anna is third person."
    assert (note.parts[0].raw_start, note.parts[0].raw_end) == (5, 9)
    assert _source(result.transcription)[5:9] == note.parts[0].original
    stored = cache.record_correction.call_args.kwargs["answer_review"]
    assert stored["edits"][0]["parts"][0]["original"] == "have"


def test_failed_review_restore_drops_the_review_and_never_logs_the_text(
    tmp_path: Path, caplog
) -> None:
    """
    Given  restoring names into the review fails after the proofread text was restored
    When   process() runs the proofreading
    Then   the file still succeeds without a review, and the log names the file but does not
           contain the student's text
    """
    calls = {"count": 0}

    def restore(text: str, mapping: dict) -> str:
        calls["count"] += 1
        if calls["count"] > 1:
            raise ValueError("bad placeholder")
        return text.replace("[PERSON_1]", mapping["[PERSON_1]"])

    fp, _, _, _ = _anonymizing_review_processor(tmp_path, restore)

    with caplog.at_level("WARNING"):
        result = fp.process(tmp_path / "doc.png")

    assert result.ok is True
    assert result.answer_review is None
    assert _source(result.corrected) == "Anna has gone."
    assert review_unmatched() in result.answer_warnings
    assert "doc.png" in caplog.text
    assert "Anna" not in caplog.text


def test_a_review_that_does_not_fit_the_restored_text_is_dropped_and_says_so(
    tmp_path: Path,
) -> None:
    """
    Given  anonymization is on and the model changed the placeholder, so the review quotes words
           the restored text does not have
    When   process() runs the proofreading
    Then   the corrected text is stored without a review and the warning says the explanations
           were left out
    """
    fp, cache, _, _ = _anonymizing_review_processor(
        tmp_path,
        lambda text, mapping: text.replace("[PERSON_1]", mapping["[PERSON_1]"]),
        original="hve",
    )

    result = fp.process(tmp_path / "doc.png")

    assert result.ok is True
    assert result.answer_review is None
    assert _source(result.corrected) == "Anna has gone."
    assert review_unmatched() in result.answer_warnings
    assert cache.record_correction.call_args.kwargs["answer_review"] is None


def test_failed_correction_fails_the_file_and_stores_nothing(tmp_path: Path) -> None:
    """
    Given  a corrector whose provider call failed
    When   process() is called
    Then   the file fails with the reason the stage gave, and nothing is recorded as a finished
           correction, so the next run asks the model again
    """
    corrector = MagicMock()
    corrector.correct.side_effect = StageError(
        detail("Correction failed"), kind=StageErrorKind.PROVIDER, stage="correction"
    )
    fp, cache_svc, _, _ = _make_processor(tmp_path, corrector=corrector)

    result = fp.process(tmp_path / "doc.png")

    assert result.ok is False
    assert str(result.message) == "Correction failed"
    assert _source(result.corrected) == ""
    cache_svc.record_correction.assert_not_called()


def test_an_unusable_proofreading_saves_the_file_but_stores_no_correction(tmp_path: Path) -> None:
    """
    Given  a corrector whose answer was unusable (a failed outcome with the unchanged source)
    When   process() is called
    Then   the file is saved with the reason as a warning, and the source is not recorded as a
           finished correction, so the next run asks the model again
    """
    corrector = MagicMock()
    corrector.correct.return_value = CorrectionOutcome(
        "extracted text",
        None,
        (detail("The model added text of its own; keeping original text."),),
        failed=True,
    )
    fp, cache_svc, _, _ = _make_processor(tmp_path, corrector=corrector)

    result = fp.process(tmp_path / "doc.png")

    assert result.ok is True
    assert result.warnings == (detail("The model added text of its own; keeping original text."),)
    cache_svc.record_correction.assert_not_called()


def test_a_failed_review_saves_the_file_with_a_warning(tmp_path: Path) -> None:
    """
    Given  a proofread text and an evaluator whose request did not answer
    When   process() is called
    Then   the file is saved with the proofreading, the reason is a warning, and no review is stored
    """
    corrector = MagicMock()
    corrector.correct.return_value = CorrectionOutcome("corrected text")
    evaluator = MagicMock()
    evaluator.evaluate.return_value = EvaluationOutcome(
        "", detail("Evaluation failed (no server).")
    )
    fp, cache_svc, _, _ = _make_processor(tmp_path, corrector=corrector, evaluator=evaluator)

    result = fp.process(tmp_path / "doc.png")

    assert result.ok is True
    assert _source(result.corrected) == "corrected text"
    assert result.evaluation_text == ""
    assert result.warnings == (detail("Evaluation failed (no server)."),)
    cache_svc.record_evaluation.assert_not_called()


def test_the_log_names_how_many_items_were_hidden_before_proofreading(tmp_path: Path) -> None:
    """
    Given  "Remove personal info" on and a corrector
    When   process() runs
    Then   the log names how many items were hidden, as it does without a corrector
    """
    anonymizer = MagicMock()
    anonymizer.anonymize.return_value = ("[PERSON_1] wrote", {"[PERSON_1]": "Anna"})
    anonymizer.restore.side_effect = lambda text, _mapping: text
    corrector = MagicMock()
    corrector.correct.return_value = CorrectionOutcome("[PERSON_1] wrote.")
    events = _ListEvents()
    fp, *_ = _make_processor(tmp_path, corrector=corrector, anonymizer=anonymizer, events=events)

    fp.process(tmp_path / "essay.png")

    assert "→ Personal info removed (1 items)" in events.lines


def test_anonymizer_runs_without_proofreading(tmp_path: Path) -> None:
    """
    Given  "Remove personal info" on and no corrector at all (recognition only)
    When   process() runs
    Then   the extracted text is still anonymized and the log names how many items were hidden
    """
    anonymizer = MagicMock()
    anonymizer.anonymize.return_value = ("[PERSON_1] wrote", {"[PERSON_1]": "Anna"})
    events = _ListEvents()
    fp, *_ = _make_processor(tmp_path, anonymizer=anonymizer, events=events)

    result = fp.process(tmp_path / "essay.png")

    assert result.ok is True
    anonymizer.anonymize.assert_called_once_with("extracted text")
    assert "→ Personal info removed (1 items)" in events.lines
    assert not any("requires" in line.lower() for line in events.lines)


def test_anonymized_text_file_reuses_the_pre_pass_result(tmp_path: Path) -> None:
    """
    Given  recognition only, with the same anonymizer for the stage and the text file
    When   process() runs
    Then   the anonymized text file holds the pre-pass result and spaCy ran once
    """
    anonymizer = MagicMock()
    anonymizer.anonymize.return_value = ("[PERSON_1] wrote", {"[PERSON_1]": "Anna"})
    fp, *_ = _make_processor(
        tmp_path, anonymizer=anonymizer, text_anonymizer=anonymizer, write_text=True
    )

    result = fp.process(tmp_path / "essay.png")

    assert result.ok is True
    anonymizer.anonymize.assert_called_once_with("extracted text")
    assert (tmp_path / "output" / "essay_anonymized.txt").read_text(encoding="utf-8") == (
        "[PERSON_1] wrote"
    )


def test_cached_proofreading_does_not_run_the_anonymizer(tmp_path: Path) -> None:
    """
    Given  a corrector and an anonymizer, and a proofreading that is already cached
    When   process() runs
    Then   no spaCy pass happens: nothing is sent, so nothing needs hiding
    """
    anonymizer = MagicMock()
    corrector = MagicMock()
    state = _make_state(ocr_done=True, reading="raw", correction_done=True, answer_text="ok")
    fp, *_ = _make_processor(
        tmp_path,
        returns=_StubReturns(cache_ctx=_make_ctx(state)),
        corrector=corrector,
        anonymizer=anonymizer,
    )

    result = fp.process(tmp_path / "essay.png")

    assert result.ok is True
    anonymizer.anonymize.assert_not_called()
    corrector.correct.assert_not_called()


def test_anonymizer_failure_fails_only_this_file(tmp_path: Path) -> None:
    """
    Given  proofreading on and an anonymizer that raises (text over spaCy's length limit)
    When   process() runs
    Then   the file fails with a message instead of the exception ending the run, and
           the corrector never saw the text
    """
    anonymizer = MagicMock()
    anonymizer.anonymize.side_effect = ValueError("[E088] Text of length 2000000 exceeds")
    corrector = MagicMock()
    fp, *_ = _make_processor(tmp_path, corrector=corrector, anonymizer=anonymizer)

    result = fp.process(tmp_path / "essay.png")

    assert result.ok is False
    assert "Personal info removal failed" in str(result.message)
    assert "E088" in str(result.message)
    corrector.correct.assert_not_called()


# ── The pieces counter on the console ─────────────────────────────────────


class _BudgetCorrector(Corrector):
    """Corrector with a fixed request budget, so a text can be made to need several parts."""

    def __init__(self, max_chars: int) -> None:
        self._max_chars = max_chars

    def max_text_chars(self, language: str, *, text_format: TextFormat = "plain") -> int | None:
        """Return the fixed budget."""
        del language, text_format
        return self._max_chars

    def correct(
        self, reading: str, language: str, *, text_format: TextFormat = "plain"
    ) -> CorrectionOutcome:
        """Return the text unchanged."""
        del language, text_format
        return CorrectionOutcome(text=reading)


def test_a_text_in_several_parts_is_announced_before_proofreading(tmp_path: Path) -> None:
    """
    Given  a text that needs more than one proofreading request
    When   process() proofreads it
    Then   the console says how many parts, and the count matches the requests made
    """
    events = _ListEvents()
    corrector = ChunkingCorrector(_BudgetCorrector(max_chars=100))
    state = _make_state(ocr_done=True, reading="Ein Satz. " * 60, preview_img="p.png")
    fp, cache_svc, _, _ = _make_processor(
        tmp_path,
        returns=_StubReturns(cache_ctx=_make_ctx(state)),
        corrector=corrector,
        events=events,
    )
    cache_svc.record_correction.return_value = _make_ctx(
        _make_state(correction_done=True, answer_text="x")
    )

    fp.process(tmp_path / "doc.png")

    announced = [line for line in events.lines if line.startswith("→ Proofreading doc.png in")]
    assert len(announced) == 1
    assert announced[0].endswith("parts...")
    assert announced[0] != "→ Proofreading doc.png in 1 parts..."


def test_a_text_that_goes_out_whole_is_not_announced(tmp_path: Path) -> None:
    """
    Given  a text that fits into one proofreading request
    When   process() proofreads it
    Then   the console says nothing about parts: there is no boundary to warn about
    """
    events = _ListEvents()
    corrector = ChunkingCorrector(_BudgetCorrector(max_chars=100_000))
    state = _make_state(ocr_done=True, reading="Ein Satz. " * 60, preview_img="p.png")
    fp, cache_svc, _, _ = _make_processor(
        tmp_path,
        returns=_StubReturns(cache_ctx=_make_ctx(state)),
        corrector=corrector,
        events=events,
    )
    cache_svc.record_correction.return_value = _make_ctx(
        _make_state(correction_done=True, answer_text="x")
    )

    fp.process(tmp_path / "doc.png")

    assert not [line for line in events.lines if "Proofreading" in line]


# ── Text recognition switched off ──────────────────────────────────────────


def test_scan_is_skipped_when_recognition_is_off(tmp_path: Path) -> None:
    """
    Given  a processor with recognition off whose preprocess service refuses page images
    When   process() is called for an image
    Then   the result is skipped (not ok, with the reason), no OCR ran and nothing was cached
    """
    from teachers_teammate.exceptions import RecognitionSwitchedOffError  # noqa: PLC0415
    from teachers_teammate.messages import recognition_off  # noqa: PLC0415

    file = tmp_path / "scan.png"
    file.write_bytes(b"data")
    fp, cache_svc, preprocess_svc, ocr_svc = _make_processor(tmp_path, recognize=False)
    preprocess_svc.preprocess_input.side_effect = RecognitionSwitchedOffError(
        recognition_off(file.name)
    )

    result = fp.process(file)

    assert result.skipped
    assert not result.ok
    assert "switched off" in str(result.message)
    preprocess_svc.preprocess_input.assert_called_once_with(file, allow_images=False)
    assert ocr_svc.calls == []
    cache_svc.record_ocr.assert_not_called()


def test_cached_scan_is_still_processed_when_recognition_is_off(tmp_path: Path) -> None:
    """
    Given  a scan whose recognised text is already stored, and recognition switched off
    When   process() is called
    Then   the stored text is used: nothing needs reading, so the file is not skipped
    """
    state = _make_state(ocr_done=True, reading="cached text", preview_img="p.png")
    file = tmp_path / "scan.png"
    file.write_bytes(b"data")
    fp, _, preprocess_svc, _ = _make_processor(
        tmp_path, returns=_StubReturns(cache_ctx=_make_ctx(state)), recognize=False
    )

    result = fp.process(file)

    assert not result.skipped
    assert _source(result.transcription) == "cached text"
    preprocess_svc.preprocess_input.assert_not_called()


# ── What a run measures ────────────────────────────────────────────────────

_URL = "http://127.0.0.1:11434"


def _figures() -> RequestFigures:
    """Return the figures of one complete request: a second reading, a second writing."""
    return RequestFigures(
        model="gemma4:e4b",
        done_reason="stop",
        prompt_tokens=1000,
        answer_tokens=500,
        total_seconds=2.0,
        load_seconds=0.0,
        prompt_seconds=1.0,
        answer_seconds=1.0,
    )


def _collector(samples: list[tuple[SampleKey, RunSample]]) -> RunStatsCollector:
    """Return a collector that keeps its samples in *samples*."""
    return RunStatsCollector(
        _URL, lambda key, sample: samples.append((key, sample)), FileSpeedStore().stamp
    )


def test_a_cached_correction_gives_no_sample(tmp_path: Path) -> None:
    """
    Given  a cached correction and a collector that would take a sample
    When   process() is called
    Then   nothing is stored, because the step sent no request to measure
    """
    state = _make_state(
        ocr_done=True,
        reading="raw",
        correction_done=True,
        answer_text="cached",
        preview_img="p.png",
    )
    samples: list[tuple[SampleKey, RunSample]] = []
    corrector = MagicMock()
    fp, cache_svc, _, _ = _make_processor(
        tmp_path,
        returns=_StubReturns(cache_ctx=_make_ctx(state)),
        corrector=corrector,
        stats=_collector(samples),
    )
    cache_svc.record_ocr.return_value = _make_ctx(state)

    fp.process(tmp_path / "doc.png")

    corrector.correct.assert_not_called()
    assert samples == []


def test_a_fallback_to_text_mode_gives_no_sample(tmp_path: Path) -> None:
    """
    Given  a corrector that asked for a review, got an unusable answer and fell back to text mode
    When   process() is called
    Then   no sample is stored: the failed review requests would be counted into the text-mode
           answer length
    """
    samples: list[tuple[SampleKey, RunSample]] = []
    collector = _collector(samples)
    corrector = MagicMock()

    def correct(_text: str, _language: str, *, text_format: TextFormat = "plain") -> object:
        collector.record(_figures())
        return CorrectionOutcome("fixed", None, (detail("no explanations"),), fell_back=True)

    corrector.correct.side_effect = correct
    fp, cache_svc, _, _ = _make_processor(tmp_path, corrector=corrector, stats=collector)
    cache_svc.record_correction.return_value = _make_ctx(
        _make_state(correction_done=True, answer_text="fixed")
    )

    fp.process(tmp_path / "doc.png")

    assert samples == []


def test_a_text_mode_correction_is_stored_as_text_mode(tmp_path: Path) -> None:
    """
    Given  a corrector configured for corrections only, and a collector
    When   process() is called
    Then   the sample is stored under the text mode, because that is the answer it wrote
    """
    samples: list[tuple[SampleKey, RunSample]] = []
    collector = _collector(samples)
    corrector = MagicMock()

    def correct(_text: str, _language: str, *, text_format: TextFormat = "plain") -> object:
        collector.record(_figures())
        return CorrectionOutcome("fixed", None, ())

    corrector.correct.side_effect = correct
    fp, cache_svc, _, _ = _make_processor(tmp_path, corrector=corrector, stats=collector)
    cache_svc.record_correction.return_value = _make_ctx(
        _make_state(correction_done=True, answer_text="fixed")
    )

    fp.process(tmp_path / "doc.png")

    assert [key.mode for key, _sample in samples] == ["text"]
    assert [key.step for key, _sample in samples] == [SpeedStep.PROOFREADING]


def test_a_failed_correction_gives_no_sample(tmp_path: Path) -> None:
    """
    Given  a corrector whose provider call failed
    When   process() is called
    Then   no sample is stored: the request of a failed call measures nothing
    """
    samples: list[tuple[SampleKey, RunSample]] = []
    collector = _collector(samples)
    corrector = MagicMock()

    def correct(_text: str, _language: str, *, text_format: TextFormat = "plain") -> object:
        collector.record(_figures())
        raise StageError(detail("boom"), kind=StageErrorKind.PROVIDER, stage="correction")

    corrector.correct.side_effect = correct
    fp, _cache_svc, _, _ = _make_processor(tmp_path, corrector=corrector, stats=collector)

    fp.process(tmp_path / "doc.png")

    assert samples == []
    assert collector.finish(words=1) is None, "the failed step is not left open for the next file"


def test_a_sample_that_cannot_be_saved_does_not_fail_the_file(tmp_path: Path) -> None:
    """
    Given  a collector whose sink fails with an OSError (a full disk)
    When   process() is called
    Then   the file is still processed successfully
    """

    def broken(_key: SampleKey, _sample: RunSample) -> None:
        raise OSError("disk full")

    collector = RunStatsCollector(_URL, broken, FileSpeedStore().stamp)
    corrector = MagicMock()

    def correct(_text: str, _language: str, *, text_format: TextFormat = "plain") -> object:
        collector.record(_figures())
        return CorrectionOutcome("fixed", None, ())

    corrector.correct.side_effect = correct
    fp, cache_svc, _, _ = _make_processor(tmp_path, corrector=corrector, stats=collector)
    cache_svc.record_correction.return_value = _make_ctx(
        _make_state(correction_done=True, answer_text="fixed")
    )

    result = fp.process(tmp_path / "doc.png")

    assert result.ok


# ── The exchange, end to end ───────────────────────────────────────────────

_RAW = "Anna Weber hat ein grosse Hund. Er ist nett."
_CORRECTED = "[PERSON_1] hat einen großen Hund. Er ist nett."


def _exchange_corrector(port: FakePort, *, corrections_only: bool = False) -> ExchangeCorrector:
    """Return the corrector the pipeline runs, over a scripted port."""
    return ExchangeCorrector(
        TextFirstExchange(port, notation=NOTATION),
        spec=ProofreadSpec(
            level="B1",
            steps=CORRECTIONS_ONLY if corrections_only else steps_of(review=True, unclear=True),
        ),
    )


class _MeasuredCorrector(Corrector):
    """A corrector that tells the collector about the request it sends.

    The engines of a run hand every request's figures to the collector; a scripted port has
    none to report, so the test reports one per document.
    """

    def __init__(self, inner: Corrector, collector: RunStatsCollector) -> None:
        self._inner = inner
        self._collector = collector

    def correct(
        self, reading: str, language: str, *, text_format: TextFormat = "plain"
    ) -> CorrectionOutcome:
        """Report one request's statistics and return the exchange's outcome."""
        self._collector.record(_figures())
        return self._inner.correct(reading, language, text_format=text_format)


def _hiding_anonymizer() -> MagicMock:
    """Return an anonymizer that hides one name behind ``[PERSON_1]``."""
    anonymizer = MagicMock()
    anonymizer.anonymize.side_effect = lambda text: (
        text.replace("Anna Weber", "[PERSON_1]"),
        {"[PERSON_1]": "Anna Weber"},
    )
    anonymizer.restore.side_effect = lambda text, mapping: text.replace(
        "[PERSON_1]", mapping["[PERSON_1]"]
    )
    return anonymizer


def test_the_exchange_sends_placeholders_and_stores_the_real_names(tmp_path: Path) -> None:
    """
    Given  a text with a name, an anonymizer that hides it, and a port that answers all three
           steps
    When   process() proofreads the file
    Then   every request carries the placeholder and no real name, and the stored text and the
           stored review carry the name again
    """
    port = FakePort(
        answer(_CORRECTED),
        answer(
            json.dumps(
                {
                    "edits": [
                        {
                            "id": 1,
                            "category": "grammar",
                            "explanation": "[PERSON_1] braucht den Akkusativ.",
                        }
                    ]
                }
            )
        ),
        answer(json.dumps({"unclear": []})),
    )
    samples: list[tuple[SampleKey, RunSample]] = []
    collector = _collector(samples)
    fp, cache_svc, _, _ = _make_processor(
        tmp_path,
        returns=_StubReturns(ocr_return=[_RAW]),
        corrector=_MeasuredCorrector(_exchange_corrector(port), collector),
        anonymizer=_hiding_anonymizer(),
        stats=collector,
    )
    cache_svc.record_correction.return_value = _make_ctx(
        _make_state(correction_done=True, answer_text=_CORRECTED)
    )

    fp.process(tmp_path / "doc.png")

    assert [request.step for request in port.requests] == ["correct", "explain", "unclear"]
    for request in port.requests:
        assert "[PERSON_1]" in request.user
        assert "Anna Weber" not in request.user
    stored = cache_svc.record_correction.call_args.kwargs
    assert stored["answer_text"] == "Anna Weber hat einen großen Hund. Er ist nett."
    assert "Anna Weber" in json.dumps(stored["answer_review"])
    assert [key.mode for key, _sample in samples] == ["exchange"]


@pytest.mark.criterion("AI_Proofreading_Correction_Corrections_Only")
def test_corrections_only_sends_one_request_and_is_stored_as_text(tmp_path: Path) -> None:
    """
    Given  a corrector set to corrections only, and a port that answers step ①
    When   process() proofreads the file
    Then   one request goes out and the sample is stored under the text mode
    """
    port = FakePort(answer(_CORRECTED))
    samples: list[tuple[SampleKey, RunSample]] = []
    collector = _collector(samples)
    fp, cache_svc, _, _ = _make_processor(
        tmp_path,
        returns=_StubReturns(ocr_return=[_RAW]),
        corrector=_MeasuredCorrector(_exchange_corrector(port, corrections_only=True), collector),
        anonymizer=_hiding_anonymizer(),
        stats=collector,
    )
    cache_svc.record_correction.return_value = _make_ctx(
        _make_state(correction_done=True, answer_text=_CORRECTED)
    )

    fp.process(tmp_path / "doc.png")

    assert [request.step for request in port.requests] == ["correct"]
    assert [key.mode for key, _sample in samples] == ["text"]


class _StoppingPort(FakePort):
    """A port that answers step ① and then reports the run as stopped during step ②."""

    def ask_structured(self, req: StepRequest) -> PortAnswer:
        """Stop the run at the first structured step."""
        if req.step == "explain":
            raise RunStoppedError("stopped")
        return super().ask_structured(req)


def test_a_stop_during_step_two_leaves_the_file_stopped_and_stores_nothing(tmp_path: Path) -> None:
    """
    Given  a port that answers step ① and reports the run as stopped during step ②
    When   process() proofreads the file
    Then   the file is stopped, not failed, and nothing of the proofreading is stored
    """
    port = _StoppingPort(answer(_CORRECTED))
    fp, cache_svc, _, _ = _make_processor(
        tmp_path,
        returns=_StubReturns(ocr_return=[_RAW]),
        corrector=_exchange_corrector(port),
    )

    result = fp.process(tmp_path / "doc.png")

    assert result.stopped is True
    assert result.ok is False
    assert [request.step for request in port.requests] == ["correct"]
    cache_svc.record_correction.assert_not_called()


def test_personal_data_left_hidden_becomes_a_warning() -> None:
    """
    Given  a text a proofreading gave back with a stand-in still in it, and one without
    When   the run looks for what stayed hidden
    Then   the first gives a warning naming the token, the second gives none
    """
    mapping = {"[PERSON_1]": "Anna"}

    assert NameHiding.left_hidden("Hallo [PERSON_1].", mapping) is not None
    assert NameHiding.left_hidden("Hallo Anna.", mapping) is None


# ── The places of the scan ─────────────────────────────────────────────────


def _lines(text: str, *, confidence: float = 0.9) -> tuple[ReadLine, ...]:
    """Return one read line, standing on a box in the top left of the page."""
    box = ((0.1, 0.1), (0.9, 0.1), (0.9, 0.2), (0.1, 0.2))
    return (ReadLine(text=text, confidence=confidence, boxes=(box,)),)


def _reader_with_lines(*texts: str) -> MagicMock:
    """Return a built-in reader that gives each of *texts* as one page of one line."""
    reader = MagicMock()
    reader.read.side_effect = [PageReading(text=text, lines=_lines(text)) for text in texts]
    return reader


def _places_stored(cache_svc: MagicMock) -> tuple[Any, ...]:
    """Return the places the file processor asked the cache to keep with the reading."""
    return cache_svc.record_ocr.call_args.kwargs["layout"]


def _alongside_threads() -> list[threading.Thread]:
    """Return the threads that read pages alongside and are still running."""
    return [thread for thread in threading.enumerate() if thread.name == "scan-places"]


def test_the_reader_lines_are_placed_in_the_text_that_was_read(tmp_path: Path) -> None:
    """
    Given  the built-in reader, which gives the lines of the page with their boxes
    When   process() reads the file
    Then   the places it stores with the reading are those lines' ranges in that text
    """
    fp, cache_svc, _, _ = _make_processor(
        tmp_path,
        returns=_StubReturns(ocr_return=["extracted text"], ocr_lines=_lines("extracted text")),
        scan_places=ScanPlaces(None),
    )

    result = fp.process(tmp_path / "doc.png")

    assert result.ok is True
    (place,) = _places_stored(cache_svc)
    assert (place.page, place.start, place.end) == (0, 0, len("extracted text"))
    assert place.confidence == 0.9


def test_places_switched_off_are_not_made(tmp_path: Path) -> None:
    """
    Given  the built-in reader's lines, and a run that keeps no places (``scan_marks`` off)
    When   process() reads the file
    Then   the reading is stored without places
    """
    fp, cache_svc, _, _ = _make_processor(
        tmp_path,
        returns=_StubReturns(ocr_return=["extracted text"], ocr_lines=_lines("extracted text")),
    )

    result = fp.process(tmp_path / "doc.png")

    assert result.ok is True
    assert _places_stored(cache_svc) == ()


def test_a_reader_without_lines_and_no_reader_alongside_keeps_no_places(tmp_path: Path) -> None:
    """
    Given  an Ollama reader, whose readings carry no lines, and no built-in reader beside it
    When   process() reads the file
    Then   the reading keeps no places, and the file is read as before
    """
    fp, cache_svc, _, _ = _make_processor(tmp_path, scan_places=ScanPlaces(None))

    result = fp.process(tmp_path / "doc.png")

    assert result.ok is True
    assert _places_stored(cache_svc) == ()


def test_the_built_in_reader_reads_each_page_alongside_an_ollama_reader(tmp_path: Path) -> None:
    """
    Given  an Ollama reader of two pages, and the built-in reader beside it
    When   process() reads the file
    Then   each page is read a second time by the built-in reader, and each line keeps its page
    """
    pages = [tmp_path / "p1.png", tmp_path / "p2.png"]
    texts = ["Die Katze sitzt.", "Der Hund bellt."]
    reader = _reader_with_lines(*texts)
    fp, cache_svc, _, _ = _make_processor(
        tmp_path,
        returns=_StubReturns(ocr_return=texts, preprocess_return=(pages, [], pages[0], None)),
        scan_places=ScanPlaces(reader),
    )

    result = fp.process(tmp_path / "doc.pdf")

    assert result.ok is True
    raw = cache_svc.record_ocr.call_args.kwargs["reading"]
    placed = _places_stored(cache_svc)
    assert [place.page for place in placed] == [0, 1]
    assert [raw[place.start : place.end] for place in placed] == texts
    assert [c.args[0] for c in reader.read.call_args_list] == pages
    assert _alongside_threads() == []


def test_the_run_says_it_waits_for_the_reading_alongside(tmp_path: Path) -> None:
    """
    Given  an Ollama reader that is done while the built-in reader beside it is still on its page
    When   process() reads the file
    Then   the run says it is finding the lines before it waits, and keeps the places
    """
    said = threading.Event()

    class _Said(_ListEvents):
        def __call__(self, event: Any) -> None:
            super().__call__(event)
            if isinstance(event, PlacingLines):
                said.set()

    def _read(*_args: object, **_kwargs: object) -> PageReading:
        said.wait(5)
        return PageReading(text="Die Katze sitzt.", lines=_lines("Die Katze sitzt."))

    reader = MagicMock()
    reader.read.side_effect = _read
    events = _Said()
    fp, cache_svc, _, _ = _make_processor(
        tmp_path,
        returns=_StubReturns(ocr_return=["Die Katze sitzt."]),
        scan_places=ScanPlaces(reader),
        events=events,
    )

    fp.process(tmp_path / "doc.png")

    assert report_text.PLACING_LINES.strip() in events.lines
    assert len(_places_stored(cache_svc)) == 1


def test_a_page_the_built_in_reader_cannot_read_costs_only_the_places(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """
    Given  an Ollama reader and a built-in reader that fails on the page
    When   process() reads the file
    Then   the file is stored as read, with no places, and the log line says why
    """
    reader = MagicMock()
    reader.read.side_effect = OCRError(detail("model crashed"))
    fp, cache_svc, _, _ = _make_processor(tmp_path, scan_places=ScanPlaces(reader))

    with caplog.at_level(logging.WARNING):
        result = fp.process(tmp_path / "doc.png")

    assert result.ok is True
    assert _places_stored(cache_svc) == ()
    assert "A page read for the places failed" in caplog.text


def test_a_failure_of_the_placing_costs_only_the_places(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Given  lines that cannot be placed, because the placing itself fails
    When   process() reads the file
    Then   the reading is stored all the same, without places, and the log says so
    """
    monkeypatch.setattr(
        "teachers_teammate.application.engines._scan_places.places",
        MagicMock(side_effect=ValueError("broken")),
    )
    fp, cache_svc, _, _ = _make_processor(
        tmp_path,
        returns=_StubReturns(ocr_return=["extracted text"], ocr_lines=_lines("extracted text")),
        scan_places=ScanPlaces(None),
    )

    with caplog.at_level(logging.WARNING):
        result = fp.process(tmp_path / "doc.png")

    assert result.ok is True
    assert cache_svc.record_ocr.call_args.kwargs["reading"] == "extracted text"
    assert _places_stored(cache_svc) == ()
    assert "The places of doc.png stay away" in caplog.text


def test_a_stop_while_the_built_in_reader_reads_keeps_the_reading(tmp_path: Path) -> None:
    """
    Given  an Ollama reader, the built-in reader beside it, and "Stop now" pressed during its read
    When   process() reads the file
    Then   the reading the Ollama reader gave is stored, without places
    """
    stop = threading.Event()
    read = threading.Event()

    def _stopped(*_args: Any, **_kwargs: Any) -> PageReading:
        read.wait(timeout=5)  # the run's own reader answers first; the stop comes while it reads
        stop.set()
        raise RunStoppedError

    reader = MagicMock()
    reader.read.side_effect = _stopped
    fp, cache_svc, _, run_reader = _make_processor(
        tmp_path, stop_event=stop, scan_places=ScanPlaces(reader, stop)
    )
    run_reader.on_read = lambda _page: read.set()

    fp.process(tmp_path / "doc.png")

    assert cache_svc.record_ocr.call_args.kwargs["reading"] == "extracted text"
    assert _places_stored(cache_svc) == ()


def test_a_failed_reading_lets_the_reading_alongside_go(tmp_path: Path) -> None:
    """
    Given  an Ollama reader that fails, and the built-in reader reading alongside
    When   process() reads the file
    Then   the file fails on the Ollama reader's error, and no reading alongside is left running
    """
    reader = _reader_with_lines("extracted text")
    fp, cache_svc, _, ocr_svc = _make_processor(tmp_path, scan_places=ScanPlaces(reader))
    ocr_svc.error = StageError(
        detail("the server went away"), kind=StageErrorKind.ENGINE, stage="ocr"
    )

    result = fp.process(tmp_path / "doc.png")

    assert result.ok is False
    cache_svc.record_ocr.assert_not_called()
    assert _alongside_threads() == []


def test_a_stored_reading_without_places_is_not_read_for_them(tmp_path: Path) -> None:
    """
    Given  a reading stored without places, and its pages still on disk
    When   process() finds the reading in the cache
    Then   nothing is read: the places come only with a new reading
    """
    state = _make_state(
        ocr_done=True, reading="extracted text", preview_img=str(tmp_path / "p.png")
    )
    reader = _reader_with_lines("extracted text")
    fp, cache_svc, _, ocr_svc = _make_processor(
        tmp_path, returns=_StubReturns(cache_ctx=_make_ctx(state)), scan_places=ScanPlaces(reader)
    )

    result = fp.process(tmp_path / "doc.png")

    assert result.ok is True
    assert ocr_svc.calls == []
    reader.read.assert_not_called()
    cache_svc.record_ocr.assert_not_called()


def test_a_text_that_was_not_read_keeps_no_places(tmp_path: Path) -> None:
    """
    Given  a PDF with page images that brings its own text layer, and the built-in reader beside
           the run (the teacher's transcription takes the same way, as the text it brings)
    When   process() is called
    Then   nothing is read for places: no page of it was read by an engine
    """
    page = tmp_path / "p.png"
    prepared = PreparedInput([page], [()], page, "plain text content", "pdf_text_layer")
    reader = _reader_with_lines("plain text content")
    fp, cache_svc, _, ocr_svc = _make_processor(
        tmp_path,
        returns=_StubReturns(preprocess_return=prepared),
        scan_places=ScanPlaces(reader),
    )

    result = fp.process(tmp_path / "doc.pdf")

    assert result.ok is True
    assert ocr_svc.calls == []
    reader.read.assert_not_called()
    assert _places_stored(cache_svc) == ()
