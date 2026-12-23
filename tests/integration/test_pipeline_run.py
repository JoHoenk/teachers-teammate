"""Integration tests for teachers_teammate.application.run._session.RunBatch.

These exercise the composition root end to end: a real ``RunBatch`` wired to
real ``StateRepository`` / ``PreviewImageStore`` / cache services, with only the
stage constructors (OCR engine, LLM corrector/evaluator, DOCX builder) patched.
The focus is on observable run() behaviour — return codes, persisted cache
state, generated DOCX files, callback invocation, engine selection, the Ollama
reachability gate, and run_preview_only.

Per-file stage branching is unit-tested directly against ``FileProcessor`` in
``tests/adapters/test_file_processor.py``; the OCR-page loop in
``tests/adapters/test_ocr_stage_service.py``; and the cache/correction/evaluation
scenarios in ``tests/integration/test_pipeline_scenarios.py``.
"""

from __future__ import annotations

from collections.abc import Sequence
import dataclasses
from pathlib import Path
import threading
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from teachers_teammate.domain.evaluation import EvaluationOutcome
from teachers_teammate.domain.page_preparation import PreparationRecipe, PreparedPage
from teachers_teammate.domain.proofreading.result import CorrectionOutcome
from teachers_teammate.domain.run_events import (
    FileDone,
    FileStarted,
    QueueReading,
    ReadingDone,
    RemarkKind,
    StepSource,
    StepStarted,
)
from teachers_teammate.domain.run_summary import FileOutcome, FileStatus
from teachers_teammate.domain.setting_values import PreprocessMethod
from teachers_teammate.domain.task_text import TaskTextFound
from teachers_teammate.exceptions import OCRError, RunStoppedError, StageError, StageErrorKind
from teachers_teammate.messages import Message, detail
from teachers_teammate.infrastructure.file_discovery import FileDiscovery
from teachers_teammate.application.ports import Corrector, NameHider
from teachers_teammate.domain.anonymization import AnonymizationMap
from teachers_teammate.infrastructure.speed_store import FileSpeedStore
from teachers_teammate.infrastructure.model_files import ModelStore
from teachers_teammate.application.run import RunBatch
from teachers_teammate.infrastructure.state_repository import StateRepository
from teachers_teammate.infrastructure.storage_root import document_stem, resolve_artifact_dir
from tests.conftest import make_config, pipeline_dependencies, with_settings
from tests.fakes.fake_page_reader import FakePagePreparer, FakePageReader
from tests.fakes.fake_corrector import FakeCorrector
from tests.fakes.fake_ollama import UNREACHABLE_URL, FakeOllama
from tests.fakes.fake_reader import mock_reader
from tests.fakes.recorded_events import RecordedEvents

# ── Helpers ────────────────────────────────────────────────────────────────


def _place_image(input_dir: Path, name: str = "page.png", *, shadow: bool = False) -> Path:
    """Write a test PNG into *input_dir* and return its path.

    With *shadow* the page is lit from the right (brightness 40 % at the left edge), so the
    automatic preparation has something to do.
    """
    from PIL import Image, ImageDraw, ImageFont  # noqa: PLC0415

    img = Image.new("RGB", (400, 120), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=48)
    draw.text((20, 30), "Hello World", fill=(0, 0, 0), font=font)
    if shadow:
        import numpy as np  # noqa: PLC0415

        gradient = np.linspace(0.4, 1.0, img.width)[None, :, None]
        img = Image.fromarray((np.asarray(img, dtype=np.float32) * gradient).astype(np.uint8))
    path = input_dir / name
    img.save(path)
    return path


# ── RunBatch.run() happy path ───────────────────────────────────────────


def test_pipeline_run_processes_image_and_persists_ocr_state(tmp_path: Path) -> None:
    """
    Given  one PNG in input_dir and a mocked PpOcrProcessor returning "hello world"
    When   RunBatch.run() is called
    Then   returns 0 and JSON cache state stores the extracted OCR text
    """
    cfg = make_config(
        tmp_path,
        ocr_engine="ppocr",
        correction_enabled=False,
        docx_enabled=False,
        preprocess_method="none",
    )
    _place_image(cfg.input_dir)

    mock_proc = mock_reader()
    mock_proc.process_image.return_value = "hello world"

    with patch(
        "teachers_teammate.composition.PpOcrProcessor",
        return_value=mock_proc,
    ):
        rc = (
            RunBatch(
                cfg,
                FileDiscovery().collect_input_files(cfg),
                dependencies=pipeline_dependencies(tmp_path),
            )
            .run()
            .exit_code
        )

    assert rc == 0
    source = cfg.input_dir / "page.png"
    state = StateRepository(resolve_artifact_dir(cfg.output_dir) / "state").load(source)
    assert state is not None
    assert state.reading == "hello world"


def test_pipeline_run_returns_0_when_no_input_files(tmp_path: Path) -> None:
    """
    Given  an empty input directory
    When   RunBatch.run() is called
    Then   returns 0 (nothing to do is a successful no-op)
    """
    cfg = make_config(
        tmp_path,
        ocr_engine="ppocr",
        correction_enabled=False,
        docx_enabled=False,
    )
    with patch(
        "teachers_teammate.composition.PpOcrProcessor",
        return_value=MagicMock(),
    ):
        rc = (
            RunBatch(
                cfg,
                FileDiscovery().collect_input_files(cfg),
                dependencies=pipeline_dependencies(tmp_path),
            )
            .run()
            .exit_code
        )

    assert rc == 0


def test_pipeline_run_returns_1_on_ocr_failure(tmp_path: Path) -> None:
    """
    Given  one PNG and a mocked OCR processor that raises OCRError
    When   RunBatch.run() is called
    Then   returns 1 (failed file)
    """
    cfg = make_config(
        tmp_path,
        ocr_engine="ppocr",
        correction_enabled=False,
        docx_enabled=False,
        preprocess_method="none",
    )
    _place_image(cfg.input_dir)

    mock_proc = mock_reader()
    mock_proc.process_image.side_effect = OCRError(detail("model crashed"))

    with patch(
        "teachers_teammate.composition.PpOcrProcessor",
        return_value=mock_proc,
    ):
        rc = (
            RunBatch(
                cfg,
                FileDiscovery().collect_input_files(cfg),
                dependencies=pipeline_dependencies(tmp_path),
            )
            .run()
            .exit_code
        )

    assert rc == 1


@pytest.mark.criterion("Batch_OCR_Processing_Mixed_Folder_Runs_The_Ticked_Steps")
def test_pipeline_run_processes_multiple_files(tmp_path: Path) -> None:
    """
    Given  three PNG files in input_dir and a mocked OCR processor
    When   RunBatch.run() is called
    Then   returns 0 and three state records contain OCR text
    """
    cfg = make_config(
        tmp_path,
        ocr_engine="ppocr",
        correction_enabled=False,
        docx_enabled=False,
        preprocess_method="none",
    )
    for name in ("a.png", "b.png", "c.png"):
        _place_image(cfg.input_dir, name)

    mock_proc = mock_reader()
    mock_proc.process_image.return_value = "text"

    with patch(
        "teachers_teammate.composition.PpOcrProcessor",
        return_value=mock_proc,
    ):
        rc = (
            RunBatch(
                cfg,
                FileDiscovery().collect_input_files(cfg),
                dependencies=pipeline_dependencies(tmp_path),
            )
            .run()
            .exit_code
        )

    assert rc == 0
    repo = StateRepository(resolve_artifact_dir(cfg.output_dir) / "state")
    assert repo.load(cfg.input_dir / "a.png") is not None
    assert repo.load(cfg.input_dir / "b.png") is not None
    assert repo.load(cfg.input_dir / "c.png") is not None


@pytest.mark.criterion("Selective_Queue_Execution_Run_Selected_Takes_The_Selection")
def test_pipeline_run_processes_selected_sources_only(tmp_path: Path) -> None:
    """
    Given  three PNG files and a run given a single file path
    When   RunBatch.run() is called
    Then   only the selected file is processed and persisted in state
    """
    cfg = make_config(
        tmp_path,
        ocr_engine="ppocr",
        correction_enabled=False,
        docx_enabled=False,
        preprocess_method="none",
    )
    for name in ("a.png", "b.png", "c.png"):
        _place_image(cfg.input_dir, name)

    mock_proc = mock_reader()
    mock_proc.process_image.return_value = "text"
    selected_path = str((cfg.input_dir / "b.png").resolve())

    with patch(
        "teachers_teammate.composition.PpOcrProcessor",
        return_value=mock_proc,
    ):
        rc = (
            RunBatch(cfg, [Path(selected_path)], dependencies=pipeline_dependencies(tmp_path))
            .run()
            .exit_code
        )

    assert rc == 0
    repo = StateRepository(resolve_artifact_dir(cfg.output_dir) / "state")
    assert repo.load(cfg.input_dir / "a.png") is None
    assert repo.load(cfg.input_dir / "b.png") is not None
    assert repo.load(cfg.input_dir / "c.png") is None


@pytest.mark.criterion("Selective_Queue_Execution_Run_Selected_Takes_The_Selection")
def test_pipeline_selected_sources_disambiguate_duplicate_basenames(tmp_path: Path) -> None:
    """
    Given  two files with the same basename in different subdirectories
    When   RunBatch.run() is called with one selected source path
    Then   only that exact source path is processed
    """
    cfg = make_config(
        tmp_path,
        ocr_engine="ppocr",
        correction_enabled=False,
        docx_enabled=False,
        preprocess_method="none",
        recursive=True,
    )
    left = cfg.input_dir / "left"
    right = cfg.input_dir / "right"
    left.mkdir(parents=True, exist_ok=True)
    right.mkdir(parents=True, exist_ok=True)
    left_page = _place_image(left, "page.png")
    right_page = _place_image(right, "page.png")

    mock_proc = mock_reader()
    mock_proc.process_image.return_value = "text"

    with patch(
        "teachers_teammate.composition.PpOcrProcessor",
        return_value=mock_proc,
    ):
        rc = (
            RunBatch(
                cfg, [Path(str(right_page.resolve()))], dependencies=pipeline_dependencies(tmp_path)
            )
            .run()
            .exit_code
        )

    assert rc == 0
    repo = StateRepository(resolve_artifact_dir(cfg.output_dir) / "state")
    assert repo.load(left_page) is None
    assert repo.load(right_page) is not None


def test_pipeline_run_returns_1_when_any_file_fails(tmp_path: Path) -> None:
    """
    Given  two files and OCR that fails on the second call
    When   RunBatch.run() is called
    Then   returns 1 (at least one failure)
    """
    cfg = make_config(
        tmp_path,
        ocr_engine="ppocr",
        correction_enabled=False,
        docx_enabled=False,
        preprocess_method="none",
    )
    _place_image(cfg.input_dir, "first.png")
    _place_image(cfg.input_dir, "second.png")

    mock_proc = mock_reader()
    mock_proc.process_image.side_effect = ["success text", OCRError(detail("fail"))]

    with patch(
        "teachers_teammate.composition.PpOcrProcessor",
        return_value=mock_proc,
    ):
        rc = (
            RunBatch(
                cfg,
                FileDiscovery().collect_input_files(cfg),
                dependencies=pipeline_dependencies(tmp_path),
            )
            .run()
            .exit_code
        )

    assert rc == 1


@pytest.mark.criterion("Batch_OCR_Processing_Failed_File_Does_Not_End_The_Run")
def test_each_failing_stage_fails_its_own_file_and_the_run_goes_on(tmp_path: Path) -> None:
    """
    Given  three images whose reading, proofreading and anonymization fail in turn
    When   RunBatch.run() is called
    Then   every file failed with the sentence of its own stage, and every file was attempted
    """
    cfg = make_config(
        tmp_path,
        ocr_engine="ppocr",
        correction_enabled=True,
        anonymization_enabled=True,
        docx_enabled=False,
        correction_provider="openai",
        preprocess_method="none",
    )
    # In the order they are read: anonymize.png, proofread.png, read.png.
    _place_image(cfg.input_dir, "anonymize.png")
    _place_image(cfg.input_dir, "proofread.png")
    _place_image(cfg.input_dir, "read.png")

    mock_ocr = mock_reader()
    mock_ocr.process_image.side_effect = [
        "names here",
        "prose",
        OCRError(detail("model crashed")),
    ]

    class _FailingCorrector(Corrector):
        """A provider that does not answer at all."""

        def correct(self, reading, language, *, text_format="plain") -> CorrectionOutcome:
            raise StageError(
                detail("The model did not answer."),
                kind=StageErrorKind.PROVIDER,
                stage="correction",
            )

    class _FailingAnonymizer(NameHider):
        """A name model that cannot be loaded, for the one text that has names in it."""

        def anonymize(self, text: str) -> tuple[str, AnonymizationMap]:
            if "names" in text:
                raise RuntimeError("no name model")
            return text, {}

        def restore(self, text: str, mapping: AnonymizationMap) -> str:
            return text

    recorded = RecordedEvents()
    with (
        patch(
            "teachers_teammate.composition.PpOcrProcessor",
            return_value=mock_ocr,
        ),
        patch("teachers_teammate.composition.build_llm", return_value=MagicMock()),
    ):
        summary = RunBatch(
            cfg,
            FileDiscovery().collect_input_files(cfg),
            dependencies=pipeline_dependencies(
                tmp_path,
                events=recorded,
                corrector=_FailingCorrector(),
                anonymizer=lambda _config: (_FailingAnonymizer(), None),
            ),
        ).run()

    assert summary.failed == ("anonymize.png", "proofread.png", "read.png")
    outcomes = [event.outcome for event in recorded.of(FileDone)]
    assert [outcome.status for outcome in outcomes] == [FileStatus.FAILED] * 3
    reasons = {outcome.name: str(outcome.error) for outcome in outcomes}
    assert reasons["read.png"] == "OCR failed (image): model crashed"
    assert reasons["proofread.png"] == "The model did not answer."
    assert reasons["anonymize.png"] == "Personal info removal failed: no name model"


@pytest.mark.criterion("Config_Aware_Cache_Reuse_Unchanged_Run_Asks_Nothing_Again")
def test_pipeline_cache_reuses_ocr_when_input_hash_unchanged(tmp_path: Path) -> None:
    """
    Given  one PNG already processed once
    When   RunBatch.run() is called again with unchanged input
    Then   cached OCR output is reused and OCR processor is not called
    """
    cfg = make_config(
        tmp_path,
        ocr_engine="ppocr",
        correction_enabled=False,
        docx_enabled=False,
        preprocess_method="none",
    )
    _place_image(cfg.input_dir, "page.png")

    first_ocr = mock_reader()
    first_ocr.process_image.return_value = "first-run"
    with patch(
        "teachers_teammate.composition.PpOcrProcessor",
        return_value=first_ocr,
    ):
        first_rc = (
            RunBatch(
                cfg,
                FileDiscovery().collect_input_files(cfg),
                dependencies=pipeline_dependencies(tmp_path),
            )
            .run()
            .exit_code
        )

    assert first_rc == 0

    second_ocr = mock_reader()
    second_ocr.process_image.side_effect = OCRError(detail("should not be called"))
    with patch(
        "teachers_teammate.composition.PpOcrProcessor",
        return_value=second_ocr,
    ):
        second_rc = (
            RunBatch(
                cfg,
                FileDiscovery().collect_input_files(cfg),
                dependencies=pipeline_dependencies(tmp_path),
            )
            .run()
            .exit_code
        )

    assert second_rc == 0
    second_ocr.process_image.assert_not_called()


def test_pipeline_persists_preview_artifact_for_none_preprocess(tmp_path: Path) -> None:
    """
    Given  preprocess_method='none' and one image input
    When   RunBatch.run() completes
    Then   preview image is persisted at the canonical preprocessed artifact path
    """
    cfg = make_config(
        tmp_path,
        ocr_engine="ppocr",
        correction_enabled=False,
        docx_enabled=False,
        preprocess_method="none",
    )
    _place_image(cfg.input_dir, "page.png")

    mock_ocr = mock_reader()
    mock_ocr.process_image.return_value = "text"
    with patch(
        "teachers_teammate.composition.PpOcrProcessor",
        return_value=mock_ocr,
    ):
        rc = (
            RunBatch(
                cfg,
                FileDiscovery().collect_input_files(cfg),
                dependencies=pipeline_dependencies(tmp_path),
            )
            .run()
            .exit_code
        )

    assert rc == 0
    state = StateRepository(resolve_artifact_dir(cfg.output_dir) / "state").load(
        cfg.input_dir / "page.png"
    )
    assert state is not None
    assert Path(state.preview_img).name == (
        f"{document_stem(cfg.input_dir / 'page.png')}_preprocessed.png"
    )
    assert Path(state.preview_img).exists()


def test_pipeline_reports_progress_and_keeps_original_for_the_automatic_preparation(
    tmp_path: Path,
) -> None:
    """
    Given  the automatic preparation, a stubbed built-in reader and one unevenly lit image input
    When   RunBatch.run() completes
    Then   the log narrates preprocessing then OCR, on_stage_started fires for both stages,
           and the state records the applied steps plus a persisted original page
    """
    cfg = make_config(
        tmp_path,
        ocr_engine="ppocr",
        correction_enabled=False,
        docx_enabled=False,
        preprocess_method="auto",
    )
    page = _place_image(cfg.input_dir, "page.png", shadow=True)

    recorded = RecordedEvents()

    mock_ocr = mock_reader()
    mock_ocr.process_image.return_value = "text"
    with patch(
        "teachers_teammate.composition.PpOcrProcessor",
        return_value=mock_ocr,
    ):
        rc = (
            RunBatch(
                cfg,
                FileDiscovery().collect_input_files(cfg),
                dependencies=pipeline_dependencies(tmp_path, events=recorded),
            )
            .run()
            .exit_code
        )

    assert rc == 0
    narrative = [
        line.strip()
        for line in recorded.texts()
        if line.strip().startswith("→") and ("Preprocessing" in line or "OCR" in line)
    ]
    assert narrative[0] == "→ Preprocessing..."
    assert narrative[1].startswith("→ Preprocessing done:")
    assert "light" in narrative[1]
    assert narrative[2:] == ["→ Running OCR...", "→ OCR done (1 page(s))"]
    assert [
        (event.file.name, event.step)
        for event in recorded.of(StepStarted)
        if event.source is StepSource.RUN and event.file is not None
    ] == [("page.png", "preprocessing"), ("page.png", "ocr")]
    state = StateRepository(resolve_artifact_dir(cfg.output_dir) / "state").load(page)
    assert state is not None
    assert state.preprocess_steps is not None
    assert "light" in state.preprocess_steps
    assert Path(state.original_img).name == (
        f"{document_stem(cfg.input_dir / 'page.png')}_original.png"
    )
    assert Path(state.original_img).exists()


@pytest.mark.criterion("Config_Aware_Cache_Reuse_Reading_Settings_Read_Again")
def test_pipeline_reruns_ocr_when_preprocess_method_changes(tmp_path: Path) -> None:
    """
    Given  a file processed once with preprocess_method='none'
    When   preprocess_method changes to 'auto' and pipeline runs again
    Then   OCR stage is invalidated and OCR processor is called again
    """
    cfg = make_config(
        tmp_path,
        ocr_engine="ppocr",
        correction_enabled=False,
        docx_enabled=False,
        preprocess_method="none",
    )
    _place_image(cfg.input_dir, "page.png")

    first_ocr = mock_reader()
    first_ocr.process_image.return_value = "first"
    with patch(
        "teachers_teammate.composition.PpOcrProcessor",
        return_value=first_ocr,
    ):
        first_rc = (
            RunBatch(
                cfg,
                FileDiscovery().collect_input_files(cfg),
                dependencies=pipeline_dependencies(tmp_path),
            )
            .run()
            .exit_code
        )

    assert first_rc == 0

    cfg = dataclasses.replace(cfg, ocr=dataclasses.replace(cfg.ocr, preprocess_method="auto"))
    second_ocr = mock_reader()
    second_ocr.process_image.return_value = "second"
    with patch(
        "teachers_teammate.composition.PpOcrProcessor",
        return_value=second_ocr,
    ):
        second_rc = (
            RunBatch(
                cfg,
                FileDiscovery().collect_input_files(cfg),
                dependencies=pipeline_dependencies(tmp_path),
            )
            .run()
            .exit_code
        )

    assert second_rc == 0
    second_ocr.process_image.assert_called_once()


def test_pipeline_keeps_output_dir_docx_only(tmp_path: Path) -> None:
    """
    Given  a normal run with DOCX output enabled
    When   RunBatch.run() completes successfully
    Then   output_dir contains only the DOCX file and no preview/preprocess artifacts
    """
    cfg = make_config(
        tmp_path,
        ocr_engine="ppocr",
        correction_enabled=False,
        docx_enabled=True,
        preprocess_method="none",
    )
    _place_image(cfg.input_dir, "page.png")

    mock_proc = mock_reader()
    mock_proc.process_image.return_value = "hello world"

    with patch(
        "teachers_teammate.composition.PpOcrProcessor",
        return_value=mock_proc,
    ):
        rc = (
            RunBatch(
                cfg,
                FileDiscovery().collect_input_files(cfg),
                dependencies=pipeline_dependencies(tmp_path),
            )
            .run()
            .exit_code
        )

    assert rc == 0
    output_entries = sorted(path.name for path in cfg.output_dir.iterdir())
    assert output_entries == ["page.docx"]


# ── Callbacks ──────────────────────────────────────────────────────────────


def test_pipeline_callbacks_are_invoked(tmp_path: Path) -> None:
    """
    Given  on_file_started, on_ocr_done, on_file_done callbacks and one image
    When   RunBatch.run() is called
    Then   each callback is called once with arguments that include the filename
    """
    cfg = make_config(
        tmp_path,
        ocr_engine="ppocr",
        correction_enabled=False,
        docx_enabled=False,
        preprocess_method="none",
    )
    _place_image(cfg.input_dir, "page.png")

    recorded = RecordedEvents()

    mock_proc = mock_reader()
    mock_proc.process_image.return_value = "extracted"

    with patch(
        "teachers_teammate.composition.PpOcrProcessor",
        return_value=mock_proc,
    ):
        RunBatch(
            cfg,
            FileDiscovery().collect_input_files(cfg),
            dependencies=pipeline_dependencies(tmp_path, events=recorded),
        ).run()

    assert [event.file.name for event in recorded.of(FileStarted)] == ["page.png"]
    assert [event.file.name for event in recorded.of(ReadingDone) if event.file is not None] == [
        "page.png"
    ]
    assert [(event.outcome.name, event.outcome.status) for event in recorded.of(FileDone)] == [
        ("page.png", FileStatus.SAVED)
    ]


def _reading_pass(recorded: RecordedEvents) -> list[tuple[str, str]]:
    """Return what the run said about the reading pass, as ``(what, name)``, in order."""
    said: list[tuple[str, str]] = []
    for event in recorded.events:
        if isinstance(event, QueueReading):
            said.append(("read", event.file.name))
        elif isinstance(event, FileStarted):
            said.append(("turn", event.file.name))
        elif (
            isinstance(event, ReadingDone) and event.file is not None and not event.in_reading_pass
        ):
            said.append(("ocr", event.file.name))
    return said


def test_the_reading_pass_reports_each_file_and_reads_it_once(tmp_path: Path) -> None:
    """
    Given  three images, the task text switch on, and a marking that records what it is given
    When   RunBatch.run() is called
    Then   the reading pass names each file before its turn, the marking sees the queue, each
           page is read once, and the reading is announced once per file, in its turn
    """
    cfg = make_config(
        tmp_path,
        ocr_engine="ppocr",
        correction_enabled=False,
        docx_enabled=False,
        preprocess_method="none",
    )
    for name in ("a.png", "b.png", "c.png"):
        _place_image(cfg.input_dir, name)
    recorded = RecordedEvents()
    marked: list[list[str]] = []

    class _Marker:
        def mark_a_queue(self, config: object, files: Sequence[Path]) -> TaskTextFound:
            marked.append([file.name for file in files])
            return TaskTextFound()

    mock_proc = mock_reader()
    mock_proc.process_image.return_value = "extracted"

    with patch(
        "teachers_teammate.composition.PpOcrProcessor",
        return_value=mock_proc,
    ):
        summary = RunBatch(
            cfg,
            FileDiscovery().collect_input_files(cfg),
            dependencies=pipeline_dependencies(tmp_path, events=recorded, task_text=_Marker()),
        ).run()

    assert summary.succeeded == ("a.png", "b.png", "c.png")
    assert _reading_pass(recorded) == [
        ("read", "a.png"),
        ("read", "b.png"),
        ("read", "c.png"),
        ("turn", "a.png"),
        ("ocr", "a.png"),
        ("turn", "b.png"),
        ("ocr", "b.png"),
        ("turn", "c.png"),
        ("ocr", "c.png"),
    ]
    assert marked == [["a.png", "b.png", "c.png"]]
    assert mock_proc.process_image.call_count == 3


class _NoTaskText:
    """Finds no printed text in any queue."""

    def mark_a_queue(self, config: object, files: Sequence[Path]) -> TaskTextFound:
        return TaskTextFound()


def test_a_stop_in_the_reading_pass_proofreads_nothing(tmp_path: Path) -> None:
    """
    Given  three images and "Stop after this file" pressed while the reading pass reads the first
    When   RunBatch.run() is called
    Then   the first keeps its reading, the others are not read, and every file is not started
    """
    cfg = make_config(
        tmp_path,
        ocr_engine="ppocr",
        correction_enabled=False,
        docx_enabled=False,
        preprocess_method="none",
    )
    for name in ("a.png", "b.png", "c.png"):
        _place_image(cfg.input_dir, name)
    stop_after = threading.Event()

    def read(*_args: object, **_kwargs: object) -> str:
        stop_after.set()
        return "text of the first page"

    mock_proc = mock_reader()
    mock_proc.process_image.side_effect = read

    with patch(
        "teachers_teammate.composition.PpOcrProcessor",
        return_value=mock_proc,
    ):
        summary = RunBatch(
            cfg,
            FileDiscovery().collect_input_files(cfg),
            stop_after_file_event=stop_after,
            dependencies=pipeline_dependencies(tmp_path, task_text=_NoTaskText()),
        ).run()

    assert summary.succeeded == ()
    assert summary.not_started == ("a.png", "b.png", "c.png")
    assert mock_proc.process_image.call_count == 1


# ── Stop event ─────────────────────────────────────────────────────────────


def test_pipeline_stops_when_stop_event_is_set_before_first_file(tmp_path: Path) -> None:
    """
    Given  a stop_event that is already set and two images in input_dir
    When   RunBatch.run() is called
    Then   returns 0 and no OCR is performed
    """
    cfg = make_config(
        tmp_path,
        ocr_engine="ppocr",
        correction_enabled=False,
        docx_enabled=False,
        preprocess_method="none",
    )
    _place_image(cfg.input_dir, "first.png")
    _place_image(cfg.input_dir, "second.png")

    stop = threading.Event()
    stop.set()

    mock_proc = mock_reader()
    mock_proc.process_image.return_value = "text"

    with patch(
        "teachers_teammate.composition.PpOcrProcessor",
        return_value=mock_proc,
    ):
        rc = (
            RunBatch(
                cfg,
                FileDiscovery().collect_input_files(cfg),
                stop_event=stop,
                dependencies=pipeline_dependencies(tmp_path),
            )
            .run()
            .exit_code
        )

    assert rc == 0
    mock_proc.process_image.assert_not_called()


@pytest.mark.criterion("Stop_A_Run_First_Click_Finishes_The_File")
@pytest.mark.criterion("Stop_A_Run_Not_An_Error")
def test_pipeline_stop_after_file_finishes_the_first_image_and_reports_the_rest(
    tmp_path: Path,
) -> None:
    """
    Given  two images and "Stop after this file" pressed while the first one is read
    When   RunBatch.run() is called
    Then   the first image is saved completely, the second is not started, the run is stopped
           (exit code 0), and the closing lines name the unfinished file
    """
    cfg = make_config(
        tmp_path,
        ocr_engine="ppocr",
        correction_enabled=False,
        docx_enabled=False,
        text_enabled=True,
        preprocess_method="none",
    )
    _place_image(cfg.input_dir, "first.png")
    _place_image(cfg.input_dir, "second.png")
    stop_after = threading.Event()
    recorded = RecordedEvents()

    def read(*_args: object, **_kwargs: object) -> str:
        stop_after.set()
        return "text of the first page"

    mock_proc = mock_reader()
    mock_proc.process_image.side_effect = read

    with patch(
        "teachers_teammate.composition.PpOcrProcessor",
        return_value=mock_proc,
    ):
        summary = RunBatch(
            cfg,
            FileDiscovery().collect_input_files(cfg),
            stop_after_file_event=stop_after,
            dependencies=pipeline_dependencies(tmp_path, events=recorded),
        ).run()

    assert summary.succeeded == ("first.png",)
    assert summary.not_started == ("second.png",)
    assert summary.exit_code == 0
    assert mock_proc.process_image.call_count == 1
    assert (cfg.output_dir / "first.txt").read_text(encoding="utf-8").strip() == (
        "text of the first page"
    )
    assert "Done: 1 succeeded, 0 failed, 1 not started." in recorded.texts()
    assert "  - second.png" in recorded.texts()


@pytest.mark.criterion("Stop_A_Run_Not_An_Error")
def test_pipeline_stop_now_during_ocr_keeps_nothing_half_done(tmp_path: Path) -> None:
    """
    Given  "Stop now" pressed while the first image is being read
    When   RunBatch.run() is called
    Then   the file is reported as stopped (not failed), no text file is written, and a later
           run without a stop reads it normally
    """
    cfg = make_config(
        tmp_path,
        ocr_engine="ppocr",
        correction_enabled=False,
        docx_enabled=False,
        text_enabled=True,
        preprocess_method="none",
    )
    _place_image(cfg.input_dir, "page.png")
    stop = threading.Event()
    recorded = RecordedEvents()

    def read(*_args: object, **_kwargs: object) -> str:
        stop.set()
        raise RunStoppedError

    mock_proc = mock_reader()
    mock_proc.process_image.side_effect = read

    with patch(
        "teachers_teammate.composition.PpOcrProcessor",
        return_value=mock_proc,
    ):
        summary = RunBatch(
            cfg,
            FileDiscovery().collect_input_files(cfg),
            stop_event=stop,
            dependencies=pipeline_dependencies(tmp_path, events=recorded),
        ).run()

    assert summary.stopped == ("page.png",)
    assert summary.failed == ()
    assert summary.exit_code == 0
    stopped = [event.outcome for event in recorded.of(FileDone)]
    assert [(e.status, e.stopped_stage) for e in stopped] == [(FileStatus.STOPPED, "ocr")]
    assert not (cfg.output_dir / "page.txt").exists()

    mock_proc.process_image.side_effect = None
    mock_proc.process_image.return_value = "read now"
    with patch(
        "teachers_teammate.composition.PpOcrProcessor",
        return_value=mock_proc,
    ):
        second = RunBatch(
            cfg,
            FileDiscovery().collect_input_files(cfg),
            dependencies=pipeline_dependencies(tmp_path),
        ).run()

    assert second.succeeded == ("page.png",)


# ── Correction path ────────────────────────────────────────────────────────


@pytest.mark.criterion("AI_Proofreading_Correction_Corrects_Explains_And_Lists_Unclear")
def test_pipeline_run_with_correction_persists_correction_state(tmp_path: Path) -> None:
    """
    Given  correction enabled and a mocked corrector returning "corrected text"
    When   RunBatch.run() is called
    Then   returns 0 and corrected text is stored in JSON cache state
    """
    cfg = make_config(
        tmp_path,
        ocr_engine="ppocr",
        correction_enabled=True,
        docx_enabled=False,
        correction_provider="openai",
        preprocess_method="none",
    )
    _place_image(cfg.input_dir)

    mock_ocr = mock_reader()
    mock_ocr.process_image.return_value = "raw text"

    mock_corrector = FakeCorrector(CorrectionOutcome("corrected text"))

    with (
        patch(
            "teachers_teammate.composition.PpOcrProcessor",
            return_value=mock_ocr,
        ),
    ):
        rc = (
            RunBatch(
                cfg,
                FileDiscovery().collect_input_files(cfg),
                dependencies=pipeline_dependencies(tmp_path, corrector=mock_corrector),
            )
            .run()
            .exit_code
        )

    assert rc == 0
    state = StateRepository(resolve_artifact_dir(cfg.output_dir) / "state").load(
        cfg.input_dir / "page.png"
    )
    assert state is not None
    assert state.answer_text == "corrected text"


# ── DOCX path ──────────────────────────────────────────────────────────────


@pytest.mark.criterion("DOCX_Report_Export_Run_Writes_One_Per_Document")
def test_pipeline_run_with_docx_creates_docx_file(tmp_path: Path) -> None:
    """
    Given  DOCX output enabled (docx_enabled=True) and a mocked OCR processor
    When   RunBatch.run() is called
    Then   returns 0 and a .docx file is created in output_dir
    """
    cfg = make_config(
        tmp_path,
        ocr_engine="ppocr",
        correction_enabled=False,
        docx_enabled=True,
        preprocess_method="none",
        docx_format="table",
    )
    _place_image(cfg.input_dir, "page.png")

    mock_ocr = mock_reader()
    mock_ocr.process_image.return_value = "extracted text"

    with patch(
        "teachers_teammate.composition.PpOcrProcessor",
        return_value=mock_ocr,
    ):
        rc = (
            RunBatch(
                cfg,
                FileDiscovery().collect_input_files(cfg),
                dependencies=pipeline_dependencies(tmp_path),
            )
            .run()
            .exit_code
        )

    assert rc == 0
    docx_files = list(cfg.output_dir.glob("*.docx"))
    assert len(docx_files) == 1


# ── Ollama reachability check ──────────────────────────────────────────────


@pytest.mark.criterion("Service_Availability_Check_Run_Asks_Again_As_It_Starts")
def test_pipeline_run_returns_1_when_ollama_unreachable(tmp_path: Path) -> None:
    """
    Given  ocr_engine='ollama' and Ollama refuses the connection
    When   RunBatch.run() is called
    Then   returns 1 (Ollama connection check fails before processing begins)
    """
    cfg = make_config(
        tmp_path,
        ocr_engine="ollama",
        ocr_model="llama3:latest",
        ollama_url=UNREACHABLE_URL,
        correction_enabled=False,
        docx_enabled=False,
    )
    _place_image(cfg.input_dir)

    rc = (
        RunBatch(
            cfg,
            FileDiscovery().collect_input_files(cfg),
            dependencies=pipeline_dependencies(tmp_path),
        )
        .run()
        .exit_code
    )

    assert rc == 1


@pytest.mark.criterion("Service_Availability_Check_Run_Asks_Again_As_It_Starts")
def test_pipeline_run_returns_1_when_ocr_model_not_in_ollama(tmp_path: Path) -> None:
    """
    Given  ocr_engine='ollama', model='my-model', but Ollama only has 'other-model'
    When   RunBatch.run() is called
    Then   returns 1 (model not found)
    """
    with FakeOllama() as server:
        server.install("other-model")
        cfg = make_config(
            tmp_path,
            ocr_engine="ollama",
            ocr_model="my-model",
            ollama_url=server.url,
            correction_enabled=False,
            docx_enabled=False,
        )
        _place_image(cfg.input_dir)

        rc = (
            RunBatch(
                cfg,
                FileDiscovery().collect_input_files(cfg),
                dependencies=pipeline_dependencies(tmp_path),
            )
            .run()
            .exit_code
        )

    assert rc == 1


def test_pipeline_run_proceeds_when_ollama_model_found(tmp_path: Path) -> None:
    """
    Given  ocr_engine='ollama', model 'my-model' is available, OCR mock returns text
    When   RunBatch.run() is called
    Then   returns 0 (connection check passes and file is processed)
    """
    mock_ocr = mock_reader()
    mock_ocr.process_image.return_value = "text"

    with FakeOllama() as server:
        server.install("my-model")
        cfg = make_config(
            tmp_path,
            ocr_engine="ollama",
            ocr_model="my-model",
            ollama_url=server.url,
            correction_enabled=False,
            docx_enabled=False,
            preprocess_method="none",
        )
        _place_image(cfg.input_dir)
        with patch(
            "teachers_teammate.composition.OllamaOCRProcessor",
            return_value=mock_ocr,
        ):
            rc = (
                RunBatch(
                    cfg,
                    FileDiscovery().collect_input_files(cfg),
                    dependencies=pipeline_dependencies(tmp_path),
                )
                .run()
                .exit_code
            )

    assert rc == 0


def test_a_failing_model_check_ends_the_run_without_contacting_a_server(tmp_path: Path) -> None:
    """
    Given  ocr_engine='ollama' and an injected model check that refuses
    When   RunBatch.run() is called
    Then   the run reports that reason and reads nothing, without asking a server, and the check
           is given the run's own client
    """
    from teachers_teammate.infrastructure.ollama_client import OllamaClient  # noqa: PLC0415

    built: list[OllamaClient] = []
    checked: list[str] = []

    class _RefusingClient(OllamaClient):
        """The app's client, whose model check says the server cannot be reached."""

        def check_model(self, model_name: str) -> tuple[Message, ...]:
            """Say the server is not there, as a run's own client does."""
            checked.append(model_name)
            raise RuntimeError("Cannot connect to Ollama")

    def factory(url: str, **kwargs: Any) -> OllamaClient:
        """Build the refusing client the run asks for, and keep it for the test."""
        client = _RefusingClient(url, **kwargs)
        built.append(client)
        return client

    cfg = make_config(
        tmp_path,
        ocr_engine="ollama",
        ocr_model="my-model",
        correction_enabled=False,
        docx_enabled=False,
    )
    _place_image(cfg.input_dir)

    summary = RunBatch(
        cfg,
        FileDiscovery().collect_input_files(cfg),
        dependencies=pipeline_dependencies(tmp_path, client_factory=factory),
    ).run()

    assert summary.exit_code == 1
    assert "Cannot connect to Ollama" in str(summary.error)
    # The run's own client, so the check can be abandoned by "Stop now" like any other request.
    assert [client.base_url for client in built] == [cfg.ollama_url]
    assert checked == ["my-model"]


def test_the_one_client_the_factory_builds_is_the_models_check(tmp_path: Path) -> None:
    """
    Given  a run given a client factory, and the stop event its "Stop now" sets
    When   the run checks its reading model before reading a page
    Then   that factory builds the check's client, once, with the run's event: the engines send
           through the client the root builds of their job, so a stop reaches the check as it
           reaches every request
    """
    from tests.fakes.fake_client_factory import RecordingClientFactory  # noqa: PLC0415

    stop = threading.Event()
    factory = RecordingClientFactory()
    reader = mock_reader()
    reader.process_image.return_value = "Hello World"

    with FakeOllama() as server:
        server.install("my-model")
        cfg = make_config(
            tmp_path,
            ocr_engine="ollama",
            ocr_model="my-model",
            ollama_url=server.url,
            correction_enabled=False,
            docx_enabled=False,
            preprocess_method="none",
        )
        _place_image(cfg.input_dir)
        with patch(
            "teachers_teammate.composition.OllamaOCRProcessor",
            return_value=reader,
        ):
            summary = RunBatch(
                cfg,
                FileDiscovery().collect_input_files(cfg),
                stop,
                dependencies=pipeline_dependencies(tmp_path, client_factory=factory),
            ).run()

    assert summary.exit_code == 0
    build = factory.only_build()
    assert build.url == cfg.ollama_url
    assert build.cancel_event is stop


# ── Engine selection ───────────────────────────────────────────────────────


def test_pipeline_refuses_online_ocr_engine(tmp_path: Path) -> None:
    """
    Given  ocr_engine='langchain' (an online vision model, as older versions allowed)
    When   RunBatch.run() is called on an image
    Then   it returns 1 and explains that text recognition must stay on this computer
    """
    cfg = make_config(
        tmp_path,
        ocr_engine="langchain",
        correction_enabled=False,
        docx_enabled=False,
    )
    _place_image(cfg.input_dir)
    events = RecordedEvents()

    with patch("teachers_teammate.composition.build_llm") as mock_build:
        rc = (
            RunBatch(
                cfg,
                FileDiscovery().collect_input_files(cfg),
                dependencies=pipeline_dependencies(tmp_path, events=events),
            )
            .run()
            .exit_code
        )

    assert rc == 1
    mock_build.assert_not_called()
    assert any("not available" in line for line in events.errors())


def test_pipeline_refuses_online_ocr_engine_even_for_text_files(tmp_path: Path) -> None:
    """
    Given  online OCR settings (never allowed for pages) and only a .txt file to process
    When   RunBatch.run() is called
    Then   it still returns 1: the rule belongs to the settings, not to the files
    """
    cfg = make_config(
        tmp_path,
        ocr_engine="langchain",
        correction_enabled=False,
        docx_enabled=False,
    )
    (cfg.input_dir / "note.txt").write_text("Hello world", encoding="utf-8")

    assert (
        RunBatch(
            cfg,
            FileDiscovery().collect_input_files(cfg),
            dependencies=pipeline_dependencies(tmp_path),
        )
        .run()
        .exit_code
        == 1
    )


# ── run_preview_only ───────────────────────────────────────────────────────


def test_pipeline_run_preview_only_saves_preprocessed_images(tmp_path: Path) -> None:
    """
    Given  one PNG in input_dir and the automatic preparation
    When   RunBatch.run_preview_only() is called
    Then   returns 0 and a preprocessed PNG file exists in tmp_dir
    """
    cfg = make_config(
        tmp_path,
        ocr_engine="ppocr",
        correction_enabled=False,
        docx_enabled=False,
        preprocess_method="auto",
    )
    _place_image(cfg.input_dir, "scan.png")

    summary = RunBatch(
        cfg, FileDiscovery().collect_input_files(cfg), dependencies=pipeline_dependencies(tmp_path)
    ).run_preview_only()

    assert summary.exit_code == 0
    preprocessed = list(resolve_artifact_dir(cfg.output_dir).glob("*_preprocessed.png"))
    assert len(preprocessed) == 1


def test_pipeline_run_preview_only_returns_0_with_no_files(tmp_path: Path) -> None:
    """
    Given  an empty input directory
    When   RunBatch.run_preview_only() is called
    Then   the summary is empty and its exit code is 0 (nothing to do)
    """
    cfg = make_config(tmp_path, correction_enabled=False, docx_enabled=False)
    summary = RunBatch(
        cfg, FileDiscovery().collect_input_files(cfg), dependencies=pipeline_dependencies(tmp_path)
    ).run_preview_only()
    assert summary.exit_code == 0
    assert summary.succeeded == () and summary.failed == ()


def test_pipeline_run_preview_only_stopped_by_event(tmp_path: Path) -> None:
    """
    Given  a stop_event that is set before the run and images in input_dir
    When   RunBatch.run_preview_only() is called
    Then   returns 0 and no preprocessed files are written
    """
    cfg = make_config(
        tmp_path,
        correction_enabled=False,
        docx_enabled=False,
        preprocess_method="auto",
    )
    _place_image(cfg.input_dir, "scan.png")

    stop = threading.Event()
    stop.set()

    summary = RunBatch(
        cfg,
        FileDiscovery().collect_input_files(cfg),
        stop_event=stop,
        dependencies=pipeline_dependencies(tmp_path),
    ).run_preview_only()

    assert summary.exit_code == 0
    assert list(cfg.output_dir.glob("*_preprocessed.png")) == []


# ── _setup_services hints ─────────────────────────────────────────────────


def test_the_run_header_names_the_built_in_reader(tmp_path: Path) -> None:
    """
    Given  ocr_engine='ppocr' and a mocked reader
    When   RunBatch.run() is called
    Then   the header says "Built-in reader" and shows no Ollama model or URL
    """
    cfg = make_config(
        tmp_path,
        ocr_engine="ppocr",
        correction_enabled=False,
        docx_enabled=False,
        preprocess_method="none",
    )
    _place_image(cfg.input_dir)
    mock_proc = mock_reader()
    mock_proc.process_image.return_value = "text"
    events = RecordedEvents()
    with patch("teachers_teammate.composition.PpOcrProcessor", return_value=mock_proc):
        RunBatch(
            cfg,
            FileDiscovery().collect_input_files(cfg),
            dependencies=pipeline_dependencies(tmp_path, events=events),
        ).run()

    out = "\n".join(events.texts())
    assert "OCR engine    : Built-in reader (PP-OCRv6 small)" in out
    assert "OCR model" not in out
    assert "Ollama URL" not in out


def test_the_runs_stop_event_reaches_the_built_in_reader(tmp_path: Path) -> None:
    """
    Given  a run with the built-in reader and a stop event
    When   RunBatch.run() builds the reader
    Then   the reader is constructed with that very event (so Stop now ends it within a line)
    """
    cfg = make_config(
        tmp_path,
        ocr_engine="ppocr",
        correction_enabled=False,
        docx_enabled=False,
        preprocess_method="none",
    )
    _place_image(cfg.input_dir)
    mock_proc = mock_reader()
    mock_proc.process_image.return_value = "text"
    stop = threading.Event()

    with patch("teachers_teammate.composition.PpOcrProcessor", return_value=mock_proc) as processor:
        RunBatch(
            cfg,
            FileDiscovery().collect_input_files(cfg),
            stop_event=stop,
            dependencies=pipeline_dependencies(tmp_path),
        ).run()

    assert processor.call_args.kwargs["stop_event"] is stop


def test_setup_services_evaluation_with_no_correction_warns(tmp_path: Path) -> None:
    """
    Given  evaluation_enabled=True but correction_enabled=False
    When   RunBatch.run() is called
    Then   a WARNING about evaluation requiring correction is printed
    """
    cfg = make_config(
        tmp_path,
        ocr_engine="ppocr",
        correction_enabled=False,
        docx_enabled=False,
        evaluation_enabled=True,
        evaluate_provider="openai",
        preprocess_method="none",
    )
    _place_image(cfg.input_dir)
    mock_proc = mock_reader()
    mock_proc.process_image.return_value = "text"
    events = RecordedEvents()
    with patch(
        "teachers_teammate.composition.PpOcrProcessor",
        return_value=mock_proc,
    ):
        RunBatch(
            cfg,
            FileDiscovery().collect_input_files(cfg),
            dependencies=pipeline_dependencies(tmp_path, events=events),
        ).run()
    assert any("evaluation" in line.lower() for line in events.warnings())


# ── _cleanup_tmp ──────────────────────────────────────────────────────────


def test_cleanup_tmp_preserves_files_in_debug_mode(
    tmp_path: Path,
    capsys,
) -> None:
    """
    Given  debug=True and intermediate step files in tmp_dir
    When   RunBatch.run() processes a file
    Then   _step*.jpg files are not removed (debug keeps them)
    """
    cfg = make_config(
        tmp_path,
        ocr_engine="ppocr",
        correction_enabled=False,
        docx_enabled=False,
        preprocess_method="none",
        debug=True,
    )
    _place_image(cfg.input_dir)

    # Create a fake step file to verify it is not removed
    resolve_artifact_dir(cfg.output_dir).mkdir(parents=True, exist_ok=True)
    step_file = resolve_artifact_dir(cfg.output_dir) / "page_step0.jpg"
    step_file.write_bytes(b"\xff\xd8\xff")  # dummy JPEG header

    mock_proc = mock_reader()
    mock_proc.process_image.return_value = "text"
    with patch(
        "teachers_teammate.composition.PpOcrProcessor",
        return_value=mock_proc,
    ):
        RunBatch(
            cfg,
            FileDiscovery().collect_input_files(cfg),
            dependencies=pipeline_dependencies(tmp_path),
        ).run()

    assert step_file.exists()


# ── Ollama model-check warnings (OllamaClient.check_model, via run()) ──────


def test_check_ollama_prints_warning_for_non_vision_model(tmp_path: Path) -> None:
    """
    Given  ocr_engine='ollama', model available, but families contains no clip/vision
    When   RunBatch.run() is called
    Then   a WARNING about vision capability is printed to stderr
    """
    cfg = make_config(
        tmp_path,
        ocr_engine="ollama",
        ocr_model="llama3",
        correction_enabled=False,
        docx_enabled=False,
        preprocess_method="none",
    )
    _place_image(cfg.input_dir)

    import sys  # noqa: PLC0415

    mock_model = MagicMock()
    mock_model.model = "llama3"
    mock_list_resp = MagicMock()
    mock_list_resp.models = [mock_model]
    mock_show_details = MagicMock()
    mock_show_details.families = ["llama"]
    mock_show_resp = MagicMock()
    mock_show_resp.details = mock_show_details
    mock_ps_resp = MagicMock()
    mock_ps_resp.models = []
    mock_client = MagicMock()
    mock_client.list.return_value = mock_list_resp
    mock_client.show.return_value = mock_show_resp
    mock_client.ps.return_value = mock_ps_resp
    mock_ollama_mod = MagicMock()
    mock_ollama_mod.Client.return_value = mock_client

    mock_ocr = mock_reader()
    mock_ocr.process_image.return_value = "text"
    events = RecordedEvents()

    with (
        patch.dict(sys.modules, {"ollama": mock_ollama_mod}),
        patch(
            "teachers_teammate.composition.OllamaOCRProcessor",
            return_value=mock_ocr,
        ),
    ):
        RunBatch(
            cfg,
            FileDiscovery().collect_input_files(cfg),
            dependencies=pipeline_dependencies(tmp_path, events=events),
        ).run()

    assert any("vision" in line.lower() for line in events.said(RemarkKind.WARNING))


def test_check_ollama_warns_when_model_not_loaded(tmp_path: Path) -> None:
    """
    Given  ocr_engine='ollama', model is available in Ollama but /api/ps shows
           a different model currently loaded in memory
    When   RunBatch.run() is called
    Then   a NOTE about the slow first request is said as a line of progress
    """
    cfg = make_config(
        tmp_path,
        ocr_engine="ollama",
        ocr_model="llava:latest",
        correction_enabled=False,
        docx_enabled=False,
        preprocess_method="none",
    )
    _place_image(cfg.input_dir)

    import sys  # noqa: PLC0415

    mock_model = MagicMock()
    mock_model.model = "llava:latest"
    mock_list_resp = MagicMock()
    mock_list_resp.models = [mock_model]
    mock_show_details = MagicMock()
    mock_show_details.families = ["clip"]
    mock_show_resp = MagicMock()
    mock_show_resp.details = mock_show_details
    mock_ps_model = MagicMock()
    mock_ps_model.model = "some-other-model:latest"
    mock_ps_resp = MagicMock()
    mock_ps_resp.models = [mock_ps_model]
    mock_client = MagicMock()
    mock_client.list.return_value = mock_list_resp
    mock_client.show.return_value = mock_show_resp
    mock_client.ps.return_value = mock_ps_resp
    mock_ollama_mod = MagicMock()
    mock_ollama_mod.Client.return_value = mock_client

    mock_ocr = mock_reader()
    mock_ocr.process_image.return_value = "text"
    events = RecordedEvents()

    with (
        patch.dict(sys.modules, {"ollama": mock_ollama_mod}),
        patch(
            "teachers_teammate.composition.OllamaOCRProcessor",
            return_value=mock_ocr,
        ),
    ):
        RunBatch(
            cfg,
            FileDiscovery().collect_input_files(cfg),
            dependencies=pipeline_dependencies(tmp_path, events=events),
        ).run()

    assert any("not currently loaded" in line for line in events.said(RemarkKind.STATUS))


def test_check_ollama_no_warning_when_model_already_running(
    tmp_path: Path,
    capsys,
) -> None:
    """
    Given  ocr_engine='ollama', model is available and /api/ps confirms it is
           currently loaded in memory
    When   RunBatch.run() is called
    Then   no NOTE about slow first request is printed to stderr
    """
    cfg = make_config(
        tmp_path,
        ocr_engine="ollama",
        ocr_model="llava:latest",
        correction_enabled=False,
        docx_enabled=False,
        preprocess_method="none",
    )
    _place_image(cfg.input_dir)

    import sys  # noqa: PLC0415

    mock_model = MagicMock()
    mock_model.model = "llava:latest"
    mock_list_resp = MagicMock()
    mock_list_resp.models = [mock_model]
    mock_show_details = MagicMock()
    mock_show_details.families = ["clip"]
    mock_show_resp = MagicMock()
    mock_show_resp.details = mock_show_details
    mock_ps_model = MagicMock()
    mock_ps_model.model = "llava:latest"  # same model already running
    mock_ps_resp = MagicMock()
    mock_ps_resp.models = [mock_ps_model]
    mock_client = MagicMock()
    mock_client.list.return_value = mock_list_resp
    mock_client.show.return_value = mock_show_resp
    mock_client.ps.return_value = mock_ps_resp
    mock_ollama_mod = MagicMock()
    mock_ollama_mod.Client.return_value = mock_client

    mock_ocr = mock_reader()
    mock_ocr.process_image.return_value = "text"

    with (
        patch.dict(sys.modules, {"ollama": mock_ollama_mod}),
        patch(
            "teachers_teammate.composition.OllamaOCRProcessor",
            return_value=mock_ocr,
        ),
    ):
        RunBatch(
            cfg,
            FileDiscovery().collect_input_files(cfg),
            dependencies=pipeline_dependencies(tmp_path),
        ).run()

    captured = capsys.readouterr()
    assert "not currently loaded" not in captured.err


# ── _print_banner code paths ──────────────────────────────────────────────


def test_pipeline_banner_printed_with_config_file_path(tmp_path: Path) -> None:
    """
    Given  config_file is passed to RunBatch
    When   RunBatch.run() is called
    Then   the config file path appears in the printed banner
    """
    cfg = make_config(
        tmp_path,
        ocr_engine="ppocr",
        correction_enabled=False,
        docx_enabled=False,
        preprocess_method="none",
    )
    _place_image(cfg.input_dir)
    mock_proc = mock_reader()
    mock_proc.process_image.return_value = "text"
    events = RecordedEvents()
    with patch(
        "teachers_teammate.composition.PpOcrProcessor",
        return_value=mock_proc,
    ):
        RunBatch(
            cfg,
            FileDiscovery().collect_input_files(cfg),
            config_file=tmp_path / "ocr.toml",
            dependencies=pipeline_dependencies(tmp_path, events=events),
        ).run()
    assert any("ocr.toml" in line for line in events.texts())


# ── collect_files OSError ─────────────────────────────────────────────────


def test_collect_files_returns_empty_list_on_os_error(tmp_path: Path) -> None:
    """
    Given  input_dir.glob raises OSError (e.g. permission denied)
    When   collect_files is called
    Then   an empty list is returned without raising
    """
    cfg = make_config(tmp_path)

    with patch("pathlib.Path.glob", side_effect=OSError("permission denied")):
        result = FileDiscovery().collect_input_files(cfg)
    assert result == []


# ── run_preview_only failed-file listing ─────────────────────────────────


def test_pipeline_run_preview_only_prints_failed_files(tmp_path: Path) -> None:
    """
    Given  run_preview_only has a file that fails
    When   run_preview_only() completes
    Then   the failed file name is printed in the output
    """
    cfg = make_config(
        tmp_path,
        ocr_engine="ppocr",
        correction_enabled=False,
        docx_enabled=False,
        preprocess_method="none",
    )
    _place_image(cfg.input_dir, "broken.png")
    events = RecordedEvents()

    with patch(
        "teachers_teammate.application.run._preview._prepare_one",
        side_effect=RuntimeError("broken image"),
    ):
        RunBatch(
            cfg,
            FileDiscovery().collect_input_files(cfg),
            dependencies=pipeline_dependencies(tmp_path, events=events),
        ).run_preview_only()

    assert any("broken.png" in line for line in events.said("error"))


# ── Ollama model-check error tolerance (OllamaClient.check_model, via run()) ─


@pytest.mark.criterion("Service_Availability_Check_Failing_Check_Stops_Nothing")
def test_check_ollama_request_exception_is_silent(tmp_path: Path) -> None:
    """
    Given  the ollama client's show()/ps() calls raise during the model check
    When   OllamaClient.check_model runs (via RunBatch.run())
    Then   the exception is swallowed and the pipeline continues normally
    """
    import sys  # noqa: PLC0415

    cfg = make_config(
        tmp_path,
        ocr_engine="ollama",
        correction_enabled=False,
        docx_enabled=False,
        preprocess_method="none",
        ocr_model="llava",
    )
    _place_image(cfg.input_dir)

    mock_model = MagicMock()
    mock_model.model = "llava"
    mock_list_resp = MagicMock()
    mock_list_resp.models = [mock_model]
    mock_client = MagicMock()
    mock_client.list.return_value = mock_list_resp
    mock_client.show.side_effect = RuntimeError("connection refused")
    mock_client.ps.side_effect = RuntimeError("connection refused")
    mock_ollama_mod = MagicMock()
    mock_ollama_mod.Client.return_value = mock_client

    mock_ocr = mock_reader()
    mock_ocr.process_image.return_value = "text"

    with (
        patch.dict(sys.modules, {"ollama": mock_ollama_mod}),
        patch(
            "teachers_teammate.composition.OllamaOCRProcessor",
            return_value=mock_ocr,
        ),
    ):
        result = (
            RunBatch(
                cfg,
                FileDiscovery().collect_input_files(cfg),
                dependencies=pipeline_dependencies(tmp_path),
            )
            .run()
            .exit_code
        )

    assert result == 0  # pipeline still succeeded despite the warning being skipped


# ── Batch mixed-type processing (UC1) ────────────────────────────────────


@pytest.mark.criterion("Batch_OCR_Processing_Mixed_Folder_Runs_The_Ticked_Steps")
def test_pipeline_batch_mixed_types_all_processed(tmp_path: Path) -> None:
    """
    Given  a PNG file and a TXT file in the same input directory
    When   RunBatch.run() is called
    Then   returns 0 and both source files have state records
    """
    cfg = make_config(
        tmp_path,
        ocr_engine="ppocr",
        correction_enabled=False,
        docx_enabled=False,
        preprocess_method="none",
    )
    _place_image(cfg.input_dir, "page.png")
    (cfg.input_dir / "note.txt").write_text("plain text content", encoding="utf-8")

    mock_proc = mock_reader()
    mock_proc.process_image.return_value = "ocr text"

    with patch(
        "teachers_teammate.composition.PpOcrProcessor",
        return_value=mock_proc,
    ):
        rc = (
            RunBatch(
                cfg,
                FileDiscovery().collect_input_files(cfg),
                dependencies=pipeline_dependencies(tmp_path),
            )
            .run()
            .exit_code
        )

    assert rc == 0
    repo = StateRepository(resolve_artifact_dir(cfg.output_dir) / "state")
    png_state = repo.load(cfg.input_dir / "page.png")
    txt_state = repo.load(cfg.input_dir / "note.txt")
    assert png_state is not None
    assert png_state.reading == "ocr text"
    assert txt_state is not None
    assert txt_state.reading == "plain text content"


@pytest.mark.criterion("Batch_OCR_Processing_Failed_File_Does_Not_End_The_Run")
def test_pipeline_batch_failure_does_not_stop_remaining_files(tmp_path: Path) -> None:
    """
    Given  two PNG files where OCR fails on the first and succeeds on the second
    When   RunBatch.run() is called
    Then   returns 1 (failure) AND the second file still has a valid state record
    """
    cfg = make_config(
        tmp_path,
        ocr_engine="ppocr",
        correction_enabled=False,
        docx_enabled=False,
        preprocess_method="none",
    )
    _place_image(cfg.input_dir, "first.png")
    _place_image(cfg.input_dir, "second.png")

    mock_proc = mock_reader()
    mock_proc.process_image.side_effect = [OCRError(detail("fail on first")), "success text"]

    with patch(
        "teachers_teammate.composition.PpOcrProcessor",
        return_value=mock_proc,
    ):
        rc = (
            RunBatch(
                cfg,
                FileDiscovery().collect_input_files(cfg),
                dependencies=pipeline_dependencies(tmp_path),
            )
            .run()
            .exit_code
        )

    assert rc == 1
    repo = StateRepository(resolve_artifact_dir(cfg.output_dir) / "state")
    second_state = repo.load(cfg.input_dir / "second.png")
    assert second_state is not None
    assert second_state.reading == "success text"


# ── Selective queue (UC4) ────────────────────────────────────────────────


def test_a_run_given_a_missing_file_skips_it_and_reads_nothing(tmp_path: Path) -> None:
    """
    Given  one PNG in input_dir and a run given a path that does not exist
    When   RunBatch.run() is called
    Then   the missing file is skipped, not failed, the PNG is not read, and the exit code is 0
    """
    cfg = make_config(
        tmp_path,
        ocr_engine="ppocr",
        correction_enabled=False,
        docx_enabled=False,
        preprocess_method="none",
    )
    _place_image(cfg.input_dir, "page.png")
    outside_path = (tmp_path / "elsewhere" / "other.png").resolve()

    mock_proc = mock_reader()

    with patch(
        "teachers_teammate.composition.PpOcrProcessor",
        return_value=mock_proc,
    ):
        summary = RunBatch(cfg, [outside_path], dependencies=pipeline_dependencies(tmp_path)).run()

    assert summary.exit_code == 0
    assert summary.skipped == ("other.png",)
    assert summary.failed == ()
    mock_proc.process_image.assert_not_called()


@pytest.mark.criterion("Selective_Queue_Execution_Run_Selected_Takes_The_Selection")
def test_a_run_given_two_of_three_files_processes_exactly_those_two(tmp_path: Path) -> None:
    """
    Given  three images, one of them in a subfolder, and a run given the other two
    When   RunBatch.run() is called
    Then   exactly those two are read and stored, and the third is not touched
    """
    cfg = make_config(
        tmp_path,
        ocr_engine="ppocr",
        correction_enabled=False,
        docx_enabled=False,
        preprocess_method="none",
        recursive=True,
    )
    first = _place_image(cfg.input_dir, "a.png")
    second = _place_image(cfg.input_dir, "b.png")
    sub = cfg.input_dir / "sub"
    sub.mkdir(parents=True, exist_ok=True)
    third = _place_image(sub, "c.png")

    mock_proc = mock_reader()
    mock_proc.process_image.return_value = "text"

    with patch(
        "teachers_teammate.composition.PpOcrProcessor",
        return_value=mock_proc,
    ):
        summary = RunBatch(cfg, [first, third], dependencies=pipeline_dependencies(tmp_path)).run()

    assert summary.exit_code == 0
    assert summary.succeeded == ("a.png", "c.png")
    assert mock_proc.process_image.call_count == 2
    repo = StateRepository(resolve_artifact_dir(cfg.output_dir) / "state")
    assert repo.load(first) is not None
    assert repo.load(second) is None
    assert repo.load(third) is not None


# ── Config hash isolation (UC6) ──────────────────────────────────────────


def test_pipeline_ocr_and_correction_not_rerun_when_only_evaluation_config_changes(
    tmp_path: Path,
) -> None:
    """
    Given  a file with OCR, correction, and evaluation all cached
    When   only the evaluate_prompt changes and the pipeline runs again
    Then   OCR and correction are reused from cache; only evaluation is re-run
    """
    cfg = make_config(
        tmp_path,
        ocr_engine="ppocr",
        correction_enabled=True,
        docx_enabled=False,
        evaluation_enabled=True,
        correction_provider="openai",
        evaluate_provider="openai",
        evaluate_prompt="prompt-v1",
        preprocess_method="none",
    )
    _place_image(cfg.input_dir)

    first_ocr = mock_reader()
    first_ocr.process_image.return_value = "raw text"
    first_corrector = FakeCorrector(CorrectionOutcome("corrected text"))
    first_evaluator = MagicMock()
    first_evaluator.evaluate.return_value = EvaluationOutcome("eval-v1")

    with patch(
        "teachers_teammate.composition.PpOcrProcessor",
        return_value=first_ocr,
    ):
        first_rc = (
            RunBatch(
                cfg,
                FileDiscovery().collect_input_files(cfg),
                dependencies=pipeline_dependencies(
                    tmp_path, corrector=first_corrector, evaluator=first_evaluator
                ),
            )
            .run()
            .exit_code
        )

    assert first_rc == 0

    cfg = with_settings(cfg, evaluate_prompt="prompt-v2")
    second_ocr = mock_reader()
    second_ocr.process_image.side_effect = OCRError(detail("OCR should be reused from cache"))
    second_corrector = FakeCorrector(fail=AssertionError("correction should be reused from cache"))
    second_evaluator = MagicMock()
    second_evaluator.evaluate.return_value = EvaluationOutcome("eval-v2")

    with patch(
        "teachers_teammate.composition.PpOcrProcessor",
        return_value=second_ocr,
    ):
        second_rc = (
            RunBatch(
                cfg,
                FileDiscovery().collect_input_files(cfg),
                dependencies=pipeline_dependencies(
                    tmp_path, corrector=second_corrector, evaluator=second_evaluator
                ),
            )
            .run()
            .exit_code
        )

    assert second_rc == 0
    second_ocr.process_image.assert_not_called()
    assert second_corrector.requests == []
    second_evaluator.evaluate.assert_called_once()


# ── Multi-provider (UC8) ──────────────────────────────────────────────────


@pytest.mark.criterion("Multi_Provider_Stage_Configuration_Each_Step_Names_Its_Model")
def test_pipeline_run_with_different_providers_per_stage_produces_full_state(
    tmp_path: Path,
) -> None:
    """
    Given  correction_provider='openai' and evaluate_provider='anthropic' with mocked LLMs
    When   RunBatch.run() is called with evaluation enabled
    Then   all three stages complete and state.ocr_done, correction_done, evaluation_done are True
    """
    cfg = make_config(
        tmp_path,
        ocr_engine="ppocr",
        correction_enabled=True,
        docx_enabled=False,
        evaluation_enabled=True,
        correction_provider="openai",
        evaluate_provider="anthropic",
        preprocess_method="none",
    )
    _place_image(cfg.input_dir)

    mock_ocr = mock_reader()
    mock_ocr.process_image.return_value = "raw text"
    mock_corrector = FakeCorrector(CorrectionOutcome("corrected text"))
    mock_evaluator = MagicMock()
    mock_evaluator.evaluate.return_value = EvaluationOutcome("quality: good")

    with patch(
        "teachers_teammate.composition.PpOcrProcessor",
        return_value=mock_ocr,
    ):
        rc = (
            RunBatch(
                cfg,
                FileDiscovery().collect_input_files(cfg),
                dependencies=pipeline_dependencies(
                    tmp_path, corrector=mock_corrector, evaluator=mock_evaluator
                ),
            )
            .run()
            .exit_code
        )

    assert rc == 0
    state = StateRepository(resolve_artifact_dir(cfg.output_dir) / "state").load(
        cfg.input_dir / "page.png"
    )
    assert state is not None
    assert state.ocr_done is True
    assert state.correction_done is True
    assert state.evaluation_done is True


# ── Rich OCR output (layout HTML / Markdown) ──────────────────────────────

_CHANDRA_OUTPUT = (
    '<div data-bbox="10 10 300 40" data-label="Text"><p>Dear <b>diary</b>, my '
    "<del>backpack</del> <sup>passport</sup> is here</p></div>"
    '<div data-bbox="853 946 871 959" data-label="Page-Footer"><p>4</p></div>'
)


def _run_with_ocr_output(tmp_path: Path, output: str, **config_overrides):
    cfg = make_config(
        tmp_path,
        ocr_engine="ppocr",
        preprocess_method="none",
        **{"correction_enabled": False, "docx_enabled": False, **config_overrides},
    )
    _place_image(cfg.input_dir)
    mock_proc = mock_reader()
    mock_proc.process_image.return_value = output
    return cfg, mock_proc


def test_pipeline_stores_layout_html_as_markdown(tmp_path: Path) -> None:
    """
    Given  an OCR engine that answers with Chandra-style layout HTML
    When   RunBatch.run() is called
    Then   the cache holds Markdown (formatting kept, page footer dropped), flagged "markdown"
    """
    cfg, mock_proc = _run_with_ocr_output(tmp_path, _CHANDRA_OUTPUT)

    with patch(
        "teachers_teammate.composition.PpOcrProcessor",
        return_value=mock_proc,
    ):
        rc = (
            RunBatch(
                cfg,
                FileDiscovery().collect_input_files(cfg),
                dependencies=pipeline_dependencies(tmp_path),
            )
            .run()
            .exit_code
        )

    assert rc == 0
    state = StateRepository(resolve_artifact_dir(cfg.output_dir) / "state").load(
        cfg.input_dir / "page.png"
    )
    assert state is not None
    assert state.reading == "Dear **diary**, my ~~backpack~~ <sup>passport</sup> is here"
    assert state.text_format == "markdown"


def test_pipeline_tells_corrector_the_text_is_markdown_and_formats_the_docx(
    tmp_path: Path,
) -> None:
    """
    Given  layout-HTML OCR output, a mocked corrector and DOCX output enabled
    When   RunBatch.run() is called
    Then   the corrector is called with text_format="markdown" and the DOCX keeps the
           crossed-out word struck through
    """
    from docx import Document  # noqa: PLC0415

    cfg, mock_proc = _run_with_ocr_output(
        tmp_path, _CHANDRA_OUTPUT, correction_enabled=True, docx_enabled=True
    )
    mock_corrector = FakeCorrector(
        CorrectionOutcome("Dear **diary**, my ~~backpack~~ <sup>passport</sup> is here.")
    )

    with (
        patch(
            "teachers_teammate.composition.PpOcrProcessor",
            return_value=mock_proc,
        ),
    ):
        rc = (
            RunBatch(
                cfg,
                FileDiscovery().collect_input_files(cfg),
                dependencies=pipeline_dependencies(tmp_path, corrector=mock_corrector),
            )
            .run()
            .exit_code
        )

    assert rc == 0
    assert [request.text_format for request in mock_corrector.requests] == ["markdown"]
    state = StateRepository(resolve_artifact_dir(cfg.output_dir) / "state").load(
        cfg.input_dir / "page.png"
    )
    assert state is not None
    assert state.text_format == "markdown"
    assert state.answer_text.startswith("Dear **diary**")
    docx = Document(str(cfg.output_dir / "page.docx"))
    runs = [
        run
        for row in docx.tables[0].rows
        for cell in row.cells
        for para in cell.paragraphs
        for run in para.runs
    ]
    assert any(run.text == "backpack" and run.font.strike for run in runs)
    assert any(run.text == "passport" and run.font.superscript for run in runs)


def test_pipeline_keeps_plain_reader_text_verbatim(tmp_path: Path) -> None:
    """
    Given  an OCR engine that answers with plain text containing list dashes and asterisks
    When   RunBatch.run() is called
    Then   the text is stored verbatim and flagged "plain"
    """
    text = "- first\n- second\n2 * 3 = 6"
    cfg, mock_proc = _run_with_ocr_output(tmp_path, text)

    with patch(
        "teachers_teammate.composition.PpOcrProcessor",
        return_value=mock_proc,
    ):
        rc = (
            RunBatch(
                cfg,
                FileDiscovery().collect_input_files(cfg),
                dependencies=pipeline_dependencies(tmp_path),
            )
            .run()
            .exit_code
        )

    assert rc == 0
    state = StateRepository(resolve_artifact_dir(cfg.output_dir) / "state").load(
        cfg.input_dir / "page.png"
    )
    assert state is not None
    assert (state.reading, state.text_format) == (text, "plain")


# ── every prepared page is kept ────────────────────────────────────────────


def _run_scanned_pdf(cfg, *, pages: int = 3) -> None:
    """Run the pipeline over a scanned PDF of *pages* pages with a stubbed reader."""
    mock_ocr = mock_reader()
    mock_ocr.process_image.return_value = "text"
    with patch(
        "teachers_teammate.composition.PpOcrProcessor",
        return_value=mock_ocr,
    ):
        assert (
            RunBatch(
                cfg,
                FileDiscovery().collect_input_files(cfg),
                dependencies=pipeline_dependencies(cfg.output_dir.parent),
            )
            .run()
            .exit_code
            == 0
        )


def _state_of(cfg, name: str):
    return StateRepository(resolve_artifact_dir(cfg.output_dir) / "state").load(
        cfg.input_dir / name
    )


def test_a_scanned_pdf_keeps_every_prepared_page(tmp_path: Path, sample_multipage_pdf) -> None:
    """
    Given  a three-page scanned PDF
    When   RunBatch.run() completes
    Then   three page files exist, the first is the preview image, and the run's own
           cleanup leaves them
    """
    pdf = sample_multipage_pdf("essay.pdf", pages=3)
    cfg = make_config(tmp_path, ocr_engine="ppocr", correction_enabled=False, docx_enabled=False)
    pdf.rename(cfg.input_dir / pdf.name)

    _run_scanned_pdf(cfg)

    state = _state_of(cfg, "essay.pdf")
    assert state is not None
    assert len(state.page_images) == 3
    assert state.preview_img == state.page_images[0]
    assert all(Path(page).exists() for page in state.page_images)
    stem = document_stem(cfg.input_dir / "essay.pdf")
    assert [Path(page).name for page in state.page_images] == [
        f"{stem}_preprocessed.png",
        f"{stem}_p2.png",
        f"{stem}_p3.png",
    ]


def test_a_second_run_keeps_the_pages_of_the_first(tmp_path: Path, sample_multipage_pdf) -> None:
    """
    Given  a document already recognized with three pages
    When   the pipeline runs again and takes the cached text
    Then   the three pages are still there
    """
    pdf = sample_multipage_pdf("essay.pdf", pages=3)
    cfg = make_config(tmp_path, ocr_engine="ppocr", correction_enabled=False, docx_enabled=False)
    pdf.rename(cfg.input_dir / pdf.name)
    _run_scanned_pdf(cfg)

    second_ocr = mock_reader()
    second_ocr.process_image.side_effect = OCRError(detail("should not be called"))
    with patch(
        "teachers_teammate.composition.PpOcrProcessor",
        return_value=second_ocr,
    ):
        assert (
            RunBatch(
                cfg,
                FileDiscovery().collect_input_files(cfg),
                dependencies=pipeline_dependencies(tmp_path),
            )
            .run()
            .exit_code
            == 0
        )

    state = _state_of(cfg, "essay.pdf")
    assert state is not None
    assert len(state.page_images) == 3
    assert all(Path(page).exists() for page in state.page_images)


def test_a_shorter_document_drops_the_pages_it_no_longer_has(
    tmp_path: Path, sample_multipage_pdf
) -> None:
    """
    Given  a document recognized with three pages
    When   the same name is recognized again with two pages
    Then   the third page file is gone
    """
    pdf = sample_multipage_pdf("essay.pdf", pages=3)
    cfg = make_config(tmp_path, ocr_engine="ppocr", correction_enabled=False, docx_enabled=False)
    pdf.rename(cfg.input_dir / pdf.name)
    _run_scanned_pdf(cfg)
    artifact_dir = resolve_artifact_dir(cfg.output_dir)

    shorter = sample_multipage_pdf("essay.pdf", pages=2)
    shorter.replace(cfg.input_dir / shorter.name)
    _run_scanned_pdf(cfg)

    state = _state_of(cfg, "essay.pdf")
    assert state is not None
    assert len(state.page_images) == 2
    assert not (artifact_dir / f"{document_stem(cfg.input_dir / 'essay.pdf')}_p3.png").exists()


def test_two_documents_of_one_name_keep_their_own_pages(
    tmp_path: Path, sample_multipage_pdf
) -> None:
    """
    Given  two scanned PDFs called Anna.pdf in different folders of the input
    When   the pipeline runs over both
    Then   each keeps its own pages, and neither overwrites the other's
    """
    cfg = make_config(
        tmp_path,
        ocr_engine="ppocr",
        correction_enabled=False,
        docx_enabled=False,
        recursive=True,
    )
    (cfg.input_dir / "a").mkdir()
    (cfg.input_dir / "b").mkdir()
    sample_multipage_pdf("Anna.pdf", pages=3).rename(cfg.input_dir / "a" / "Anna.pdf")
    sample_multipage_pdf("Anna.pdf", pages=2).rename(cfg.input_dir / "b" / "Anna.pdf")

    _run_scanned_pdf(cfg)

    states = [
        StateRepository(resolve_artifact_dir(cfg.output_dir) / "state").load(
            cfg.input_dir / folder / "Anna.pdf"
        )
        for folder in ("a", "b")
    ]
    assert all(state is not None for state in states)
    pages = [state.page_images for state in states if state is not None]
    assert [len(own) for own in pages] == [3, 2]
    assert all(Path(page).exists() for own in pages for page in own)
    assert set(pages[0]).isdisjoint(pages[1])


def test_a_text_layer_pdf_keeps_every_page_and_an_image_one(tmp_path: Path) -> None:
    """
    Given  a two-page PDF read from its text layer and a single image
    When   RunBatch.run() completes
    Then   the PDF keeps both of its pages and the image keeps one
    """
    from tests.conftest import write_text_pdf  # noqa: PLC0415

    cfg = make_config(tmp_path, ocr_engine="ppocr", correction_enabled=False, docx_enabled=False)
    typed = "The quick brown fox jumps over the lazy dog while the teacher grades essays."
    write_text_pdf(cfg.input_dir / "typed.pdf", [typed, typed.upper()])
    _place_image(cfg.input_dir, "page.png")

    _run_scanned_pdf(cfg)

    typed_state = _state_of(cfg, "typed.pdf")
    assert typed_state is not None
    assert len(typed_state.pages) == 2
    assert all(Path(page).exists() for page in typed_state.pages)
    image_state = _state_of(cfg, "page.png")
    assert image_state is not None
    assert len(image_state.pages) == 1


def test_a_scanned_pdf_keeps_the_original_of_every_page(
    tmp_path: Path, sample_multipage_pdf
) -> None:
    """
    Given  a three-page scanned PDF and a preprocessing method that changes the pages
    When   RunBatch.run() completes
    Then   the page as it was scanned is stored for each of the three pages
    """
    pdf = sample_multipage_pdf("essay.pdf", pages=3, shadow=True)
    cfg = make_config(
        tmp_path,
        ocr_engine="ppocr",
        correction_enabled=False,
        docx_enabled=False,
        preprocess_method="auto",
    )
    pdf.rename(cfg.input_dir / pdf.name)

    _run_scanned_pdf(cfg)

    state = _state_of(cfg, "essay.pdf")
    assert state is not None
    assert state.preprocess_steps
    stem = document_stem(cfg.input_dir / "essay.pdf")
    assert [Path(page).name for page in state.original_images] == [
        f"{stem}_original.png",
        f"{stem}_o2.png",
        f"{stem}_o3.png",
    ]
    assert all(Path(page).exists() for page in state.original_images)
    assert state.original_img == state.original_images[0]


def test_a_shorter_document_drops_the_originals_it_no_longer_has(
    tmp_path: Path, sample_multipage_pdf
) -> None:
    """
    Given  a document whose three pages were stored with their originals
    When   the same name is recognized again with two pages
    Then   the third page's original is gone
    """
    pdf = sample_multipage_pdf("essay.pdf", pages=3, shadow=True)
    cfg = make_config(
        tmp_path,
        ocr_engine="ppocr",
        correction_enabled=False,
        docx_enabled=False,
        preprocess_method="auto",
    )
    pdf.rename(cfg.input_dir / pdf.name)
    _run_scanned_pdf(cfg)
    artifact_dir = resolve_artifact_dir(cfg.output_dir)

    shorter = sample_multipage_pdf("essay.pdf", pages=2, shadow=True)
    shorter.replace(cfg.input_dir / shorter.name)
    _run_scanned_pdf(cfg)

    state = _state_of(cfg, "essay.pdf")
    assert state is not None
    assert len(state.original_images) == 2
    stem = document_stem(cfg.input_dir / "essay.pdf")
    assert not (artifact_dir / f"{stem}_o3.png").exists()


def test_a_document_without_preparation_keeps_no_original(tmp_path: Path, sample_pdf: Path) -> None:
    """
    Given  a scanned PDF and no preprocessing step
    When   RunBatch.run() completes
    Then   no original page is stored: the prepared page is the page as it was scanned
    """
    cfg = make_config(tmp_path, ocr_engine="ppocr", correction_enabled=False, docx_enabled=False)
    sample_pdf.rename(cfg.input_dir / sample_pdf.name)

    _run_scanned_pdf(cfg)

    state = _state_of(cfg, sample_pdf.name)
    assert state is not None
    assert state.original_images == []
    assert state.original_img == ""


def test_a_document_named_like_an_intermediate_keeps_its_pages(
    tmp_path: Path, sample_multipage_pdf
) -> None:
    """
    Given  a three-page document called 'week_page.pdf'
    When   RunBatch.run() completes and cleans up its intermediates
    Then   the stored pages are still there
    """
    pdf = sample_multipage_pdf("week_page.pdf", pages=3)
    cfg = make_config(tmp_path, ocr_engine="ppocr", correction_enabled=False, docx_enabled=False)
    pdf.rename(cfg.input_dir / pdf.name)

    _run_scanned_pdf(cfg)

    state = _state_of(cfg, "week_page.pdf")
    assert state is not None
    assert len(state.page_images) == 3
    assert all(Path(page).exists() for page in state.page_images)


def test_a_run_reports_its_speed_samples_to_the_store_it_is_given(tmp_path: Path) -> None:
    """
    Given  the sample store the application layer also gives to its speed estimates
    When   a run is built with it
    Then   the run counts into that store, so one file sees one lock and every sample
    """
    cfg = make_config(
        tmp_path,
        ocr_engine="ppocr",
        correction_enabled=False,
        docx_enabled=False,
        preprocess_method="auto",
    )
    store = FileSpeedStore()

    pipeline = RunBatch(cfg, [], dependencies=pipeline_dependencies(tmp_path, samples=store))

    assert pipeline._deps.samples is store


@pytest.mark.criterion("Selective_Queue_Execution_Finished_Files_Are_Not_Processed_Again")
def test_a_file_finished_before_a_stop_is_not_read_again(tmp_path: Path) -> None:
    """
    Given  a run over two scans that was stopped after its first one
    When   the run is started again
    Then   only the second page is read
    """
    cfg = make_config(tmp_path, docx_enabled=False)
    for name in ("a.png", "b.png"):
        _place_image(cfg.input_dir, name)
    stop_after_file = threading.Event()
    reader = FakePageReader(("text",), on_read=lambda _page: stop_after_file.set())

    def run(stop_after_file: threading.Event | None = None):
        return RunBatch(
            cfg,
            FileDiscovery().collect_input_files(cfg),
            dependencies=pipeline_dependencies(tmp_path, page_reader=reader),
            stop_after_file_event=stop_after_file,
        ).run()

    first = run(stop_after_file)
    second = run()

    assert first.not_started == ("b.png",)
    assert second.exit_code == 0
    assert len(reader.calls) == 2


class _LosingPreparer(FakePagePreparer):
    """Names a prepared page that is not there for the scan called ``a.png``."""

    def prepare(self, image: Path, recipe: PreparationRecipe) -> PreparedPage:
        page = super().prepare(image, recipe)
        if image.name != "a.png":
            return page
        return PreparedPage(path=image.with_name("gone.png"), steps=page.steps)


@pytest.mark.criterion("Batch_OCR_Processing_Gone_Page_Fails_Its_File")
def test_a_page_that_is_gone_fails_its_file_and_a_stored_text_is_still_used(
    tmp_path: Path,
) -> None:
    """
    Given  two scans, the prepared page of the first gone before it can be read
    When   the pipeline runs, and again after the stored page of the second is deleted
    Then   the first file fails each time unread, and the second keeps its stored text
    """
    cfg = make_config(tmp_path, docx_enabled=False)
    for name in ("a.png", "b.png"):
        _place_image(cfg.input_dir, name)
    reader = FakePageReader(("text of b",))

    def run():
        with patch("teachers_teammate.composition.RecipePreparer", return_value=_LosingPreparer()):
            return RunBatch(
                cfg,
                FileDiscovery().collect_input_files(cfg),
                dependencies=pipeline_dependencies(tmp_path, page_reader=reader),
            ).run()

    first = run()
    for stored in resolve_artifact_dir(cfg.output_dir).rglob("*.png"):
        stored.unlink()
    second = run()

    assert (first.failed, first.succeeded) == (("a.png",), ("b.png",))
    assert (second.failed, second.succeeded) == (("a.png",), ("b.png",))
    assert len(reader.calls) == 1
