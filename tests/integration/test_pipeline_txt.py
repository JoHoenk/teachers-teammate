"""Integration tests for text-file input through :class:`teachers_teammate.application.run._session.RunBatch`.

These tests exercise the real pipeline with the text ingestion lane and
validate that OCR is bypassed for plain-text inputs.
"""

from __future__ import annotations

import dataclasses
import logging
from pathlib import Path
import shutil
from unittest.mock import MagicMock, patch

import pytest

from teachers_teammate.domain.proofreading.result import CorrectionOutcome
from teachers_teammate.infrastructure.file_discovery import FileDiscovery
from teachers_teammate.application.ports import ProgressCallbacks
from teachers_teammate.application.run import RunBatch
from teachers_teammate.domain.run_summary import FileOutcome, FileStatus, RunStatus
from teachers_teammate.messages import MessageKey
from teachers_teammate.texts import report as report_text
from teachers_teammate.texts import run as run_text
from teachers_teammate.infrastructure.state_repository import StateRepository
from teachers_teammate.infrastructure.storage_root import resolve_artifact_dir
from tests.conftest import make_config, pipeline_dependencies
from tests.fakes.fake_corrector import FakeCorrector
from tests.fakes.fake_page_reader import FakePageReader
from tests.fakes.fake_reporter import FakeReporter


@pytest.mark.use_case("TXT_Ingestion_Without_OCR")
def test_pipeline_run_txt_input_writes_raw_text_without_ocr(tmp_path: Path) -> None:
    """
    Given  a Config with one UTF-8 .txt file and correction disabled
    When   RunBatch.run() is called
    Then   the exit code is 0 and JSON cache state contains the original text content
    """
    cfg = make_config(
        tmp_path,
        ocr_engine="ppocr",
        correction_enabled=False,
        docx_enabled=False,
    )
    source = cfg.input_dir / "note.txt"
    source.write_text("First line\nSecond line", encoding="utf-8")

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
    state = StateRepository(resolve_artifact_dir(cfg.output_dir) / "state").load(source)
    assert state is not None
    assert state.reading == "First line\nSecond line"


@pytest.mark.use_case("TXT_Ingestion_Without_OCR")
def test_pipeline_txt_input_triggers_on_file_done_callback(tmp_path: Path) -> None:
    """
    Given  an RunBatch with one .txt file and an on_file_done callback
    When   run() completes
    Then   the callback reports success and includes the raw text payload
    """
    cfg = make_config(
        tmp_path,
        ocr_engine="ppocr",
        correction_enabled=False,
        docx_enabled=False,
    )
    source = cfg.input_dir / "callback_note.txt"
    source.write_text("Callback payload", encoding="utf-8")

    seen: list[FileOutcome] = []

    def _on_done(outcome: FileOutcome) -> None:
        seen.append(outcome)

    rc = (
        RunBatch(
            cfg,
            FileDiscovery().collect_input_files(cfg),
            progress=ProgressCallbacks(on_file_done=_on_done),
            dependencies=pipeline_dependencies(tmp_path),
        )
        .run()
        .exit_code
    )

    assert rc == 0
    assert len(seen) == 1
    assert seen[0].status is FileStatus.SAVED
    assert seen[0].name == "callback_note.txt"


@pytest.mark.use_case("TXT_Ingestion_Without_OCR")
@pytest.mark.use_case("AI_Proofreading_Correction")
def test_pipeline_txt_input_enters_correction_pipeline(tmp_path: Path) -> None:
    """
    Given  correction_enabled=True and a UTF-8 TXT file
    When   RunBatch.run() is called
    Then   the correction LLM is invoked with the TXT content and answer_text is stored in state
    """
    cfg = make_config(
        tmp_path,
        ocr_engine="ppocr",
        correction_enabled=True,
        docx_enabled=False,
        correction_provider="openai",
    )
    source = cfg.input_dir / "document.txt"
    source.write_text("Text to be corrected", encoding="utf-8")

    corrector = FakeCorrector(CorrectionOutcome("corrected text"))

    rc = (
        RunBatch(
            cfg,
            FileDiscovery().collect_input_files(cfg),
            dependencies=pipeline_dependencies(tmp_path, corrector=corrector),
        )
        .run()
        .exit_code
    )

    assert rc == 0
    assert corrector.texts == ["Text to be corrected"]
    state = StateRepository(resolve_artifact_dir(cfg.output_dir) / "state").load(source)
    assert state is not None
    assert state.correction_done is True
    assert state.answer_text == "corrected text"


@pytest.mark.use_case("TXT_Ingestion_Without_OCR")
def test_pipeline_txt_input_non_utf8_falls_back_to_latin1(tmp_path: Path) -> None:
    """
    Given  a TXT file whose bytes are not valid UTF-8 but are valid latin-1
    When   RunBatch.run() is called
    Then   returns 0 — TextInputProvider falls back to latin-1 and reads the file
    """
    cfg = make_config(
        tmp_path,
        ocr_engine="ppocr",
        correction_enabled=False,
        docx_enabled=False,
    )
    source = cfg.input_dir / "latin1.txt"
    source.write_bytes(b"\xff\xfe latin-1 text \x80\x81")

    seen: list[FileStatus] = []

    def _on_done(outcome: FileOutcome) -> None:
        seen.append(outcome.status)

    rc = (
        RunBatch(
            cfg,
            FileDiscovery().collect_input_files(cfg),
            progress=ProgressCallbacks(on_file_done=_on_done),
            dependencies=pipeline_dependencies(tmp_path),
        )
        .run()
        .exit_code
    )

    assert rc == 0
    assert seen == [FileStatus.SAVED]


def test_pipeline_saves_text_files_below_the_input_subfolder(tmp_path: Path) -> None:
    """
    Given  a recursive run with text files switched on and two inputs of the same name in
           different subfolders
    When   RunBatch.run() is called
    Then   each text file is saved in its own subfolder of the output folder, so neither
           replaces the other
    """
    cfg = make_config(
        tmp_path,
        ocr_engine="ppocr",
        correction_enabled=False,
        docx_enabled=False,
        text_enabled=True,
        recursive=True,
    )
    for name in ("class1", "class2"):
        (cfg.input_dir / name).mkdir()
        (cfg.input_dir / name / "essay.txt").write_text(f"text of {name}", encoding="utf-8")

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
    for name in ("class1", "class2"):
        assert (cfg.output_dir / name / "essay.txt").read_text(encoding="utf-8") == (
            f"text of {name}"
        )


def test_pipeline_refuses_text_files_in_the_input_folder_before_creating_it(
    tmp_path: Path,
) -> None:
    """
    Given  a recursive run with text files whose not yet existing output folder lies in
           the input folder
    When   RunBatch.run() is called
    Then   it fails with 1, reports why, and creates neither the folder nor any file
    """
    cfg = make_config(tmp_path, correction_enabled=False, text_enabled=True, recursive=True)
    cfg = dataclasses.replace(cfg, output_dir=cfg.input_dir / "results")
    (cfg.input_dir / "note.txt").write_text("hello", encoding="utf-8")
    errors: list[str] = []
    reporter = MagicMock()
    reporter.error.side_effect = errors.append

    rc = (
        RunBatch(
            cfg,
            FileDiscovery().collect_input_files(cfg),
            dependencies=pipeline_dependencies(tmp_path, reporter=reporter),
        )
        .run()
        .exit_code
    )

    assert rc == 1
    assert "next run would read them as new documents" in errors[0]
    assert not cfg.output_dir.exists()


@pytest.mark.rule("A_Skipped_File_Is_Not_An_Error")
@pytest.mark.use_case("TXT_Ingestion_Without_OCR")
def test_pipeline_with_recognition_off_uses_text_files_and_skips_scans(
    tmp_path: Path, sample_png: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """
    Given  recognition switched off and an input folder with a text file and an image
    When   RunBatch.run() is called
    Then   the text file is processed, the image is reported as skipped (not as failed),
           no OCR engine ran, and the exit code is 0
    """
    cfg = make_config(
        tmp_path,
        ocr_engine="ppocr",
        recognition_enabled=False,
        correction_enabled=False,
        docx_enabled=False,
    )
    (cfg.input_dir / "note.txt").write_text("Typed essay", encoding="utf-8")
    shutil.copy(sample_png, cfg.input_dir / "scan.png")
    events: list[FileOutcome] = []
    reader = FakePageReader()
    reporter = FakeReporter()

    with caplog.at_level(logging.INFO, logger="teachers_teammate"):
        rc = (
            RunBatch(
                cfg,
                FileDiscovery().collect_input_files(cfg),
                progress=ProgressCallbacks(on_file_done=events.append),
                dependencies=pipeline_dependencies(tmp_path, page_reader=reader, reporter=reporter),
            )
            .run()
            .exit_code
        )

    assert rc == 0
    assert report_text.file_skipped(run_text.NEEDS_RECOGNITION) in reporter.lines
    assert f"scan.png: {run_text.NEEDS_RECOGNITION}" in caplog.messages
    by_name = {e.name: e for e in events}
    assert by_name["note.txt"].status is FileStatus.SAVED
    assert by_name["scan.png"].status is FileStatus.SKIPPED
    assert "switched off" in str(by_name["scan.png"].error)
    assert reader.calls == []


@pytest.mark.rule("No_Log_Line_Holds_A_Text")
def test_a_run_lets_no_log_line_hold_the_text_of_a_document(
    tmp_path: Path, sample_png: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """
    Given  a text file with a sentence of its own, an image and recognition switched off
    When   the pipeline runs them with the log turned up to every level
    Then   the log names the files it skips and holds none of the sentence
    """
    sentence = "Der Aufsatz von Mia über den Ausflug nach Bremen"
    cfg = make_config(
        tmp_path,
        ocr_engine="ppocr",
        recognition_enabled=False,
        correction_enabled=False,
        docx_enabled=False,
    )
    (cfg.input_dir / "note.txt").write_text(sentence, encoding="utf-8")
    shutil.copy(sample_png, cfg.input_dir / "scan.png")

    with caplog.at_level(logging.DEBUG):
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
    assert "switched off" in caplog.text
    assert "Aufsatz von Mia" not in caplog.text


@pytest.mark.use_case("Service_Availability_Check")
def test_a_run_whose_output_folder_cannot_be_made_reads_nothing(
    tmp_path: Path, sample_png: Path
) -> None:
    """
    Given  an output folder below a file, so it cannot be created, and a scan to read
    When   RunBatch.run() is called
    Then   it fails with that reason before any page is read
    """
    cfg = make_config(tmp_path, ocr_engine="ppocr", correction_enabled=False)
    (tmp_path / "taken").write_text("a file", encoding="utf-8")
    cfg = dataclasses.replace(cfg, output_dir=tmp_path / "taken" / "out")
    shutil.copy(sample_png, cfg.input_dir / "scan.png")
    reader = FakePageReader()

    summary = RunBatch(
        cfg,
        FileDiscovery().collect_input_files(cfg),
        dependencies=pipeline_dependencies(tmp_path, page_reader=reader),
    ).run()

    assert summary.status is RunStatus.FAILED
    assert summary.error is not None
    assert summary.error.key is MessageKey.OUTPUT_FOLDER_NOT_CREATED
    assert reader.calls == []


def test_a_run_that_writes_no_file_still_makes_its_output_folder(tmp_path: Path) -> None:
    """
    Given  a run with every output switched off and an output folder that does not exist yet
    When   RunBatch.run() is called
    Then   the folder is there afterwards, to be opened from the window
    """
    cfg = make_config(tmp_path, correction_enabled=False, docx_enabled=False)
    cfg = dataclasses.replace(cfg, output_dir=tmp_path / "results")
    (cfg.input_dir / "note.txt").write_text("hello", encoding="utf-8")

    summary = RunBatch(
        cfg, FileDiscovery().collect_input_files(cfg), dependencies=pipeline_dependencies(tmp_path)
    ).run()

    assert summary.exit_code == 0
    assert cfg.output_dir.is_dir()
