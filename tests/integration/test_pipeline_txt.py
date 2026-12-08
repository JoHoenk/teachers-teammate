"""Integration tests for text-file input through :class:`teachers_teammate.application.run._session.RunBatch`.

These tests exercise the real pipeline with the text ingestion lane and
validate that OCR is bypassed for plain-text inputs.
"""

from __future__ import annotations

import dataclasses
import logging
from pathlib import Path
import shutil
from unittest.mock import patch

import pytest

from teachers_teammate.domain.proofreading.result import CorrectionOutcome
from teachers_teammate.infrastructure.file_discovery import FileDiscovery
from teachers_teammate.application.run import RunBatch
from teachers_teammate.domain.run_events import FileDone
from teachers_teammate.domain.run_summary import FileOutcome, FileStatus, RunStatus
from teachers_teammate.messages import MessageKey
from teachers_teammate.texts import report as report_text
from teachers_teammate.texts import run as run_text
from teachers_teammate.infrastructure.state_repository import StateRepository
from teachers_teammate.infrastructure.storage_root import resolve_artifact_dir
from tests.conftest import make_config, pipeline_dependencies
from tests.fakes.fake_corrector import FakeCorrector
from tests.fakes.fake_page_reader import FakePageReader
from tests.fakes.recorded_events import RecordedEvents


@pytest.mark.criterion("TXT_Ingestion_Without_OCR_Text_File_Is_Taken_As_It_Is")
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


def test_pipeline_txt_input_ends_with_one_file_done_event(tmp_path: Path) -> None:
    """
    Given  a RunBatch with one .txt file and a recorder of what the run says
    When   run() completes
    Then   one FileDone event reports success for that file
    """
    cfg = make_config(
        tmp_path,
        ocr_engine="ppocr",
        correction_enabled=False,
        docx_enabled=False,
    )
    source = cfg.input_dir / "callback_note.txt"
    source.write_text("Callback payload", encoding="utf-8")

    recorded = RecordedEvents()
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
    seen = [event.outcome for event in recorded.of(FileDone)]
    assert len(seen) == 1
    assert seen[0].status is FileStatus.SAVED
    assert seen[0].name == "callback_note.txt"


@pytest.mark.criterion("TXT_Ingestion_Without_OCR_Text_File_Is_Taken_As_It_Is")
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


@pytest.mark.criterion("TXT_Ingestion_Without_OCR_Text_File_Is_Taken_As_It_Is")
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

    recorded = RecordedEvents()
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
    assert [event.outcome.status for event in recorded.of(FileDone)] == [FileStatus.SAVED]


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
    done = RecordedEvents()

    rc = (
        RunBatch(
            cfg,
            FileDiscovery().collect_input_files(cfg),
            dependencies=pipeline_dependencies(tmp_path, events=done),
        )
        .run()
        .exit_code
    )

    assert rc == 1
    assert "next run would read them as new documents" in done.errors()[0]
    assert not cfg.output_dir.exists()


@pytest.mark.rule("A_Skipped_File_Is_Not_An_Error")
@pytest.mark.criterion("Headless_CLI_Batch_Exit_Code")
@pytest.mark.criterion("TXT_Ingestion_Without_OCR_Recognition_Off_Still_Runs_Existing_Text")
def test_pipeline_with_recognition_off_uses_text_files_and_skips_scans(
    tmp_path: Path, sample_png: Path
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
    recorded = RecordedEvents()
    reader = FakePageReader()

    rc = (
        RunBatch(
            cfg,
            FileDiscovery().collect_input_files(cfg),
            dependencies=pipeline_dependencies(tmp_path, events=recorded, page_reader=reader),
        )
        .run()
        .exit_code
    )

    assert rc == 0
    assert report_text.file_skipped(run_text.needs_recognition("scan.png")) in recorded.texts()
    by_name = {event.outcome.name: event.outcome for event in recorded.of(FileDone)}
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
    Then   the run names the file it skips, and neither its lines nor the log hold the sentence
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
    recorded = RecordedEvents()

    with caplog.at_level(logging.DEBUG):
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
    assert "switched off" in "\n".join(recorded.texts())
    assert "Aufsatz von Mia" not in "\n".join(recorded.texts())
    assert "Aufsatz von Mia" not in caplog.text


@pytest.mark.criterion("Service_Availability_Check_Output_Folder_Is_Checked_First")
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
