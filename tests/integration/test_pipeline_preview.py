"""Integration tests for a pipeline's preview-only run.

No OCR engine, correction LLM, or external service is needed — only the
OpenCV / Pillow preprocessing stack is exercised.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
import shutil

import pytest

from teachers_teammate.infrastructure.file_discovery import FileDiscovery
from teachers_teammate.messages import MessageKey
from teachers_teammate.application.run import RunBatch
from teachers_teammate.infrastructure.preview_image_store import PreviewImageStore
from teachers_teammate.infrastructure.storage_root import document_stem, resolve_artifact_dir
from teachers_teammate.texts import report as report_text
from tests.conftest import make_config, pipeline_dependencies
from tests.fakes.fake_reporter import FakeReporter


@pytest.mark.use_case("Preview_Preprocessing")
def test_pipeline_run_preview_only_propagates_failure_for_corrupt_image(tmp_path: Path) -> None:
    """
    Given  a PNG file containing bytes that are not a valid image
    When   run_preview_only() is called
    Then   the summary's exit code is 1 (the file is counted as failed, not silently skipped)
    """
    cfg = make_config(
        tmp_path,
        ocr_engine="ppocr",
        correction_enabled=False,
        docx_enabled=False,
        preprocess_method="grayscale",
    )
    corrupt_png = cfg.input_dir / "corrupt.png"
    corrupt_png.write_bytes(b"this is not a valid image file")

    summary = RunBatch(
        cfg, FileDiscovery().collect_input_files(cfg), dependencies=pipeline_dependencies(tmp_path)
    ).run_preview_only()

    assert summary.exit_code == 1
    assert summary.failed == ("corrupt.png",)


@pytest.mark.use_case("Preview_Preprocessing")
def test_a_preview_run_keeps_the_stored_preview_of_a_file_named_page2(
    tmp_path: Path, sample_png: Path
) -> None:
    """
    Given  a stored preview of a file called "Scan_page2.png" in the output folder
    When   a preview-only run over that file cleans up after itself
    Then   the stored preview is still there — its name is the file's, so only the run's own
           images may go
    """
    cfg = make_config(
        tmp_path,
        ocr_engine="ppocr",
        correction_enabled=False,
        docx_enabled=False,
        preprocess_method="grayscale",
    )
    source = cfg.input_dir / "Scan_page2.png"
    shutil.copy2(sample_png, source)
    tmp_dir = resolve_artifact_dir(cfg.output_dir)
    stored = PreviewImageStore(tmp_dir).paths_for_stem(document_stem(source)).preview_img
    stored.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(sample_png, stored)

    summary = RunBatch(
        cfg, FileDiscovery().collect_input_files(cfg), dependencies=pipeline_dependencies(tmp_path)
    ).run_preview_only()

    assert summary.exit_code == 0
    assert stored.is_file()


@pytest.mark.use_case("Preview_Preprocessing")
def test_a_preview_run_says_it_skipped_the_preparation_of_a_text_file(tmp_path: Path) -> None:
    """
    Given  a text file in the input folder, which no preparation reads
    When   run_preview_only() is called
    Then   the file succeeds and the run says the preparation was skipped
    """
    cfg = make_config(tmp_path, correction_enabled=False, docx_enabled=False)
    (cfg.input_dir / "note.txt").write_text("plain text content", encoding="utf-8")
    reporter = FakeReporter()

    summary = RunBatch(
        cfg,
        FileDiscovery().collect_input_files(cfg),
        dependencies=pipeline_dependencies(tmp_path, reporter=reporter),
    ).run_preview_only()

    assert summary.exit_code == 0
    assert summary.succeeded == ("note.txt",)
    assert report_text.PREPROCESSING_SKIPPED_TEXT in reporter.lines


@pytest.mark.use_case("Preview_Preprocessing")
def test_a_preview_over_no_file_shows_its_banner_and_says_which_files_it_reads(
    tmp_path: Path,
) -> None:
    """
    Given  an input folder without a file
    When   run_preview_only() is called
    Then   the run shows the preview's banner, then names the supported file types
    """
    cfg = make_config(tmp_path, correction_enabled=False, docx_enabled=False)
    reporter = FakeReporter()

    summary = RunBatch(
        cfg, [], dependencies=pipeline_dependencies(tmp_path, reporter=reporter)
    ).run_preview_only()

    assert summary.exit_code == 0
    assert report_text.PREVIEW_TITLE in reporter.lines
    assert "PDF" in reporter.lines[-1]


@pytest.mark.use_case("Service_Availability_Check")
def test_a_preview_whose_output_folder_cannot_be_made_does_not_start(tmp_path: Path) -> None:
    """
    Given  an output folder below a file, so it cannot be created
    When   run_preview_only() is called
    Then   it fails with that reason and prepares nothing
    """
    cfg = make_config(tmp_path, correction_enabled=False, docx_enabled=False)
    (tmp_path / "taken").write_text("a file", encoding="utf-8")
    cfg = dataclasses.replace(cfg, output_dir=tmp_path / "taken" / "out")
    source = cfg.input_dir / "note.txt"
    source.write_text("text", encoding="utf-8")
    reporter = FakeReporter()

    summary = RunBatch(
        cfg, [source], dependencies=pipeline_dependencies(tmp_path, reporter=reporter)
    ).run_preview_only()

    assert summary.error is not None
    assert summary.error.key is MessageKey.OUTPUT_FOLDER_NOT_CREATED
    assert reporter.errors == [str(summary.error)]
    assert summary.succeeded == ()
