"""Integration tests for a pipeline's preview-only run.

No OCR engine, correction LLM, or external service is needed — only the
OpenCV / Pillow preprocessing stack is exercised.
"""

from __future__ import annotations

from pathlib import Path
import shutil

import pytest

from teachers_teammate.infrastructure.file_discovery import FileDiscovery
from teachers_teammate.infrastructure.pipeline import OCRPipeline
from teachers_teammate.infrastructure.preview_image_store import PreviewImageStore
from teachers_teammate.infrastructure.storage_root import document_stem, resolve_artifact_dir
from tests.conftest import make_config, pipeline_dependencies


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

    summary = OCRPipeline(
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

    summary = OCRPipeline(
        cfg, FileDiscovery().collect_input_files(cfg), dependencies=pipeline_dependencies(tmp_path)
    ).run_preview_only()

    assert summary.exit_code == 0
    assert stored.is_file()
