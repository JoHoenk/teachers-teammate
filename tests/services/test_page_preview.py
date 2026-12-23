"""The preview of the image preparation, through the service the window asks.

No OCR engine, correction LLM, or external service is needed — only the OpenCV / Pillow
preprocessing stack is exercised.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from teachers_teammate import composition
from teachers_teammate.composition import FileParts, build_app_services
from teachers_teammate.config import OcrConfig
from teachers_teammate.domain.page_preparation import PreparationRecipe, PreparedPage
from teachers_teammate.domain.page_preview import PreparedPreview
from teachers_teammate.domain.setting_values import PreprocessMethod
from teachers_teammate.infrastructure.model_files import ModelStore


def _preview(tmp_path: Path, source: Path, ocr: OcrConfig) -> PreparedPreview:
    """Return the preview of *source*, on a computer that holds no page models."""
    services = build_app_services(files=FileParts(models=ModelStore(tmp_path / "models")))
    return services.page_preview.prepare(source, ocr, tmp_path)


@pytest.mark.parametrize("method", list(PreprocessMethod))
@pytest.mark.criterion("Preview_Preprocessing_Shows_Before_And_After")
def test_a_preview_returns_existing_paths(
    tmp_path: Path, sample_png: Path, method: PreprocessMethod
) -> None:
    """
    Given  a PNG image and a preprocessing method
    When   its preview is made
    Then   both the original and the preprocessed image paths exist on disk
    """
    original, processed, _steps = _preview(
        tmp_path, sample_png, OcrConfig(preprocess_method=method)
    )

    assert original.exists(), f"Original image path does not exist for method={method}"
    assert processed.exists(), f"Processed image path does not exist for method={method}"


@pytest.mark.criterion("Preview_Preprocessing_Automatic_Leaves_A_Clean_Scan")
def test_a_preview_without_preparation_is_the_original(tmp_path: Path, sample_png: Path) -> None:
    """
    Given  a PNG image and method="none"
    When   its preview is made
    Then   original and processed paths are equal (no processing) and steps is empty
    """
    original, processed, steps = _preview(
        tmp_path, sample_png, OcrConfig(preprocess_method=PreprocessMethod.NONE)
    )

    assert original == processed
    assert steps == ()


def test_a_preview_of_the_automatic_preparation_writes_a_new_image(
    tmp_path: Path, sample_png: Path
) -> None:
    """
    Given  a PNG image and the automatic preparation for Ollama (which reads gray pages)
    When   its preview is made
    Then   the processed path differs from the original and the gray conversion is recorded
    """
    original, processed, steps = _preview(
        tmp_path, sample_png, OcrConfig(engine="ollama", preprocess_method=PreprocessMethod.AUTO)
    )

    assert original != processed
    assert steps == ("grayscale",)


@pytest.mark.criterion("Preview_Preprocessing_Shows_Before_And_After")
def test_a_preview_of_a_pdf_renders_its_first_page(tmp_path: Path, sample_pdf: Path) -> None:
    """
    Given  a single-page PDF and the automatic preparation
    When   its preview is made
    Then   both returned paths exist and the original is a PNG (first page rendered from PDF)
    """
    original, processed, _steps = _preview(
        tmp_path, sample_pdf, OcrConfig(preprocess_method=PreprocessMethod.AUTO)
    )

    assert original.exists()
    assert processed.exists()
    assert original.suffix.lower() == ".png"


def test_a_preview_applies_the_steps_a_page_needs(tmp_path: Path) -> None:
    """
    Given  a page lit unevenly (brightness 40 % at the left edge)
    When   its preview is made with the automatic preparation
    Then   the reported steps include the light step (parity with a real run)
    """
    import numpy as np  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    page = Image.new("RGB", (400, 120), (255, 255, 255))
    gradient = np.linspace(0.4, 1.0, 400)[None, :, None]
    source = tmp_path / "shadow.png"
    Image.fromarray((np.asarray(page, dtype=np.float32) * gradient).astype(np.uint8)).save(source)

    _original, _processed, steps = _preview(
        tmp_path, source, OcrConfig(preprocess_method=PreprocessMethod.AUTO)
    )

    assert "light" in steps


@pytest.mark.criterion("Preview_Preprocessing_Shows_Before_And_After")
def test_a_preview_uses_the_preparer_a_run_applies(
    tmp_path: Path, sample_png: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Given  the app's one page preparer, which a run of this config would apply
    When   a preview is made
    Then   it builds that preparer for the first page, with no debug steps and the run's models,
           so the preview shows what a run of these services applies
    """
    calls: list[tuple[Path, bool, ModelStore]] = []

    class _StubPreparer:
        def prepare(self, image: Path, recipe: PreparationRecipe) -> PreparedPage:
            return PreparedPage(image, ("stub_step",))

    def _build_page_preparer(*, tmp_dir: Path, save_steps: bool, store: ModelStore):
        calls.append((tmp_dir, save_steps, store))
        return _StubPreparer()

    monkeypatch.setattr(composition, "_build_page_preparer", _build_page_preparer)
    store = ModelStore(tmp_path / "models")
    services = build_app_services(files=FileParts(models=store))

    _original, _processed, steps = services.page_preview.prepare(
        sample_png, OcrConfig(preprocess_method=PreprocessMethod.AUTO), tmp_path
    )

    assert steps == ("stub_step",)
    assert calls == [(tmp_path, False, store)]


def test_a_preview_renders_at_the_configured_pdf_dpi(tmp_path: Path, sample_pdf: Path) -> None:
    """
    Given  an OcrConfig with a non-default pdf_render_dpi
    When   previews of a PDF are made at two resolutions
    Then   the rendered original of the higher one is wider
    """
    from PIL import Image  # noqa: PLC0415

    widths = []
    for dpi in (100, 300):
        folder = tmp_path / str(dpi)
        folder.mkdir()
        original, _processed, _steps = _preview(
            folder,
            sample_pdf,
            OcrConfig(preprocess_method=PreprocessMethod.NONE, pdf_render_dpi=dpi),
        )
        with Image.open(original) as image:
            widths.append(image.size[0])

    assert widths[1] > widths[0]


def test_a_text_file_has_no_preview(tmp_path: Path) -> None:
    """
    Given  a .txt file (text-only input, no image unit)
    When   its preview is asked for
    Then   a ValueError says that the preview needs image-based input
    """
    source = tmp_path / "notes.txt"
    source.write_text("some handwriting text")

    with pytest.raises(ValueError, match="image-based"):
        _preview(tmp_path, source, OcrConfig(preprocess_method=PreprocessMethod.NONE))


def test_every_preview_gets_its_own_folder() -> None:
    """
    Given  the preview service
    When   two preview folders are asked for
    Then   each exists and they differ, so one preview's removal leaves the other's pages
    """
    previews = build_app_services().page_preview

    first, second = previews.new_folder(), previews.new_folder()

    assert first.is_dir()
    assert second.is_dir()
    assert first != second


@pytest.mark.criterion("Preview_Preprocessing_Automatic_Leaves_A_Clean_Scan")
def test_the_automatic_preparation_does_nothing_to_a_clean_scan(
    tmp_path: Path, sample_png: Path
) -> None:
    """
    Given  a flat, evenly lit, upright page for the built-in reader
    When   its preview is made with the automatic preparation
    Then   no step is applied to it
    """
    _original, _processed, steps = _preview(
        tmp_path, sample_png, OcrConfig(engine="ppocr", preprocess_method=PreprocessMethod.AUTO)
    )

    assert steps == ()


@pytest.mark.criterion("Preview_Preprocessing_Writes_Nothing")
def test_a_preview_writes_only_into_its_own_folder(tmp_path: Path, sample_png: Path) -> None:
    """
    Given  a scan in a documents folder
    When   its preview is made
    Then   the documents folder is as it was, and no stored result or output file appears
    """
    documents = tmp_path / "documents"
    documents.mkdir()
    source = documents / "scan.png"
    source.write_bytes(sample_png.read_bytes())
    work = tmp_path / "preview"
    work.mkdir()
    before = {path for path in tmp_path.rglob("*") if work not in (path, *path.parents)}

    _preview(work, source, OcrConfig(preprocess_method=PreprocessMethod.AUTO))

    assert {path for path in tmp_path.rglob("*") if work not in (path, *path.parents)} == before
