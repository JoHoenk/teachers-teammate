"""Unit tests for teachers_teammate.infrastructure.input_provider_factory."""

from __future__ import annotations

from pathlib import Path

import pytest

from teachers_teammate.config import OcrConfig
from teachers_teammate.infrastructure.input_provider_factory import (
    InputOptions,
    get_input_provider,
    supported_suffixes,
)
from teachers_teammate.infrastructure.input_providers import (
    ImageInputProvider,
    PdfInputProvider,
    TextInputProvider,
)
from teachers_teammate.domain.input_payload import SUPPORTED_SUFFIXES


# ── supported_suffixes ─────────────────────────────────────────────────────


def test_supported_suffixes_matches_interfaces_constant() -> None:
    """
    Given  the factory module and the canonical suffix list
    When   supported_suffixes() is called
    Then   it returns the same frozenset as SUPPORTED_SUFFIXES (the canonical source —
           membership content is asserted in test_input_payload.py)
    """
    assert supported_suffixes() == SUPPORTED_SUFFIXES


# ── get_input_provider dispatch ────────────────────────────────────────────


@pytest.mark.parametrize(
    ("suffix", "expected_type"),
    [
        (".pdf", PdfInputProvider),
        (".png", ImageInputProvider),
        (".jpg", ImageInputProvider),
        (".jpeg", ImageInputProvider),
        (".txt", TextInputProvider),
        # Case-insensitive: suffix is normalised to lowercase before dispatch.
        (".PDF", PdfInputProvider),
        (".PNG", ImageInputProvider),
    ],
)
def test_get_input_provider_dispatches_by_suffix(
    suffix: str, expected_type: type, tmp_path: Path
) -> None:
    """
    Given  a supported file suffix (any case)
    When   get_input_provider is called
    Then   an instance of the matching provider class is returned
    """
    provider = get_input_provider(suffix, tmp_dir=tmp_path)
    assert isinstance(provider, expected_type)


@pytest.mark.parametrize("suffix", sorted(SUPPORTED_SUFFIXES))
def test_every_offered_suffix_has_a_provider(suffix: str, tmp_path: Path) -> None:
    """
    Given  every input suffix the app offers a teacher
    When   get_input_provider is called for it
    Then   a provider is built, so the offered list and the builders cannot drift apart
    """
    assert get_input_provider(suffix, tmp_dir=tmp_path) is not None


def test_get_input_provider_threads_pdf_dpi_to_pdf_provider(tmp_path: Path) -> None:
    """
    Given  a .pdf suffix and an explicit pdf_dpi
    When   get_input_provider is called
    Then   the constructed PdfInputProvider carries that DPI
    """
    provider = get_input_provider(".pdf", tmp_dir=tmp_path, options=InputOptions(pdf_dpi=150))
    assert isinstance(provider, PdfInputProvider)
    assert provider._pdf_dpi == 150


def test_get_input_provider_threads_text_layer_mode_to_pdf_provider(tmp_path: Path) -> None:
    """
    Given  a .pdf suffix and InputOptions with pdf_text_layer="never"
    When   get_input_provider is called
    Then   the constructed PdfInputProvider carries that mode
    """
    options = InputOptions(pdf_text_layer="never")

    provider = get_input_provider(".pdf", tmp_dir=tmp_path, options=options)

    assert isinstance(provider, PdfInputProvider)
    assert provider._text_layer == "never"


def test_input_options_come_from_the_recognition_settings() -> None:
    """
    Given  a bitmap recognition config with its own PDF resolution and text-layer mode
    When   InputOptions.from_ocr builds the options a loader is given
    Then   the PDF pages are rendered at that resolution, under that text-layer mode
    """
    options = InputOptions.from_ocr(
        OcrConfig(engine="ppocr", pdf_render_dpi=150, pdf_text_layer="always")
    )

    assert options.pdf_dpi == 150
    assert options.pdf_text_layer == "always"


# ── Error path ─────────────────────────────────────────────────────────────


def test_get_input_provider_unsupported_suffix_raises_value_error(tmp_path: Path) -> None:
    """
    Given  an unsupported suffix '.xyz'
    When   get_input_provider is called
    Then   ValueError is raised and the message mentions the unsupported suffix
    """
    with pytest.raises(ValueError, match=r"\.xyz"):
        get_input_provider(".xyz", tmp_dir=tmp_path)


def test_get_input_provider_error_message_lists_supported_suffixes(tmp_path: Path) -> None:
    """
    Given  an unsupported suffix
    When   get_input_provider raises ValueError
    Then   the error message lists '.pdf' as a supported suffix
    """
    with pytest.raises(ValueError, match=r"\.pdf"):
        get_input_provider(".docx", tmp_dir=tmp_path)
