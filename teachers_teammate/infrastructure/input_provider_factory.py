"""Provider resolver/factory for input ingestion.

The pipeline uses this module as the single source of truth for:
- supported input suffixes
- provider class selection by suffix
- provider construction details
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from ..domain.input_payload import INPUT_KINDS, SUPPORTED_SUFFIXES, ImageUnit
from ..domain.pdf_text_layer import PdfTextLayerMode
from ..exceptions import PipelineInputError
from ..infrastructure.input_providers import InputProvider
from ..messages import unsupported_input_suffix

if TYPE_CHECKING:
    from ..config import OcrConfig


@dataclass(frozen=True)
class InputOptions:
    """Settings that influence how input files are loaded.

    Every builder receives the whole object and picks what it needs, so a new
    format-specific option does not change any builder signature.
    """

    pdf_dpi: int = 300
    """Render resolution for PDF pages."""
    pdf_text_layer: PdfTextLayerMode = "auto"
    """Whether a PDF's embedded text may replace OCR."""

    @classmethod
    def from_ocr(cls, ocr: OcrConfig) -> InputOptions:
        """Return the input options selected by an :class:`~teachers_teammate.config.OcrConfig`."""
        return cls(pdf_dpi=ocr.pdf_render_dpi, pdf_text_layer=ocr.pdf_text_layer)


_ProviderBuilder = Callable[[Path, InputOptions], InputProvider]


def _build_pdf(tmp_dir: Path, options: InputOptions) -> InputProvider:
    from .input_providers import PdfInputProvider  # noqa: PLC0415

    return PdfInputProvider(
        tmp_dir=tmp_dir, pdf_dpi=options.pdf_dpi, text_layer=options.pdf_text_layer
    )


def _build_image(_tmp_dir: Path, _options: InputOptions) -> InputProvider:
    from .input_providers import ImageInputProvider  # noqa: PLC0415

    return ImageInputProvider()


def _build_text(_tmp_dir: Path, _options: InputOptions) -> InputProvider:
    from .input_providers import TextInputProvider  # noqa: PLC0415

    return TextInputProvider()


_BUILDERS: dict[str, _ProviderBuilder] = {
    "pdf": _build_pdf,
    "image": _build_image,
    "text": _build_text,
}

_SUFFIX_TO_BUILDER: dict[str, _ProviderBuilder] = {
    suffix: _BUILDERS[kind] for suffix, kind in INPUT_KINDS.items()
}


def supported_suffixes() -> frozenset[str]:
    """Return all input suffixes handled by registered providers."""
    return SUPPORTED_SUFFIXES


def get_input_provider(
    suffix: str,
    *,
    tmp_dir: Path,
    options: InputOptions | None = None,
) -> InputProvider:
    """Resolve and construct an :class:`InputProvider` for *suffix*."""
    normalized = suffix.lower()
    builder = _SUFFIX_TO_BUILDER.get(normalized)
    if builder is None:
        supported = ", ".join(sorted(_SUFFIX_TO_BUILDER))
        raise PipelineInputError(unsupported_input_suffix(suffix, supported))
    return builder(tmp_dir, options or InputOptions())


def first_page_image(source: Path, pdf_dpi: int, tmp_dir: Path) -> Path | None:
    """Return the first page of *source* as an image, ``None`` for a file that holds only text.

    A PDF's page is always rendered, whatever its text layer holds.
    """
    options = InputOptions(pdf_dpi=pdf_dpi, pdf_text_layer="never")
    payload = get_input_provider(source.suffix, tmp_dir=tmp_dir, options=options).load(source)
    return next((unit.path for unit in payload.units if isinstance(unit, ImageUnit)), None)
