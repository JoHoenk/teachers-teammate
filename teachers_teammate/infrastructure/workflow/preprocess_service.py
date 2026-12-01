"""Input loading and preprocessing stage service."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

from ...domain.page_preparation import PreparedPage
from ...exceptions import PipelineInputError, RecognitionSwitchedOffError
from ...interfaces import (
    ImageUnit,
    InputPayload,
    InputProvider,
    TextOrigin,
)
from ...messages import input_without_content, input_without_units
from ..input_provider_factory import get_input_provider


class PreparedInput(NamedTuple):
    """Result of :meth:`PreprocessService.preprocess_input`."""

    ocr_inputs: list[Path]
    """OCR-ready (preprocessed) page images; empty when the input is text."""
    steps_per_page: list[tuple[str, ...]]
    """What preparation did to each page of ``ocr_inputs``, in that order."""
    source_image: Path | None
    """Image used as the document's source preview, if any."""
    reading_hint: str | None
    """Text that replaces OCR (TXT file or PDF text layer); ``None`` when OCR is needed."""
    text_origin: TextOrigin | None
    text_layer_note: str | None = None
    """Why a PDF's text layer was not used and OCR runs instead; ``None`` otherwise."""
    page_images: tuple[Path, ...] = ()
    """Every page rendered for the scan, in page order, when the units are not images.

    A PDF read through its text layer has no image units, but its pages are what the teacher
    compares the text with.  Empty when the units are the pages themselves.
    """
    original_pages: tuple[Path, ...] = ()
    """Each image unit as it was loaded, in the order of ``ocr_inputs``, before preparation.

    The teacher compares the text with the page as it was scanned, so the app keeps it next to
    the prepared page.  Empty when the input has no image units.
    """

    @property
    def steps(self) -> list[str]:
        """Every step the whole input went through, in page order."""
        return [step for page in self.steps_per_page for step in page]


class PreprocessService:
    """Loads input units and prepares OCR-ready images or reading hints."""

    def __init__(
        self,
        *,
        tmp_dir: Path,
        prepare: Callable[[Path], PreparedPage],
        provider_factory: Callable[[str, Path], InputProvider] | None = None,
    ) -> None:
        """*prepare* is the text engines' preparation of one page, as the run's recipe asks."""
        self._tmp_dir = tmp_dir
        self._prepare = prepare
        self._provider_factory = provider_factory or (
            lambda suffix, tmp_dir: get_input_provider(suffix, tmp_dir=tmp_dir)
        )

    def load_input(self, file: Path) -> InputPayload:
        """Resolve and execute the proper input provider for *file*."""
        provider = self._provider_factory(file.suffix, self._tmp_dir)
        return provider.load(file)

    def preprocess_input(
        self,
        file: Path,
        *,
        allow_images: bool = True,
    ) -> PreparedInput:
        """Load *file* and preprocess its page images (or pass its text through).

        With ``allow_images=False`` (text recognition is switched off) an input that has to be
        read from page images raises :exc:`RecognitionSwitchedOffError` before any page is
        preprocessed: its text cannot be had without recognition.  Text files and PDFs with a
        usable text layer pass.
        """
        payload = self.load_input(file)
        if not payload.units:
            raise PipelineInputError(input_without_units(file.name))
        if not allow_images and any(isinstance(unit, ImageUnit) for unit in payload.units):
            raise RecognitionSwitchedOffError(file.name)

        preprocessed: list[Path] = []
        originals: list[Path] = []
        steps_per_page: list[tuple[str, ...]] = []
        text_parts: list[str] = []
        for unit in payload.units:
            if isinstance(unit, ImageUnit):
                page = self._prepare(unit.path)
                preprocessed.append(page.path)
                originals.append(unit.path)
                steps_per_page.append(page.steps)
            elif unit.text:
                text_parts.append(unit.text)

        reading_hint = "\n\n".join(text_parts).strip() if text_parts else None
        if not preprocessed and reading_hint is None:
            raise PipelineInputError(input_without_content(file.name))
        return PreparedInput(
            preprocessed,
            steps_per_page,
            payload.source_image,
            reading_hint,
            payload.text_origin,
            payload.text_layer_note,
            tuple(payload.page_images),
            tuple(originals),
        )
