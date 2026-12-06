"""The pages of one document: prepared, read, cleaned, and made into the app's text.

One path runs from the settings to the text a document is read as: the recipe the teacher chose
goes to the *PagePreparer*, the prepared page to the *PageReader*, its answer through
:func:`~teachers_teammate.domain.ocr_text.clean_ocr_text`, and the cleaned pages through the
engine's *NotationReader*, which is the one place that knows the notation the engine answers in.
What comes out is a :class:`~teachers_teammate.domain.text.Text` — the stored form, its notation
and its plain text together — with the lines' places.

A :class:`PageReadingService` is had from
:meth:`~teachers_teammate.application.engines.TextEngines.reader`, which meets the privacy rule
first: a page cannot be anonymised before it is read, so text recognition never leaves the
computers the teacher controls (:func:`reading_refusal`).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import threading
from typing import TYPE_CHECKING

from ...domain.data_location import online_ocr_reason
from ...domain.language import Language
from ...domain.ocr_text import clean_ocr_text
from ...domain.page_layout import PageReading, ScanBox
from ...domain.page_preparation import PreparedPage
from ...domain.request_figures import RequestFigures
from ...domain.stages import Stage
from ...domain.text import Text
from ...exceptions import (
    OCRError,
    RunStoppedError,
    StageError,
    StageErrorKind,
    stop_requested,
)
from ...messages import empty_ocr_answer, message_of, ocr_failed
from ._scan_places import PendingPlaces

if TYPE_CHECKING:
    from pathlib import Path

    from ...domain.ollama_address import ServerLocator
    from ...domain.page_preparation import PreparationRecipe
    from ..ports import NotationReader, PagePreparer, PageReader


def reading_refusal(
    engine: str, model: str, *, locate: ServerLocator, ollama_url: str, recognition: bool
) -> str:
    """Return why reading pages with *engine* and *model* is refused, or ``""`` when allowed.

    With recognition off no page is read, so a model that would read pages online is moot: the
    reason stands aside rather than refusing a run that reads nothing.
    """
    if not recognition:
        return ""
    return online_ocr_reason(engine, model, locate(ollama_url))


@dataclass(frozen=True)
class DocumentRead:
    """What reading the pages of one document gave."""

    text: Text
    """The document as the app reads it: the stored form, its notation and its plain text."""
    page_texts: tuple[str, ...]
    """One cleaned text per page, in the order the pages were read."""
    layout: tuple[ScanBox, ...] = ()
    """Where the lines of the pages stand in the text; empty when the run keeps no places."""


class PageReadingService:
    """Prepares and reads the pages of one document with the run's engine; makes them its text."""

    def __init__(
        self,
        *,
        preparer: PagePreparer,
        recipe: PreparationRecipe | None,
        reader: PageReader,
        notation: NotationReader,
        language: Language,
        stop_event: threading.Event | None = None,
        on_figures: Callable[[RequestFigures], None] | None = None,
    ) -> None:
        self._preparer = preparer
        self._recipe = recipe
        self._reader = reader
        self._notation = notation
        self._language = language
        self._stop_event = stop_event
        self._on_figures = on_figures

    def prepare(self, image: Path) -> PreparedPage:
        """Return *image* prepared as the spec's recipe asks, with the steps that ran.

        Without a recipe the page is read as it is.

        Raises:
            PipelineInputError: the file cannot be read.
        """
        if self._recipe is None:
            return PreparedPage(path=image)
        return self._preparer.prepare(image, self._recipe)

    def read_pages(
        self,
        pages: Sequence[Path],
        *,
        places: PendingPlaces | None = None,
        name: str = "",
        on_page: Callable[[int, int], None] | None = None,
        on_page_done: Callable[[str], None] | None = None,
        on_wait: Callable[[], None] | None = None,
    ) -> DocumentRead:
        """Return the text *pages* were read as, with its notation and the lines' places.

        *on_page* is called as ``on_page(page_number, total_pages)`` (1-based) right before each
        page is sent to the engine, *on_page_done* with the page's cleaned text right after it was
        read, and *on_wait* once when the pages read alongside are still being read.

        Raises:
            StageError: the engine could not read a page, or read nothing at all.  The reading
                names the page; a document read only in part is not a transcription.
            RunStoppedError: the run was stopped before or while a page was read.  Not an error
                of the engine.
        """
        readings = self._readings(pages, on_page=on_page, on_page_done=on_page_done)
        page_texts = tuple(reading.text for reading in readings)
        text = self._notation.pages(page_texts)
        if not text.source:
            raise StageError(empty_ocr_answer(), kind=StageErrorKind.ENGINE, stage=Stage.OCR)
        layout = (
            places.places(readings, text.source, text.format, name=name, on_wait=on_wait)
            if places is not None
            else ()
        )
        return DocumentRead(text=text, page_texts=page_texts, layout=layout)

    def _readings(
        self,
        pages: Sequence[Path],
        *,
        on_page: Callable[[int, int], None] | None,
        on_page_done: Callable[[str], None] | None,
    ) -> list[PageReading]:
        """Read and clean every page; the engine's failures become the stage's."""
        readings: list[PageReading] = []
        for index, page in enumerate(pages):
            if stop_requested(self._stop_event):
                raise RunStoppedError
            if on_page is not None:
                on_page(index + 1, len(pages))
            try:
                result = self._reader.read(page, language=self._language)
            except OCRError as exc:
                if stop_requested(self._stop_event):
                    # The request was cut off by the stop (or failed while stopping): not the
                    # engine's fault.
                    raise RunStoppedError from exc
                number = index + 1 if len(pages) > 1 else None
                raise StageError(
                    ocr_failed(number, message_of(exc)), kind=exc.kind, stage=Stage.OCR
                ) from exc
            reading = PageReading(
                text=clean_ocr_text(result.text), lines=result.lines, figures=result.figures
            )
            readings.append(reading)
            if self._on_figures is not None:
                self._on_figures(reading.figures)
            if on_page_done is not None:
                on_page_done(reading.text)
        return readings
