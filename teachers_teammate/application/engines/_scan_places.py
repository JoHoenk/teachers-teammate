"""Where the lines of a scan stand in the text read from it: the alignment, and the reading alongside.

The fuzzy step of the scan link happens once, while reading, between two readings of one page:
the lines and boxes the built-in reader finds, and the text the run stored — the built-in
reader's own, or an Ollama reader's.  Everything after it is between clean texts and uses the
word diff the app already has.

The alignment is made on characters, not on words: a misread word shares most of its letters
with the word that was written, so the stretches it sits in hold, while a word diff's long
replacements drift (measured on 8 handwritten pages: 89 % of the sentences placed against 72 %).
RapidFuzz does a whole document in under a millisecond; the standard library needs two orders of
magnitude longer for the same answer.

The places are stored next to the reading, not as a result: what they are made from is the text
and the pages, so they are made again when either moved on.

:class:`ScanPlaces` is what a run builds when it keeps the places: with the built-in reader its
own lines are used, with another reader the built-in one reads each page alongside, on a thread
of its own, while the run's reader waits for its answers.  The places are an addition to the
reading: no failure of theirs, and no stop, costs the reading itself.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
import logging
from pathlib import Path
import threading
from typing import TYPE_CHECKING

from rapidfuzz.distance import Levenshtein

from ...domain.formatted_text import join_labelled_pages, normalize_text_format
from ...domain.language import Language
from ...domain.ocr_text import clean_ocr_text
from ...domain.page_layout import LineAt, Opcode, PageReading, ScanBox, place
from ...domain.text import Text
from ...exceptions import RunStoppedError, stop_requested
from ...messages import log_failure

if TYPE_CHECKING:
    from ..ports import PageReader

_logger = logging.getLogger(__name__)


def opcodes(one: str, other: str) -> tuple[Opcode, ...]:
    """Return the character alignment of two texts: what matches, and what stands for what."""
    if not one or not other:
        return ()
    found = Levenshtein.opcodes(_folded(one), _folded(other))
    # The stub types the items as a class; at run time they are the 5-tuples difflib gives too.
    return tuple(found.as_list())  # ty: ignore[invalid-return-type]


def _folded(text: str) -> str:
    """Return *text* lower-cased character by character, so every offset stays where it was.

    ``str.lower`` makes two characters of some (``İ``), which would move every match after it.
    """
    return "".join(low if len(low := char.lower()) == 1 else char for char in text)


def places(readings: Sequence[PageReading], reading: str, text_format: str) -> tuple[ScanBox, ...]:
    """Return the lines of *readings* with their range in *reading*.

    *reading* is the document's text as it was stored, in *text_format*; its plain text is what
    the lines are placed in.  The pages of *readings* are joined the way the run joined them, so
    the labels that number the pages anchor the matches.
    """
    if not readings or not reading.strip():
        return ()
    joined, pages = _joined(readings)
    plain = Text.parse(reading, normalize_text_format(text_format)).plain
    lines = [
        line
        for index, (base, text, page) in enumerate(pages)
        for line in _lines_at(page, index, base, text)
    ]
    return place(lines, opcodes(joined, plain), plain)


def _joined(
    readings: Sequence[PageReading],
) -> tuple[str, tuple[tuple[int, str, PageReading], ...]]:
    """Return the pages joined as the run joins them, and where each page begins in that text.

    The joining is :func:`~teachers_teammate.domain.formatted_text.join_labelled_pages`, so the
    ``Page N:`` labels sit where the stored text has them; the bases are the same arithmetic
    that function does, kept here so a line's place is its index in the joined text.
    """
    texts = [clean_ocr_text(reading.text) for reading in readings]
    joined = join_labelled_pages(texts)
    at = 0
    pages: list[tuple[int, str, PageReading]] = []
    for number, (text, reading) in enumerate(zip(texts, readings, strict=True), start=1):
        if len(texts) > 1:
            at += len(f"Page {number}:\n")
        pages.append((at, text, reading))
        at += len(text) + 1
    return joined, tuple(pages)


def _lines_at(page: PageReading, index: int, base: int, text: str) -> list[LineAt]:
    """Return the lines of page *index*, with where each stands in *text*, which begins at *base*.

    A line the cleaner changed is left out: its words no longer stand where the reader found
    them, so its place would point at another line's words.
    """
    lines: list[LineAt] = []
    at = 0
    for line in page.lines:
        found = text.find(line.text, at)
        if found < 0:
            _logger.debug("a line is not in its page's cleaned text, it stays unplaced")
            continue
        placed = replace(line, page=index)
        lines.append(LineAt(placed, base + found, base + found + len(line.text)))
        at = found + len(line.text)
    return lines


class ScanPlaces:
    """Makes the places of a run's readings; built only when the run keeps them."""

    def __init__(self, alongside: PageReader | None, stop_event: threading.Event | None = None):
        """*alongside* reads each page next to the run's reader; ``None`` with the built-in one."""
        self._alongside = alongside
        self._stop_event = stop_event

    def begin(self, pages: Sequence[Path], language: Language) -> PendingPlaces:
        """Start what the places of *pages* need while the run's reader reads them."""
        pending = PendingPlaces(self._stop_event)
        if self._alongside is not None and pages:
            pending.start(self._alongside, tuple(pages), language)
        return pending


class PendingPlaces:
    """The places of one document, from its pages being read to the text they are made in."""

    def __init__(self, stop_event: threading.Event | None):
        self._stop_event = stop_event
        self._abandoned = threading.Event()
        self._thread: threading.Thread | None = None
        self._read: tuple[PageReading, ...] = ()

    def start(self, reader: PageReader, pages: tuple[Path, ...], language: Language) -> None:
        """Read *pages* with *reader* on a thread of its own."""
        self._thread = threading.Thread(
            target=self._read_pages,
            args=(reader, pages, language),
            name="scan-places",
            daemon=True,
        )
        self._thread.start()

    def places(
        self,
        readings: Sequence[PageReading],
        text: str,
        text_format: str,
        *,
        name: str,
        on_wait: Callable[[], None] | None = None,
    ) -> tuple[ScanBox, ...]:
        """Return where the lines of the pages stand in *text*, or none when they cannot be had.

        *on_wait* is called once when the reading alongside is still on a page, before the run
        waits for it.
        """
        try:
            if any(reading.lines for reading in readings):
                pages = readings
            else:
                pages = self._wait(on_wait)
            if not pages or stop_requested(self._stop_event):
                return ()
            return places(pages, text, text_format)
        except Exception as exc:  # noqa: BLE001  # the places are an addition; the reading stays
            log_failure(_logger, f"The places of {name} stay away", exc)
            return ()

    def close(self) -> None:
        """Let the reading alongside go; it ends after the page it is on."""
        self._abandoned.set()
        if self._thread is not None:
            self._thread.join()

    def _wait(self, on_wait: Callable[[], None] | None) -> tuple[PageReading, ...]:
        """Return the pages read alongside, once they are all read; none without them."""
        if self._thread is None:
            return ()
        if on_wait is not None and self._thread.is_alive():
            on_wait()
        self._thread.join()
        return self._read

    def _read_pages(self, reader: PageReader, pages: tuple[Path, ...], language: Language) -> None:
        read: list[PageReading] = []
        try:
            for page in pages:
                if self._abandoned.is_set() or stop_requested(self._stop_event):
                    return
                read.append(reader.read(page, language=language))
        except RunStoppedError:
            return  # stopped: places of half the pages would point at half a document
        except Exception as exc:  # noqa: BLE001  # a page the reader cannot read costs only the places
            log_failure(_logger, "A page read for the places failed", exc)
            return
        self._read = tuple(read)
