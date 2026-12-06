"""The pages of one document: read by the engine, cleaned, and made into the app's text."""

from __future__ import annotations

from collections.abc import Callable
import threading
from pathlib import Path

import pytest

from teachers_teammate.domain.language import Language
from teachers_teammate.application.engines import PendingPlaces, PageReadingService, reading_refusal
from teachers_teammate.domain.ollama_address import ServerAddress, ServerPlace
from teachers_teammate.domain.page_layout import ReadLine
from teachers_teammate.domain.page_preparation import PreparationRecipe, PreparedPage
from teachers_teammate.domain.setting_values import PreprocessMethod
from teachers_teammate.exceptions import OCRError, RunStoppedError, StageError, StageErrorKind
from teachers_teammate.infrastructure.ocr_formats import OcrOutputPostprocessor
from teachers_teammate.messages import MessageKey, detail
from tests.fakes.fake_page_reader import FakePagePreparer, FakePageReader

_BOX = ((0.1, 0.1), (0.9, 0.1), (0.9, 0.2), (0.1, 0.2))

_ENGLISH = Language("English")


def _service(
    *texts: str,
    lines: tuple[ReadLine, ...] = (),
    error: Exception | None = None,
    error_on: int | None = None,
    on_read: Callable[[Path], None] | None = None,
    stop_event: threading.Event | None = None,
    language: Language = _ENGLISH,
) -> tuple[PageReadingService, FakePageReader]:
    """Return the reading of a document with a fake engine, and the engine that records it."""
    reader = FakePageReader(
        texts=texts or ("extracted text",),
        lines=lines,
        error=error,
        error_on=error_on,
        on_read=on_read,
    )
    service = PageReadingService(
        preparer=FakePagePreparer(),
        recipe=None,
        reader=reader,
        notation=OcrOutputPostprocessor(),
        language=language,
        stop_event=stop_event,
    )
    return service, reader


# ── Preparing a page ───────────────────────────────────────────────────────


def test_a_page_is_prepared_by_the_recipe_of_the_spec(tmp_path: Path) -> None:
    """
    Given  a reading whose spec names a preparation recipe
    When   a page is prepared
    Then   the preparer is asked for that page with that recipe, and its answer is the page
    """
    preparer = FakePagePreparer(steps=("turn",))
    recipe = PreparationRecipe(method=PreprocessMethod.AUTO, engine="ppocr")
    service = PageReadingService(
        preparer=preparer,
        recipe=recipe,
        reader=FakePageReader(),
        notation=OcrOutputPostprocessor(),
        language=Language("English"),
    )
    page = tmp_path / "page.png"

    prepared = service.prepare(page)

    assert preparer.calls == [(page, recipe)]
    assert prepared == PreparedPage(path=page, steps=("turn",))


def test_a_page_without_a_recipe_is_read_as_it_is(tmp_path: Path) -> None:
    """
    Given  a reading whose spec names no preparation
    When   a page is prepared
    Then   the preparer is not asked and the page goes to the reader as it is
    """
    service, _reader = _service()
    page = tmp_path / "page.png"

    assert service.prepare(page) == PreparedPage(path=page)


# ── Reading the pages ──────────────────────────────────────────────────────


def test_a_document_without_pages_is_no_reading() -> None:
    """
    Given  a document without pages
    When   its pages are read
    Then   the engine is not asked and the reading is the empty answer every caller knows
    """
    service, reader = _service()

    with pytest.raises(StageError) as raised:
        service.read_pages([])

    assert reader.calls == []
    assert raised.value.args[0].key is MessageKey.EMPTY_OCR_ANSWER


def test_each_page_is_read_as_the_language_the_teacher_chose(tmp_path: Path) -> None:
    """
    Given  one page
    When   it is read as German
    Then   the engine is asked for that page in German, once
    """
    page = tmp_path / "page.png"
    service, reader = _service("hallo welt", language=Language("German"))

    read = service.read_pages([page])

    assert reader.calls == [(page, "German")]
    assert read.page_texts == ("hallo welt",)
    assert read.text.source == "hallo welt"


def test_the_pages_are_read_in_order_and_joined_into_one_text(tmp_path: Path) -> None:
    """
    Given  two pages
    When   they are read
    Then   both are read, in order, and the document is their text with a label per page
    """
    service, reader = _service("page one", "page two")
    pages = [tmp_path / "p1.png", tmp_path / "p2.png"]

    read = service.read_pages(pages)

    assert reader.pages_read == pages
    assert read.page_texts == ("page one", "page two")
    assert read.text.source == "Page 1:\npage one\nPage 2:\npage two"
    assert read.text.format == "plain"


def test_the_reading_is_cleaned_of_the_engines_own_noise(tmp_path: Path) -> None:
    """
    Given  an engine whose answer holds a reasoning block and a control token
    When   the page is read
    Then   the page's text is what is left of it
    """
    answer = " reading the page</think>Hello world<|im_end|>"
    service, _reader = _service(answer)

    read = service.read_pages([tmp_path / "page.png"])

    assert read.page_texts == ("Hello world",)


def test_every_page_is_reported_before_it_is_read(tmp_path: Path) -> None:
    """
    Given  two pages and a callback for the page a run is at
    When   they are read
    Then   the callback is told each page and the total, once per page, in order
    """
    service, _reader = _service("one", "two")
    seen: list[tuple[int, int]] = []

    service.read_pages(
        [tmp_path / "p1.png", tmp_path / "p2.png"],
        on_page=lambda page, total: seen.append((page, total)),
    )

    assert seen == [(1, 2), (2, 2)]


def test_each_page_is_handed_to_the_run_once_it_is_read(tmp_path: Path) -> None:
    """
    Given  two pages and a callback that takes the text of a page as it is read
    When   they are read
    Then   it is handed each page's text, cleaned, in order
    """
    service, _reader = _service("one", "two")
    seen: list[str] = []

    service.read_pages(
        [tmp_path / "p1.png", tmp_path / "p2.png"],
        on_page_done=seen.append,
    )

    assert seen == ["one", "two"]


def test_a_page_the_engine_answered_with_nothing_ends_the_reading(tmp_path: Path) -> None:
    """
    Given  an engine that answers a page with whitespace only
    When   the page is read
    Then   the reading fails as an empty answer, on the reading stage
    """
    service, _reader = _service("   ")

    with pytest.raises(StageError) as raised:
        service.read_pages([tmp_path / "page.png"])

    assert raised.value.args[0].key is MessageKey.EMPTY_OCR_ANSWER
    assert raised.value.stage == "ocr"


# ── The engine's failures ──────────────────────────────────────────────────


def test_a_page_the_engine_could_not_read_names_the_image(tmp_path: Path) -> None:
    """
    Given  an engine that fails on the only page
    When   the page is read
    Then   the failure is the reader's, names no page number — the error is about the image —
           and carries the engine's reason
    """
    service, _reader = _service(error=OCRError(detail("timeout")))

    with pytest.raises(StageError) as raised:
        service.read_pages([tmp_path / "doc.png"])

    assert raised.value.kind is StageErrorKind.ENGINE
    assert raised.value.stage == "ocr"
    message = raised.value.args[0]
    assert message.key is MessageKey.OCR_FAILED
    assert message.args["page"] is None
    assert message.args["reason"].args["text"] == "timeout"


def test_a_page_the_engine_could_not_read_is_numbered_in_a_longer_document(tmp_path: Path) -> None:
    """
    Given  two pages and an engine that fails on the second
    When   they are read
    Then   the failure names page 2
    """
    service, _reader = _service(error=OCRError(detail("read error")), error_on=2)

    with pytest.raises(StageError) as raised:
        service.read_pages([tmp_path / "p1.png", tmp_path / "p2.png"])

    assert raised.value.args[0].args["page"] == 2


def test_a_page_the_engine_failed_while_stopping_is_a_stop(tmp_path: Path) -> None:
    """
    Given  the engine fails the request that "Stop now" cut off
    When   the page is read
    Then   the reading is stopped, not failed
    """
    stop = threading.Event()

    def press_stop(_page: Path) -> None:
        stop.set()

    service, _reader = _service(
        error=OCRError(detail("connection closed")), on_read=press_stop, stop_event=stop
    )

    with pytest.raises(RunStoppedError):
        service.read_pages([tmp_path / "p1.png"])


# ── Stop ───────────────────────────────────────────────────────────────────


def test_no_page_is_read_once_the_run_is_stopped(tmp_path: Path) -> None:
    """
    Given  "Stop now" pressed before the pages are read
    When   the pages are read
    Then   the engine is not asked and the reading is stopped
    """
    stop = threading.Event()
    stop.set()
    service, reader = _service(stop_event=stop)

    with pytest.raises(RunStoppedError):
        service.read_pages([tmp_path / "doc.png"])

    assert reader.calls == []


def test_a_stop_between_two_pages_ends_the_reading(tmp_path: Path) -> None:
    """
    Given  "Stop now" pressed while the first page is read
    When   the second page is read
    Then   it is not sent to the engine, and the reading is stopped
    """
    stop = threading.Event()

    def press_stop(_page: Path) -> None:
        stop.set()

    service, reader = _service("first page", on_read=press_stop, stop_event=stop)

    with pytest.raises(RunStoppedError):
        service.read_pages([tmp_path / "p1.png", tmp_path / "p2.png"])

    assert len(reader.calls) == 1


# ── Where the lines stand ──────────────────────────────────────────────────


def test_the_lines_of_the_pages_are_placed_in_the_text_that_was_read(tmp_path: Path) -> None:
    """
    Given  an engine that gives the line of each page with its box, and the run places lines
    When   the pages are read
    Then   the place of the line is its range in the document, on its own page
    """
    lines = (ReadLine(text="Die Katze", confidence=0.9, boxes=(_BOX,)),)
    service, _reader = _service("Die Katze", lines=lines)
    places = PendingPlaces(None)

    read = service.read_pages([tmp_path / "p1.png"], places=places, name="doc.pdf")

    (place,) = read.layout
    assert (place.page, read.text.source[place.start : place.end]) == (0, "Die Katze")


def test_a_run_without_places_stores_none(tmp_path: Path) -> None:
    """
    Given  an engine that gives the line of the page with its box, and a run that keeps no place
    When   the page is read
    Then   the reading carries no place and the text is the same
    """
    lines = (ReadLine(text="Die Katze", confidence=0.9, boxes=(_BOX,)),)
    service, _reader = _service("Die Katze", lines=lines)

    read = service.read_pages([tmp_path / "p1.png"])

    assert read.layout == ()
    assert read.text.source == "Die Katze"


# ── The engine a run may not read with ─────────────────────────────────────


def test_an_engine_on_another_computer_is_refused() -> None:
    """
    Given  the one online engine, and a run that reads pages
    When   the run asks whether it may read with it
    Then   it is refused, with the reason the privacy rule gives
    """
    reason = reading_refusal(
        "ollama",
        "gpt-oss:120b-cloud",
        locate=lambda _url: ServerAddress(host="127.0.0.1", place=ServerPlace.THIS_COMPUTER),
        ollama_url="http://localhost:11434",
        recognition=True,
    )

    assert reason != ""


def test_nothing_is_refused_when_the_run_reads_no_page() -> None:
    """
    Given  the one online engine, and a run with text recognition switched off
    When   the run asks whether it may read with it
    Then   nothing is refused: no page is read anyway
    """
    assert (
        reading_refusal(
            "ollama",
            "gpt-oss:120b-cloud",
            locate=lambda _url: ServerAddress(host="127.0.0.1", place=ServerPlace.THIS_COMPUTER),
            ollama_url="http://localhost:11434",
            recognition=False,
        )
        == ""
    )
