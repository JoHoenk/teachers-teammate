"""Everything checking a document shows about it, in one query.

This module is the one place that reads a stored document and says what checking it shows — the
texts, the review aligned with them, the items the list numbers, the pages of the scan and how the
results were sent.  A view asks for it once per document and once per stored edit; nothing else
assembles that state.

Pure apart from the state it is built from: no Qt, no I/O of its own.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from ...domain.data_location import SentStatus
from ...domain.document_view import DocumentStateView
from ...domain.formatted_text import TextFormat, normalize_text_format
from ...domain.offset_map import OffsetMap
from ...domain.page_layout import Mark, ScanBox, carried, mark_of_line, marks, sentence_at
from ...domain.proofreading.review import AlignedReview, CorrectionReview, align
from ...domain.task_text import locate
from ...domain.teacher_work import WorkStatus, looked_at_progress
from ...domain.text import Text
from ...messages import Message
from ._check_items import CheckItem, check_items, countable_keys

_CACHE_SIZE = 64


@dataclass(frozen=True)
class PreprocessInfo:
    """How a document's pages were produced.

    ``original_img`` is the first page before preprocessing (``""`` if none was kept).
    ``steps`` lists the applied preprocessing steps: ``None`` = unknown (cache written before
    this was recorded), ``()`` = none applied.
    """

    original_img: str = ""
    steps: tuple[str, ...] | None = None


@dataclass(frozen=True)
class CheckDocument:
    """One document as checking it shows it."""

    source_id: str
    name: str
    transcription: str
    """The transcription as stored, Markdown marks included."""
    corrected: str
    """The proofread text as stored; empty when the document has no proofreading."""
    answer_text: str
    """The machine's own proofread text; equals :attr:`corrected` when the teacher changed
    nothing.  It is what tells a change the model made without an explanation from one the
    teacher made."""
    text_format: TextFormat
    raw_plain: str
    """The plain text of :attr:`transcription` — what the review's offsets are in."""
    corrected_plain: str
    review: CorrectionReview | None
    warnings: tuple[Message, ...]
    """Why the review is missing or incomplete; empty when there is nothing to say."""
    aligned: AlignedReview | None
    """The review matched to the current texts; ``None`` without a proofreading.

    Without a stored review the diff is still taken, against an empty review: the changes are
    then corrections without explanation, which is what the list shows for a proofreading whose
    explanations were lost.
    """
    items: tuple[CheckItem, ...]
    """What the list shows, in text order and numbered 1..n."""
    pages: tuple[Path, ...]
    """The prepared pages of the scan, in page order; empty when none was kept."""
    original_pages: tuple[Path | None, ...]
    """The same pages as they were scanned; ``None`` where the original was not kept."""
    preprocess: PreprocessInfo
    content_review: str
    """The stored content review, as Markdown; empty when there is none."""
    sent: Mapping[str, SentStatus]
    """How each stored result was sent, keyed by stage."""
    sent_text: str
    """The text the stored proofreading was sent as, in the notation of the document.

    Empty when names were not hidden (the transcription went as written) and for a result an
    older version stored; :attr:`sent` tells names hidden from names as written, and
    :func:`sent_view_of` reads it."""
    sent_map: Mapping[str, str]
    """The placeholder map of :attr:`sent_text`: placeholder → the original the model found."""
    work: WorkStatus
    """What the teacher changed and decided about this document."""
    looked_at_progress: tuple[int, int]
    """``(looked at, countable)`` over the items the list counts, the minor group as one."""
    scan_boxes: tuple[ScanBox, ...] = ()
    """Where the lines of the scan stand in :attr:`raw_plain`, with their boxes and confidence.

    Empty when the reader gave no layout, its models were not there, or a fix moved the text out
    from under the places: the scan then marks nothing, and the page says what the text says.
    """

    task_segments: tuple[tuple[int, int], ...] = ()
    """Where the printed text stands in :attr:`raw_plain`: start and end of each stretch.

    Empty when nothing marks the document, or when the marked text is no longer in it.
    """

    task_text_taken_back: bool = False
    """The teacher proofreads printed text of this document after all: a mark covers a line
    that one of their "not task" entries takes back."""

    @property
    def has_proofreading(self) -> bool:
        """Whether the document has a proofread text to show."""
        return bool(self.corrected.strip())


def check_document_of(view: DocumentStateView) -> CheckDocument:
    """Return what checking a stored document shows."""
    text_format = normalize_text_format(view.text_format)
    raw_plain = Text.parse(view.transcription, text_format).plain
    corrected_plain = Text.parse(view.corrected, text_format).plain
    reading = Text.parse(
        view.reading or view.transcription,
        normalize_text_format(view.reading_format or text_format),
    ).plain
    machine_text = view.answer_text or view.corrected
    machine_plain = Text.parse(machine_text, text_format).plain
    review = view.answer_review
    aligned = _aligned(raw_plain, corrected_plain, review, view.corrected, machine_plain)
    pages = tuple(Path(page) for page in view.page_images)
    items = _items(aligned)
    return CheckDocument(
        source_id=view.source_id,
        name=view.name,
        transcription=view.transcription,
        corrected=view.corrected,
        answer_text=machine_text,
        text_format=text_format,
        raw_plain=raw_plain,
        corrected_plain=corrected_plain,
        review=review,
        warnings=view.answer_warnings,
        aligned=aligned,
        items=items,
        pages=pages,
        original_pages=_original_pages(view, len(pages)),
        preprocess=PreprocessInfo(view.original_img, view.preprocess_steps),
        content_review=view.evaluation_text,
        sent=view.sent,
        sent_text=view.sent_text,
        sent_map=view.sent_map,
        work=view.work,
        looked_at_progress=looked_at_progress(countable_keys(items), view.work.looked_at),
        scan_boxes=_scan_boxes(view.reading_layout, reading, raw_plain),
        task_segments=_task_stretches(raw_plain, view.task_marks, view.not_task),
        task_text_taken_back=bool(view.not_task)
        and _task_stretches(raw_plain, view.task_marks)
        != _task_stretches(raw_plain, view.task_marks, view.not_task),
    )


def _task_stretches(
    plain: str, marks: Sequence[str], not_task: Sequence[str] = ()
) -> tuple[tuple[int, int], ...]:
    """Return start and end of each stretch of printed text the marks leave alone in *plain*."""
    if not marks:
        return ()
    return tuple(
        (segment.start, segment.end)
        for segment in locate(plain, marks, not_task)
        if segment.kind == "task"
    )


def _scan_boxes(layout: tuple[ScanBox, ...], reading: str, raw_plain: str) -> tuple[ScanBox, ...]:
    """Return the places of the scan's lines, carried into *raw_plain* where a fix moved them.

    The places were made against the reading as the reader gave it; the teacher's fix of the
    transcription moves every character after it.  A box whose range the fix wiped out is
    dropped: nothing of that line is left to point at.
    """
    if not layout or not raw_plain:
        return ()
    if reading == raw_plain:
        return layout
    return carried(layout, OffsetMap.between(reading, raw_plain))


def _original_pages(view: DocumentStateView, count: int) -> tuple[Path | None, ...]:
    """Return the page as it was scanned for each prepared page, ``None`` where none was kept."""
    if not count:
        return ()
    kept = [Path(page) for page in view.original_images]
    return (*kept[:count], *([None] * max(0, count - len(kept))))


def _items(aligned: AlignedReview | None) -> tuple[CheckItem, ...]:
    """Return the items of *aligned*, or none without a proofreading."""
    if aligned is None:
        return ()
    return check_items(aligned)


def _aligned(
    raw_plain: str,
    corrected_plain: str,
    review: CorrectionReview | None,
    corrected: str,
    machine_plain: str,
) -> AlignedReview | None:
    """Return *review* matched to the two plain texts, or ``None`` without a proofreading.

    A proofreading whose review was lost is aligned against an empty review: the diff is still
    the ground truth of what the text says, and every change is then a correction without
    explanation.  *machine_plain* is the machine's own text, so a change it made without an
    explanation is not mistaken for the teacher's.
    """
    if not corrected.strip():
        return None
    return _align_cached(raw_plain, corrected_plain, review or CorrectionReview(), machine_plain)


@lru_cache(maxsize=_CACHE_SIZE)
def _align_cached(
    raw_plain: str, corrected_plain: str, review: CorrectionReview, machine_plain: str
) -> AlignedReview:
    """Align one pair of texts against one review, once: typing re-aligns on every pause."""
    return align(raw_plain, corrected_plain, review, machine_plain=machine_plain)


# ── Where the scan marks ──────────────────────────────────────────────────────


def mark_for_cursor(doc: CheckDocument, offset: int, *, corrected: bool = False) -> Mark | None:
    """Return what the scan draws for the sentence the plain *offset* of *doc* stands in.

    *corrected* says *offset* is one of :attr:`CheckDocument.corrected_plain` — the cursor of
    *With corrections* and *Final text* — and otherwise one of the transcription.  The sentence
    is the corrected text's where there is one, whose full stops the proofreading set, carried
    into the transcription; without one it is the transcription's.  What no sentence closes (a
    heading, a list item, a date) is marked by its line.  ``None`` when the place is not sure:
    nothing placed covers the sentence, and the window shows the page instead.
    """
    if not doc.scan_boxes:
        return None
    raw, fixed = doc.raw_plain, doc.corrected_plain
    if not fixed.strip() or fixed == raw:
        return _mark_in(raw, offset, offset, doc.scan_boxes, None)
    to_raw = _offset_map(fixed, raw)
    in_fixed = offset if corrected else _offset_map(raw, fixed).start(offset)
    in_raw = to_raw.start(offset) if corrected else offset
    return _mark_in(fixed, in_fixed, in_raw, doc.scan_boxes, to_raw)


def _mark_in(
    text: str,
    offset: int,
    in_raw: int,
    boxes: tuple[ScanBox, ...],
    to_raw: OffsetMap | None,
) -> Mark | None:
    """Return the mark of the sentence of *text* at *offset*, carried by *to_raw* to the boxes."""
    sentence = sentence_at(text, offset)
    if sentence is None or not sentence.closed:
        return mark_of_line(in_raw, boxes)
    if to_raw is None:
        return marks(sentence.start, sentence.end, boxes)
    return marks(to_raw.start(sentence.start), to_raw.end(sentence.end), boxes)


@lru_cache(maxsize=_CACHE_SIZE)
def _offset_map(text: str, other: str) -> OffsetMap:
    """Map *text* onto *other*, once per pair: the cursor keeps moving."""
    return OffsetMap.between(text, other)


def mark_in_view(doc: CheckDocument, offset: int, text: str) -> Mark | None:
    """Return the mark for the plain *offset* of *text*, a view's copy of the transcription.

    *text* is what a view shows for the transcription: the text itself, or the string a request
    is made from, with the placeholders in it.  The pair is mapped here, so a view holds no cache
    of texts of its own.
    """
    if text == doc.raw_plain:
        return mark_for_cursor(doc, offset)
    return mark_for_cursor(doc, _offset_map(text, doc.raw_plain).start(offset))


def forget_texts() -> None:
    """Empty the caches of this module: the aligned reviews and the offset maps of every text."""
    _align_cached.cache_clear()
    _offset_map.cache_clear()
