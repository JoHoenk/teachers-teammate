"""The record of one document's results, and what a reset of a stage clears.

A stored result is described by the settings it was made under (a stage's config hash) and by
the texts it produced.  This module is that record as a value, plus the field table that says
which fields belong to which stage — the rule behind "a reset from the OCR stage onward clears
the reading, the proofreading and the review".

Pure: no I/O.  ``state_repository`` turns a record into JSON and back.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

from ..messages import Message
from .data_location import SentRecord
from .document_texts import DocumentTexts, document_texts
from .formatted_text import TextFormat, normalize_text_format
from .page_layout import LAYOUT_VERSION, ScanBox, layout_from
from .proofreading.review import CorrectionReview
from .stages import Stage, normalize_stage
from .task_text import passage_parts
from .teacher_work import TeacherWork, text_identity
from .text import Text


@dataclass(frozen=True)
class OcrResult:
    """What a reading of one document is stored as: its text, its notation and its places."""

    source_hash: str
    reading: str
    preview_img: str
    source_image: str
    ocr_config_hash: str
    preview_config_hash: str
    text_format: str
    layout: tuple[ScanBox, ...] = ()
    """Where the lines of the reading stand in it; empty when none could be placed."""


@dataclass(frozen=True)
class PreviewRecord:
    """Where the pages of one document's preview are, and under which recipe they were made."""

    preview_img: str
    """The prepared page the window shows: the first of *page_images*."""
    source_image: str
    """The page as it was scanned and prepared; empty when nothing changed it."""
    preview_config_hash: str
    """The settings the image preparation ran under."""
    preprocess_steps: Sequence[str] | None = None
    """The steps applied to the first page; ``None`` when unknown, ``()`` when none."""
    page_images: Sequence[str] = ()
    """Every prepared page, in page order; empty keeps *preview_img* as the one page."""
    original_images: Sequence[str] = ()
    """Every page as it was scanned, in page order; empty when preparation changed nothing."""


@dataclass(frozen=True)
class CorrectionRecord:
    """What one proofreading of a document is stored as: its text, its review, how it was sent."""

    answer_text: str
    """The corrected text; empty means the proofreading is not done."""
    correction_config_hash: str
    """The settings the proofreading ran under."""
    answer_review: dict | None = None
    """The review of a structured answer (``CorrectionReview.to_dict``), or ``None``."""
    answer_warnings: tuple[Message, ...] = ()
    """Why the review is missing or incomplete; empty when there is nothing to say."""
    sent_text: str = ""
    """The text the proofreading was made from, with its placeholder map, when names were
    hidden (``""`` when the text that was sent is the reading itself)."""
    sent_map: dict[str, str] | None = None
    sent: SentRecord | None = None
    """How it was sent: the model, whether it left this computer, and when."""
    source_hash: str = ""
    """The ``text_identity`` of the transcription it was made from."""


def document_texts_of(
    state: DocumentState,
    work: TeacherWork | None,
    text_of: Callable[[str, TextFormat], Text],
) -> DocumentTexts:
    """Return the texts *state* and *work* make together: the one merge point of every reader.

    The cache's reading and answer, put under the teacher's work
    (``domain.document_texts.document_texts``): their transcription where they fixed one, and the
    answer only while it was made from that transcription.  *text_of* is the reader's parser for
    a stored text (:func:`~teachers_teammate.domain.text.text_of`), handed in by the caller.
    """
    return document_texts(
        reading=state.reading,
        text_format=normalize_text_format(state.text_format),
        text_of=text_of,
        answer_text=state.answer_text,
        answer_review=state.answer_review,
        answer_source=state.answer_source_hash,
        work=work,
    )


def stored_layout(state: DocumentState) -> tuple[ScanBox, ...]:
    """Return the places of *state*'s reading, or none when they are stale or of another version.

    A layout belongs to the reading it was made from: the text it was aligned with, and the
    version of the placing.  Places are made only while a page is read: a reading without them
    gets them when it is read again.
    """
    if state.layout_version != LAYOUT_VERSION or not state.reading_layout:
        return ()
    if state.layout_source != text_identity(state.reading):
        return ()
    return layout_from(state.reading_layout)


@dataclass(frozen=True)
class DocumentState:
    """Versioned processing state record for one source document."""

    schema_version: int
    source_path: str
    source_hash: str
    source_image: str = ""
    reading: str = ""
    """The document's first text: what the reader read, cleaned and parsed."""
    answer_text: str = ""
    """The corrected text of the stored answer; empty without a proofreading."""
    # Explanations and unclear expressions of the proofreading (``CorrectionReview.to_dict``);
    # empty/None when the file was corrected without a review (corrections-only mode).  The
    # offsets are in the plain text of ``reading``, crossed-out words included.
    answer_review: dict | None = None
    # Why ``answer_review`` is missing or incomplete (e.g. the fallback to corrections only,
    # or suggestions that could not be placed); replayed when the cached correction is reused.
    answer_warnings: tuple[Message, ...] = ()
    # The text the stored proofreading was made from, with its placeholder map, and how it was
    # sent (``SentRecord.to_dict()``).  Only when names were hidden: with hiding off the text
    # that was sent is ``reading`` itself, and an edit of ``reading`` clears the result, so
    # the two cannot drift apart.  Stored with the result and never overwritten while it
    # exists, so the window can show what really went out after the settings changed.
    sent_text: str = ""
    sent_map: dict[str, str] | None = None
    sent: dict | None = None
    evaluation_text: str = ""
    # What the content review's run reported, replayed when the cached review is reused.
    evaluation_warnings: tuple[Message, ...] = ()
    # How the stored content review was sent (``SentRecord.to_dict()``).  Its text is not
    # stored: the content review is being redesigned, and what it sends is stored with that.
    evaluation_sent: dict | None = None
    # Notation of ``reading`` and ``answer_text`` (the corrector answers in the notation
    # it was given): "plain" (verbatim) or "markdown".  ``StateRepository.load`` gives a record
    # written before this field existed plain, or drops it when its text is raw markup.
    text_format: str = field(kw_only=True)
    # The lines of the reading, each with its range in the plain text of ``reading``
    # (``ScanBox.to_dict``): what the Check tab marks on the page.  Made while the pages are read,
    # never afterwards.
    reading_layout: list[dict] = field(default_factory=list)
    # The version the places were made with, and the identity of the ``reading`` they were made
    # from.  A layout of another version, or of a text the document no longer has, is stale.
    layout_version: int = 0
    layout_source: str = ""
    # The passages of the document that are printed text, not the student's writing: what a
    # detection found, rebuilt by the next one.  The texts stay as they were read, so diffs,
    # metrics and exports do not change; the marks only decide what is not sent.  The teacher's
    # "not task" entries over them are their work (``TeacherWork.not_task``).
    task_passages: list[str] = field(default_factory=list)
    ocr_done: bool = False
    correction_done: bool = False
    evaluation_done: bool = False
    ocr_config_hash: str = ""
    correction_config_hash: str = ""
    # ``text_identity`` of the transcription the stored proofreading was made from.  A stored
    # proofreading is stale when that differs from the current transcription, whatever the
    # settings: it guards against a store emptied on one side only (the teacher's transcription
    # gone while the cache still holds a proofreading made from it).  Empty means "made from
    # ``reading``", which is what state written before this field existed holds.
    answer_source_hash: str = ""
    eval_config_hash: str = ""
    preview_config_hash: str = ""
    # Every prepared page of the document, in page order.  The first entry is the preview the
    # window shows; a document read before the app kept more than one page has the one page it
    # had (``load`` folds an old ``preview_img`` into this list).
    page_images: list[str] = field(default_factory=list)
    # The page as it was scanned, for every prepared page, in the same order.  Empty when
    # preparation changed nothing.
    original_images: list[str] = field(default_factory=list)
    # Preprocessing steps applied to produce ``preview_img``.  ``None`` means unknown
    # (state written before this field existed); ``[]`` means none were applied.
    preprocess_steps: list[str] | None = None

    @property
    def task_marks(self) -> tuple[str, ...]:
        """Return the passages the document leaves alone; a stored row of another shape is none."""
        return tuple(row for row in self.task_passages if isinstance(row, str))

    @property
    def review(self) -> CorrectionReview | None:
        """Return the stored proofreading review, or ``None`` when there is none to show."""
        return CorrectionReview.from_dict(self.answer_review)

    @property
    def preview_img(self) -> str:
        """Return the prepared page the window shows: the first of :attr:`page_images`."""
        return self.page_images[0] if self.page_images else ""

    @property
    def original_img(self) -> str:
        """Return the scanned page next to the preview: the first of :attr:`original_images`."""
        return self.original_images[0] if self.original_images else ""

    @property
    def pages(self) -> tuple[str, ...]:
        """Return the stored pages in page order."""
        return tuple(self.page_images)

    @property
    def originals(self) -> tuple[str, ...]:
        """Return the stored original pages in page order."""
        return tuple(self.original_images)


@dataclass(frozen=True)
class StoredDocument:
    """One document as its two stores hold it: the cache's record, the work, and their texts.

    *state* is ``None`` for a document the cache holds no result for — the teacher typed its
    transcription before the pages were read — and *texts* is ``None`` with it, because the
    texts are what the record and the work make together (:func:`document_texts_of`).  *work*
    is ``None`` for a document nobody worked on.
    """

    state: DocumentState | None
    work: TeacherWork | None
    texts: DocumentTexts | None


@dataclass(frozen=True)
class ResetPolicy:
    """Describes which cached outputs should be cleared for a reset request."""

    clear_ocr: bool
    clear_correction: bool
    clear_evaluation: bool
    clear_preview_artifacts: bool


def reset_policy_from_stage(stage: str) -> ResetPolicy:
    """Return reset policy for stage invalidation beginning at *stage*."""
    stage_name = normalize_stage(stage)
    if stage_name is Stage.OCR:
        return ResetPolicy(
            clear_ocr=True,
            clear_correction=True,
            clear_evaluation=True,
            clear_preview_artifacts=True,
        )
    if stage_name is Stage.CORRECTION:
        return ResetPolicy(
            clear_ocr=False,
            clear_correction=True,
            clear_evaluation=True,
            clear_preview_artifacts=False,
        )
    return ResetPolicy(
        clear_ocr=False,
        clear_correction=False,
        clear_evaluation=True,
        clear_preview_artifacts=False,
    )


#: The fields that describe the preview artifact.  They are cleared together: a page image
#: without its steps, or the other way round, says nothing true.
_PREVIEW_FIELDS: Mapping[str, object] = {
    "page_images": [],
    "original_images": [],
    "source_image": "",
    "preprocess_steps": None,
    "preview_config_hash": "",
}

#: What a reset of each stage clears.  One entry per stage, so a field added to
#: ``DocumentState`` for a stage belongs here — ``tests/services/test_state_repository.py`` fails
#: on a stage field the table does not name.  ``[]`` stands for a new empty list, ``()`` for an
#: empty tuple; :func:`fresh` makes both.
_CLEARED: Mapping[Stage, Mapping[str, object]] = {
    Stage.OCR: {
        **_PREVIEW_FIELDS,
        "ocr_done": False,
        "ocr_config_hash": "",
        "reading": "",
        "text_format": "plain",
        "reading_layout": [],
        "layout_version": 0,
        "layout_source": "",
    },
    Stage.CORRECTION: {
        "correction_done": False,
        "correction_config_hash": "",
        "answer_source_hash": "",
        "answer_text": "",
        "answer_review": None,
        "answer_warnings": (),
        "sent_text": "",
        "sent_map": None,
        "sent": None,
    },
    Stage.EVALUATION: {
        "evaluation_done": False,
        "eval_config_hash": "",
        "evaluation_text": "",
        "evaluation_warnings": (),
        "evaluation_sent": None,
    },
}


def fresh(fields: Mapping[str, object]) -> dict[str, object]:
    """Return *fields* with a new copy of every sequence placeholder."""
    cleared: dict[str, object] = {}
    for name, value in fields.items():
        if isinstance(value, list):
            cleared[name] = list(value)
        elif isinstance(value, tuple):
            cleared[name] = tuple(value)
        else:
            cleared[name] = value
    return cleared


def cleared_fields(stage: Stage) -> dict[str, object]:
    """Return the fields a reset of *stage* clears, with fresh values."""
    return fresh(_CLEARED[stage])


def cleared_preview_fields() -> dict[str, object]:
    """Return the fields that describe the preview artifact, cleared."""
    return fresh(_PREVIEW_FIELDS)


def reset_fields(stage: Stage) -> dict[str, object]:
    """Return the fields a reset from *stage* onward clears, with fresh values."""
    policy = reset_policy_from_stage(stage)
    cleared: dict[str, object] = {}
    if policy.clear_ocr:
        cleared.update(cleared_fields(Stage.OCR))
    if policy.clear_correction:
        cleared.update(cleared_fields(Stage.CORRECTION))
    if policy.clear_evaluation:
        cleared.update(cleared_fields(Stage.EVALUATION))
    return cleared


def task_text(texts: DocumentTexts, marks: Sequence[str]) -> tuple[str, ...]:
    """Return what *marks* really cover in the transcription of *texts*.

    The document's part of its proofreading key: marking a passage, or taking it back,
    re-proofreads this document and no other.  The marks are looked for in the current
    transcription, the teacher's where they fixed it, because that is the text the proofreading
    cuts.  A mark the text no longer holds counts for nothing, and a "not task" entry of the
    teacher takes its line back out.
    """
    if not marks:
        return ()
    not_task = texts.work.not_task if texts.work is not None else ()
    return passage_parts(texts.transcription.plain, marks, not_task)


def task_text_of(
    state: DocumentState,
    work: TeacherWork | None,
    text_of: Callable[[str, TextFormat], Text],
) -> tuple[str, ...]:
    """Return :func:`task_text` of the texts *state* and *work* make."""
    return task_text(document_texts_of(state, work, text_of), state.task_marks)
