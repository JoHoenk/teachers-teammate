"""The read-only view of a stored document, as the window and the CLI read it.

The store holds the machine's results; this is what a reader is given: the texts, the review,
the pages, and how each stored result was sent.  A view built here from the store has an empty
``work``; whoever has the teacher's work fills it in.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from ..messages import Message
from .data_location import SentRecord, SentStatus
from .document_state import DocumentState, stored_layout
from .page_layout import ScanBox
from .proofreading.carry import ReadingFix
from .proofreading.review import CorrectionReview
from .stages import Stage
from .teacher_work import WorkStatus


@dataclass(frozen=True)
class DocumentStateView:
    """Read-only UI view of a valid document state record."""

    source_id: str
    name: str
    preview_img: str
    transcription: str
    corrected: str
    evaluation_text: str
    ocr_done: bool
    correction_done: bool
    evaluation_done: bool
    original_img: str = ""
    preprocess_steps: tuple[str, ...] | None = None
    text_format: str = field(kw_only=True)
    """Notation of ``transcription`` and ``corrected`` (the corrector answers in the
    notation it was given)."""
    answer_text: str = ""
    """The machine's own proofread text, before the teacher changed anything.

    Equals :attr:`corrected` when the teacher changed nothing, and is empty for a view
    built by hand that does not say.  It is what tells a change the model made without an
    explanation from one the teacher made."""

    reading: str = ""
    """The reading: the text as recognition read it, before the teacher's fix.

    Equals :attr:`transcription` when they changed nothing, and is empty for a view built by hand
    that does not say.  :attr:`reading_layout`'s places are offsets in this text."""

    reading_format: str = ""
    """The format of :attr:`reading`; empty for a view built by hand that does not say."""

    reading_layout: tuple[ScanBox, ...] = ()
    """Where the lines of the scan stand in the reading, with their boxes and confidence.

    Empty when the reader had no layout to give, its models were not there, or the places are
    stale — the scan then marks nothing."""

    answer_review: CorrectionReview | None = None
    """Explanations and unclear expressions; ``None`` when the file has no review."""
    answer_warnings: tuple[Message, ...] = ()
    """Why the file has no (or only a partial) review; empty when there is nothing to say."""
    task_marks: tuple[str, ...] = ()
    """The passages of the document that are printed text, not the student's writing.

    What a run leaves out of the proofreading; the window shows them in grey and the comparison
    proofreads the same stretches a run would."""
    not_task: tuple[str, ...] = ()
    """The lines the teacher proofreads after all, although a mark covers them: their work, so a
    view built straight from the cache has none."""
    sent: dict[str, SentStatus] = field(default_factory=dict)
    """How each stored result was sent, keyed by stage (``correction``, ``evaluation``).

    Empty for a record written before the app kept this, and for a file with no result."""

    sent_text: str = ""
    """The text the stored proofreading was sent as, in the notation of the document.

    Empty when names were not hidden (the transcription went as written) and for a result an
    older version stored; :attr:`sent` tells names hidden from names as written."""

    sent_map: dict[str, str] = field(default_factory=dict)
    """The placeholder map of :attr:`sent_text`: placeholder → the original the model found."""

    page_images: tuple[str, ...] = ()
    """Every prepared page in page order (the first is ``preview_img``); one page when the
    document was recognized before the app kept all of them."""

    original_images: tuple[str, ...] = ()
    """The page as it was scanned, in the same order (the first is ``original_img``); one page
    when the document was recognized before the app kept all of them, and empty when
    preparation changed nothing."""

    work: WorkStatus = field(default_factory=WorkStatus)
    """What the teacher changed and decided about this document.

    Empty in a view built straight from the store; whoever has the teacher's work fills it in."""

    correction_config_hash: str = ""
    """The proofreading key the stored answer was made with; empty when there is no answer.

    What the comparison reads: a model whose key is this one has already answered this document,
    so trying it costs no request."""

    reading_fix: ReadingFix = ReadingFix.NONE
    """What the fix of the reading that this view is the result of did to the proofreading;
    ``NONE`` for a view of anything else."""


def to_view(input_file: Path, state: DocumentState, *, source_id: str) -> DocumentStateView:
    """Map a validated state object to a read-only UI view.

    *source_id* is the resolved path of *input_file*: the caller asks the file system.
    """
    return DocumentStateView(
        source_id=source_id,
        name=input_file.name,
        preview_img=state.preview_img,
        transcription=state.reading,
        reading=state.reading,
        reading_format=state.text_format,
        reading_layout=stored_layout(state),
        corrected=state.answer_text,
        evaluation_text=state.evaluation_text,
        ocr_done=state.ocr_done,
        correction_done=state.correction_done,
        evaluation_done=state.evaluation_done,
        original_img=state.original_img,
        preprocess_steps=(
            None if state.preprocess_steps is None else tuple(state.preprocess_steps)
        ),
        text_format=state.text_format,
        answer_text=state.answer_text,
        answer_review=state.review,
        answer_warnings=state.answer_warnings,
        sent=sent_statuses(state),
        sent_text=state.sent_text,
        sent_map=dict(state.sent_map or {}),
        page_images=state.pages,
        original_images=state.originals,
        correction_config_hash=state.correction_config_hash,
        task_marks=state.task_marks,
    )


def sent_statuses(state: DocumentState) -> dict[str, SentStatus]:
    """Return how each stored result of *state* was sent, keyed by stage name.

    A stage that is not done has no stored result, so it has no line — also when the caller
    marked it stale on top of a loaded state (``reconciled_view``).

    The comparison with the current privacy settings is not made here: this module does not
    know the settings.  The service adds it.
    """
    statuses: dict[str, SentStatus] = {}
    for stage, done, raw in (
        (Stage.CORRECTION, state.correction_done, state.sent),
        (Stage.EVALUATION, state.evaluation_done, state.evaluation_sent),
    ):
        if not done:
            continue
        record = SentRecord.from_dict(raw)
        if record is not None:
            statuses[stage] = SentStatus(record)
    return statuses
