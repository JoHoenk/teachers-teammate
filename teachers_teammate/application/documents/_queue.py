"""What the queue holds about one file, worked out from the store.

The queue is a view of the store, not a second copy of it: an entry says what the next run would
find (a stage done, stale or kept) and what the document has (text, a page, a review).  The
texts themselves are read through the service when an action needs them.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

from ...domain.data_location import SentStatus
from ...domain.document_view import DocumentStateView
from ...domain.formatted_text import PLAIN, TextFormat
from ...domain.proofreading.review import CorrectionReview
from ...messages import Message


class StageState(StrEnum):
    """What the queue says about one stage of one file."""

    NONE = "none"
    """Nothing is stored for this stage."""
    DONE = "done"
    """A result the current settings ask for."""
    STALE = "stale"
    """A result the current settings no longer ask for."""
    KEPT = "kept"
    """A result made with other settings, kept because the teacher worked on it."""


def source_id_of(file: Path) -> str:
    """Return the path the queue, the store and a run all key one document by.

    A document is its absolute path: two files of the same name in two folders are two documents,
    and a run started in one folder and the store that reads its results must agree on the key.
    """
    return str(file.resolve())


@dataclass(frozen=True)
class QueueEntry:
    """One file of the queue, as the store says it is now."""

    source_id: str
    name: str
    ocr: StageState = StageState.NONE
    correction: StageState = StageState.NONE
    evaluation: StageState = StageState.NONE
    has_text: bool = False
    """It has a transcription, so checking it and *What is sent* have something to show."""
    has_scan: bool = False
    """The document has a page image, so checking it has something to show without text."""
    unclear_count: int = 0
    """How many passages the proofreading's review marked as unclear."""
    sent: Mapping[str, SentStatus] = field(default_factory=dict)
    """How each stored result was sent, keyed by stage."""
    checked: str = ""
    """What the teacher checked: ``"checked"``, ``"text"`` or ``""``."""
    text_format: TextFormat = field(kw_only=True)
    """Notation of the stored texts."""
    review: CorrectionReview | None = None
    """Explanations and unclear expressions, ``None`` when the file has no review."""
    answer_warnings: tuple[Message, ...] = ()
    """Why the file has no (or only a partial) review; empty when there is nothing to say."""

    @classmethod
    def empty(cls, source: Path) -> QueueEntry:
        """Return the entry of a file the store knows nothing about."""
        return cls(source_id=source_id_of(source), name=source.name, text_format=PLAIN)

    @property
    def path(self) -> Path:
        """Where the file is; its source id is its resolved path."""
        return Path(self.source_id)

    @property
    def openable(self) -> bool:
        """Whether Check has something to show for this file."""
        return self.has_text or self.has_scan


def _stage_state(done: bool, stored: bool, *, kept: bool = False) -> StageState:
    """Return the state of one stage: done, kept, stale or nothing."""
    if done:
        return StageState.KEPT if kept else StageState.DONE
    return StageState.STALE if stored else StageState.NONE


@dataclass(frozen=True)
class StoredStages:
    """Which stages the store has a result for, whatever the current settings ask for."""

    ocr: bool = False
    correction: bool = False
    evaluation: bool = False


def queue_entry(view: DocumentStateView, stored: StoredStages) -> QueueEntry:
    """Return the queue entry of *view*: what the next run finds, and what is stored.

    *view* is the reconciled view (a stage whose settings changed is not done), *stored* says
    whether there was a result at all — that is what tells a stale result from one that was
    never made.
    """
    return QueueEntry(
        source_id=view.source_id,
        name=view.name,
        ocr=_stage_state(view.ocr_done, stored.ocr),
        correction=_stage_state(
            view.correction_done, stored.correction, kept=view.work.kept_over_settings
        ),
        evaluation=_stage_state(view.evaluation_done, stored.evaluation),
        has_text=bool(view.transcription.strip()),
        has_scan=bool(view.preview_img or view.original_img),
        unclear_count=view.answer_review.unclear_count if view.answer_review else 0,
        sent=view.sent,
        checked=view.work.checked_label,
        text_format="markdown" if view.text_format == "markdown" else "plain",
        review=view.answer_review,
        answer_warnings=view.answer_warnings,
    )
