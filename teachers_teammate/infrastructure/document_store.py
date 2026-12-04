"""The one door to a document's stored texts: the cache's results and the teacher's work.

One essay is stored in two places, and for a reason: the cache can be rebuilt and holds what the
models produced, the work folder holds what the teacher cannot produce again.  This module is
where the two meet for a reader or a writer — a run holds both itself, in its
:class:`~teachers_teammate.application.run._freshness.CacheContext`, while the window
and the CLI come here.

Three calls: :meth:`FileDocumentStore.load` says what the two stores hold of a document,
:meth:`FileDocumentStore.change` runs one of the events of that module and writes both files it
changes, and :meth:`FileDocumentStore.forget_from_stage` drops what an explicit re-run of a stage
replaces on both sides.  A write runs under the record's lock and the work store's, on what both
hold, so a decision and the writes it decides on see one state; a reader never sees half a write.
The cache is written from the difference of the answer, so an event that only touches the
teacher's work leaves it alone.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
import logging
from pathlib import Path
from typing import TYPE_CHECKING

from ..domain.document_state import DocumentState, StoredDocument, document_texts_of
from ..domain.document_texts import (
    STAGES_WITH_WORK,
    DocumentChange,
    DocumentTexts,
    document_texts,
    forget_from_stage,
)
from ..domain.formatted_text import PLAIN
from ..domain.proofreading.carry import ReadingFix
from ..domain.stages import Stage, normalize_stage
from ..domain.teacher_work import TeacherWork, WorkTooNewError
from ..domain.text import text_of
from ..messages import kind_of
from .state_repository import compute_file_hash_cached

if TYPE_CHECKING:
    from ..application.ports import DocumentCache, WorkLookup

_logger = logging.getLogger(__name__)


class FileDocumentStore:
    """The texts of one document, over the cache state and the work file it is stored in."""

    def __init__(self, state_store: DocumentCache, work_store: WorkLookup) -> None:
        self._state_store = state_store
        self._work_store = work_store

    def load(self, source: Path, *, results_only: bool = False) -> StoredDocument | None:
        """Return what the two stores hold of *source*, or ``None`` when they hold nothing.

        A document the cache holds no result for is still one the teacher worked on: they typed
        its transcription before the pages were read, and the queue lists it for that.  Finding
        that work reads the whole file for its hash, so a reader that needs a result passes
        *results_only* and gets ``None`` for such a document.
        """
        state = self._state_store.load_valid(source)
        if state is None:
            return None if results_only else self._work_only(source)
        work = self._work_store.load(state.source_hash)
        return StoredDocument(state=state, work=work, texts=document_texts_of(state, work, text_of))

    def _work_only(self, source: Path) -> StoredDocument | None:
        """Return the work of a document the cache holds no result for, or ``None``."""
        try:
            work = self._work_store.load(compute_file_hash_cached(source))
        except OSError:
            _logger.debug("Cannot read %s: it has no work either", source.name)
            return None
        return None if work is None else StoredDocument(state=None, work=work, texts=None)

    def change(
        self, source: Path, change: Callable[[DocumentTexts], DocumentTexts | DocumentChange]
    ) -> DocumentChange | None:
        """Return what *change* left of *source*, and store the work and the cache it changed.

        *change* is one of the events of ``domain/document_texts``, run on the texts of the work
        the store holds under its lock.  The record is read and written under its own lock, so a
        run cannot store an answer between the decision and its writes.  The work is written
        first: if it cannot be written nothing else is, and the teacher's text is where it was.

        Raises:
            OSError: the work cannot be written; the caller tells the teacher.
            WorkTooNewError: the work file is of a newer version; it is left as it is.
        """
        with self._state_store.locked(source):
            state = self._state_store.load_valid(source)
            if state is not None:
                return self._change_with_result(source, state, change)
        return self._change_work_only(source, change)

    def _change_with_result(
        self,
        source: Path,
        state: DocumentState,
        change: Callable[[DocumentTexts], DocumentTexts | DocumentChange],
    ) -> DocumentChange:
        """Run *change* on a document the cache holds *state* for, and store what it changed."""
        before: list[DocumentTexts] = []
        left: list[DocumentChange] = []

        def store(work: TeacherWork) -> TeacherWork:
            texts = document_texts_of(state, work, text_of)
            before.append(texts)
            result = change(texts)
            left.append(result if isinstance(result, DocumentChange) else DocumentChange(result))
            return left[-1].texts.work_or_raise()

        self._work_store.update(state.source_hash, source.name, store)
        return self._write_cache(source, state, before[-1], left[-1])

    def forget_from_stage(self, source: Path, stage: Stage | str) -> bool:
        """Drop what an explicit re-run of *stage* takes, from the work and from the cache.

        The teacher confirmed losing their part of that stage, so it goes first and the cache
        after it: a reset that fails leaves the part gone, which is what the run then replaces.

        Args:
            source: The document the teacher picked.
            stage: The stage that is run again.

        Returns:
            ``False`` when the teacher's work could not be dropped; nothing was reset then, so
            the document stays as it was.

        Raises:
            OSError: the cache could not be reset; the caller tells the teacher.
        """
        name = normalize_stage(stage)
        if name not in STAGES_WITH_WORK:
            # Nothing of the teacher's work goes: their work file is not opened at all.
            self._state_store.invalidate_from_stage(source, name)
            return True
        try:
            changed = self.change(source, lambda texts: forget_from_stage(texts, name))
        except (WorkTooNewError, OSError) as exc:
            _logger.warning("Could not drop the work of %s: %s", source.name, kind_of(exc))
            return False
        if changed is not None:
            self._state_store.invalidate_from_stage(source, name)
        return True

    def _change_work_only(
        self, source: Path, change: Callable[[DocumentTexts], DocumentTexts | DocumentChange]
    ) -> DocumentChange | None:
        """Run *change* on the work of a document the cache holds no result for, and store it.

        Such a document has no texts: the teacher typed a transcription the pages were never
        read for.  An event that only changes their work runs, on an empty reading; nothing of
        the cache is written, because there is nothing there.

        Returns:
            What the event left, or ``None`` when the file cannot be read at all.
        """
        try:
            source_hash = compute_file_hash_cached(source)
        except OSError:
            _logger.debug("Cannot read %s: its work cannot be changed", source.name)
            return None
        left: list[DocumentChange] = []

        def store(work: TeacherWork) -> TeacherWork:
            texts = document_texts(reading="", text_format=PLAIN, text_of=text_of, work=work)
            result = change(texts)
            left.append(result if isinstance(result, DocumentChange) else DocumentChange(result))
            return left[-1].texts.work_or_raise()

        self._work_store.update(source_hash, source.name, store)
        return left[-1]

    def _write_cache(
        self,
        source: Path,
        state: DocumentState,
        before: DocumentTexts,
        change: DocumentChange,
    ) -> DocumentChange:
        """Store the answer *change* leaves where it was not, and say what stands afterwards.

        The cache is written from the difference of the answer: a carried one replaces the stored
        proofreading, and an answer this event took away (or a new transcription the stored one
        was not made from) resets the stage.  A failed write is logged here once and leaves the
        stored answer as it was; the outcome says ``NOT_CARRIED`` then, so the window does not
        name a proofreading the document has not.
        """
        answer = change.texts.answer
        if answer is None:
            if not state.correction_done or not _took_answer(before, change.texts):
                return change
            try:
                self._state_store.reset_correction(source, state)
            except OSError as exc:
                _logger.warning(
                    "Could not reset the proofreading of %s: %s", source.name, kind_of(exc)
                )
            # A run that answered the fixed text meanwhile keeps its answer: what it stands for
            # is not this fix's proofreading either way.
            return change
        if answer.identity == before.proofreading_id:
            return change
        review = None if answer.review is None else dict(answer.review)
        try:
            kept = self._state_store.carry_correction(
                source,
                state,
                corrected=answer.corrected,
                review=review,
                source_hash=answer.made_from,
            )
        except OSError as exc:
            _logger.warning("Could not carry the proofreading of %s: %s", source.name, kind_of(exc))
            return _not_carried(change)
        # A run answered the fixed text meanwhile: its answer is the one the document has.
        return change if kept is not None else _not_carried(change)


def _took_answer(before: DocumentTexts, after: DocumentTexts) -> bool:
    """Return whether the event from *before* to *after* is what leaves the document unanswered.

    An answer that was already stale stays in the cache for an event that only touches the
    teacher's decisions; a changed transcription resets it.
    """
    return before.answer is not None or after.transcription.source != before.transcription.source


def _not_carried(change: DocumentChange) -> DocumentChange:
    """Return *change* with its outcome saying that the proofreading it carried does not stand."""
    return replace(change, reading_fix=ReadingFix.NOT_CARRIED)
