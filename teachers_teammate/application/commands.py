"""The teacher's writes: their transcription, their corrections, their marks.

Two stores, two owners.  The cache holds the machine's results and is written by the run; the
teacher's work holds what they changed and decided, and is written here — the window is its only
writer.  So an edit never overwrites a machine text: it stores the teacher's own, and every
reader merges the two (:func:`~teachers_teammate.application.merged_view.merged_view`).
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Sequence
from dataclasses import replace
import logging
from pathlib import Path

from ..cache_keys import correction_key, expected_hashes, with_task_text
from ..config import Config
from ..domain.context_budget import RunWindows
from ..domain.document_state import task_text
from ..domain.document_texts import (
    DocumentChange,
    DocumentTexts,
    check,
    drop_unbound_corrections,
    edit,
    fix_reading,
    forget_not_task,
    keep,
    look_at,
    proofread_as_student,
)
from ..domain.document_view import DocumentStateView
from ..domain.freshness import ExpectedHashes
from ..domain.key_facts import KeyFacts
from ..domain.stages import normalize_stage
from ..domain.task_text import locate
from ..domain.teacher_work import WorkTooNewError
from ..domain.text import Text
from ..messages import Message, kind_of, log_failure, message_of
from ..run_rules import resolve_run_windows
from .merged_view import reconciled_view
from .ports import DocumentStore

_logger = logging.getLogger(__name__)


class WorkNotSavedError(Exception):
    """The teacher's work could not be stored, so what they just did is not kept.

    *too_new* says why: the file was written by a newer version of the app, which this one
    leaves alone; otherwise the file could not be read or written.
    """

    def __init__(self, name: str, *, too_new: bool) -> None:
        super().__init__(name)
        self.name = name
        self.too_new = too_new


class DocumentCommands:
    """The write operations of the window: the teacher's work, and the cache's stages."""

    def __init__(
        self,
        *,
        windows_for: Callable[[Config], RunWindows] | None = None,
        documents_for: Callable[[Config], DocumentStore],
        facts: KeyFacts,
    ) -> None:
        #: The context windows a run with a config uses on this computer, so a hash written
        #: here matches the one the run writes.  Without it only the settings are known.
        self._windows_for = windows_for or (lambda config: resolve_run_windows(config, None))
        #: What this computer adds to the cache keys it writes.
        self._facts = facts
        #: The one door to a document's texts and to the teacher's work: every change goes here.
        self._documents_for = documents_for

    # ── The teacher's texts and decisions ─────────────────────────────────

    def edit_transcription(
        self, config: Config, *, source: Path, text: str
    ) -> DocumentStateView | None:
        """Store *text* as the teacher's transcription of *source*.

        The text is one value in the document's notation, so a Markdown document's marks are
        read, not taken as characters.  A proofreading is made from the transcription.  A fix
        that touches no word the proofreading changed is carried over to it
        (:func:`~teachers_teammate.domain.document_texts.fix_reading`), and the proofreading,
        the review and the teacher's decisions stay; any other fix resets the correction stage,
        because the answer no longer applies to the text the document has.  The store writes the
        work first: if that fails nothing is reset, and if the reset fails the stored proofreading
        is still not taken for current (it was made from another text).

        Returns:
            The document as it is now, or ``None`` when it has no state.

        Raises:
            WorkNotSavedError: the work could not be stored.
        """
        documents = self._documents_for(config)
        stored = documents.load(source, results_only=True)
        if stored is None or stored.state is None:
            return None
        changed = self._change(
            documents,
            source,
            lambda texts: fix_reading(texts, Text.parse(text, texts.format)),
        )
        if changed is None:
            return None
        view = self._view(config, source)
        return None if view is None else replace(view, reading_fix=changed.reading_fix)

    def edit_corrected(
        self, config: Config, *, source: Path, text: str
    ) -> DocumentStateView | None:
        """Store *text* as the teacher's corrections of *source*.

        The corrections are bound to the stored answer, so a document without one has nothing
        to bind to and the edit is refused.

        Returns:
            The document as it is now, or ``None`` when it has no state or nothing to bind to.

        Raises:
            WorkNotSavedError: the work could not be stored.
        """
        documents = self._documents_for(config)
        changed = self._change(documents, source, lambda texts: edit(texts, text))
        # ``edit`` leaves the texts as they are when there is no answer to bind to, so the event
        # itself says whether the edit was refused.  One read: the one the store's lock holds.
        if changed is None or not changed.texts.proofreading_id:
            return None
        return self._view(config, source)

    def set_checked(
        self, config: Config, *, source: Path, checked: bool
    ) -> DocumentStateView | None:
        """Mark *source* as checked, or take the mark back.

        *Checked* marks what the document has now: with a proofreading it is the corrections
        that are checked, without one the transcription — which is then stored as a copy, so
        the check names the exact text it was given.

        Returns:
            The document as it is now, or ``None`` when it has no state.

        Raises:
            WorkNotSavedError: the work could not be stored.
        """
        documents = self._documents_for(config)
        stored = documents.load(source, results_only=True)
        if stored is None or stored.state is None:
            return None
        changed = self._change(documents, source, lambda texts: check(texts, checked))
        if changed is None:
            return None
        return self._view(config, source)

    def proofread_task_text_again(self, config: Config, *, source: Path) -> bool:
        """Proofread the printed text of *source* after all, as the teacher's work.

        Every line the marks cover in the current transcription becomes a "not task" entry, so
        the next proofreading sends it like the rest of the text.  The marks stay: the teacher's
        entry is what wins over them, and the document's proofreading key follows the located
        passages, so a run sees the document as out of date until it proofreads it again.

        Returns:
            Whether anything was added.

        Raises:
            WorkNotSavedError: the work could not be stored.
        """
        documents = self._documents_for(config)
        stored = documents.load(source, results_only=True)
        if stored is None or stored.state is None or not stored.state.task_marks:
            return False
        marks = stored.state.task_marks
        added: list[str] = []

        def change(texts: DocumentTexts) -> DocumentTexts:
            plain = texts.transcription.plain
            not_task = texts.work_or_raise().not_task
            added[:] = [
                line
                for segment in locate(plain, marks, not_task)
                if segment.kind == "task"
                for line in plain[segment.start : segment.end].splitlines()
                if line.strip() and line not in not_task
            ]
            return proofread_as_student(texts, added)

        self._change(documents, source, change)
        return bool(added)

    def leave_task_text_alone(self, config: Config, *, source: Path) -> bool:
        """Take back the teacher's "not task" entries of *source*: its marks hold again.

        The undo of :meth:`proofread_task_text_again`.  The proofreading key follows the marks
        again, so a run sees the document as out of date until it proofreads it.

        Returns:
            Whether there was an entry to take back.

        Raises:
            WorkNotSavedError: the work could not be stored.
        """
        had: list[bool] = []

        def change(texts: DocumentTexts) -> DocumentTexts:
            had.append(bool(texts.work_or_raise().not_task))
            return forget_not_task(texts)

        documents = self._documents_for(config)
        if documents.load(source) is None:
            return False
        self._change(documents, source, change)
        return any(had)

    def mark_looked_at(self, config: Config, *, source: Path, keys: Collection[str]) -> None:
        """Record that the teacher looked at the items *keys* of *source*.

        Stored at once (a few KB, written atomically) and never undone.  Looking at an item is
        not work a run has to keep, so it does not make the answer one to keep.  A failure is
        logged and not reported: nothing the teacher did is lost, the item is just not counted.
        """
        documents = self._documents_for(config)
        try:
            # ``look_at`` leaves a document without an answer alone, so no read makes the
            # decision beforehand: the store decides under its lock and writes no unchanged work.
            self._change(documents, source, lambda texts: look_at(texts, keys))
        except WorkNotSavedError:
            pass  # already logged

    def keep_teacher_work(self, config: Config, *, files: Collection[Path]) -> None:
        """Record that the teacher keeps their corrections over the settings of this run.

        The answer is stamped with the correction hash it was kept over, so the same settings
        never ask again.  A document whose work could not be stored is asked about again.
        """
        settings_key = correction_key(config, self._windows_for(config), self._facts)
        documents = self._documents_for(config)
        for file in files:
            stored = documents.load(file, results_only=True)
            if stored is None or stored.state is None or stored.work is None:
                continue
            marks = stored.state.task_marks
            try:
                self._change(
                    documents,
                    file,
                    lambda texts, marks=marks: keep(
                        texts,
                        # The key the queue compares with: its own task text included.
                        with_task_text(config, settings_key, task_text(texts, marks)),
                    ),
                )
            except WorkNotSavedError:
                pass  # already logged

    def drop_unbound_corrections(self, config: Config, *, files: Collection[Path]) -> None:
        """Drop the corrections of *files* that belong to no stored proofreading.

        The teacher was told that a new proofreading will not contain them and went on, so they
        are not something to ask about again.  A part that does apply is left alone.
        """
        documents = self._documents_for(config)
        for file in files:
            try:
                self._change(documents, file, drop_unbound_corrections)
            except WorkNotSavedError:
                pass  # already logged

    # ── The cache's stages ────────────────────────────────────────────────

    def invalidate_from_stage(
        self,
        config: Config,
        *,
        files: Sequence[Path],
        stage: str,
    ) -> tuple[tuple[str, Message | None], ...]:
        """Invalidate the state of *files* from *stage* onwards; return what could not be reset.

        The caller names the files: the run that follows processes exactly these, so the
        invalidation cannot reach a document the teacher did not pick.  Each failure is
        ``(file name, why)``, and ``why`` is ``None`` when the teacher's own changes could not
        be dropped: the wording of that is
        :func:`~teachers_teammate.texts.dialogs.cache_invalidation_failed`.
        """
        name = normalize_stage(stage)
        documents = self._documents_for(config)
        failures: list[tuple[str, Message | None]] = []
        for file in files:
            try:
                if not documents.forget_from_stage(file, name):
                    failures.append((file.name, None))
            except OSError as exc:
                log_failure(_logger, f"Resetting the cache of {file.name}", exc)
                failures.append((file.name, message_of(exc)))
        return tuple(failures)

    # ── Private helpers ───────────────────────────────────────────────────

    def _change(
        self,
        documents: DocumentStore,
        source: Path,
        change: Callable[[DocumentTexts], DocumentTexts | DocumentChange],
    ) -> DocumentChange | None:
        """Run one event of ``domain/document_texts`` on *source* and store what it changes.

        Raises:
            WorkNotSavedError: the work could not be stored (logged here).
        """
        try:
            return documents.change(source, change)
        except WorkTooNewError as exc:
            _logger.warning(
                "Could not save the teacher's work for %s: %s", source.name, kind_of(exc)
            )
            raise WorkNotSavedError(source.name, too_new=True) from exc
        except OSError as exc:
            _logger.warning(
                "Could not save the teacher's work for %s: %s", source.name, kind_of(exc)
            )
            raise WorkNotSavedError(source.name, too_new=False) from exc

    def _view(self, config: Config, source: Path) -> DocumentStateView | None:
        """Return *source* as it is after an event, with the stages a run would find stale.

        Both stores are read again: a carried answer rewrites the record, and one that could not
        be stored is not there, so the view is of what the store holds now and not of what the
        event decided.
        """
        stored = self._documents_for(config).load(source, results_only=True)
        if stored is None or stored.state is None or stored.texts is None:
            return None
        texts = stored.texts
        expected = self._expected(config, source, task_text(texts, stored.state.task_marks))
        return reconciled_view(source, stored.state, texts, expected)

    def _expected(self, config: Config, source: Path, task_text: Sequence[str]) -> ExpectedHashes:
        """Return the stage hashes the settings of *config* ask for, for *source*.

        *task_text* is what the document's marks cover in its current transcription
        (:func:`~teachers_teammate.domain.document_state.task_text`): the part of its
        proofreading key that belongs to it alone.
        """
        return expected_hashes(
            config, source, self._windows_for(config), self._facts, task_text=task_text
        )
