"""What the app stored for earlier runs: how much it is, and deleting or expiring it.

The cache holds the recognised and proofread result of every document — a state record and its
page previews — in ``<storage root>/artifacts``, one folder per output folder, and the answers of
the model comparison in ``<storage root>/compare``, one folder per text.  It costs time to rebuild
and nothing else, so it is the one thing the app may throw away: the teacher can, and a retention
of ``results_keep_days`` does it at every start.

The teacher's own work is not the cache: it lives in the data root (``TeacherWorkStore``) and
goes only when the teacher asks for it by name.  The output files — Word documents, text files —
are never touched: they are in the teacher's own folder.

A run in progress is never cut short: both deletions refuse while one is going, because the run
is writing the very files they would remove.  Deleting empties the caches that hold the same
results in memory too — a stored text is the school's, and *Delete stored results* means it is
gone from this computer, not only from its disk.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import logging
import time
from typing import TypeVar

from ..domain.storage import StoredSummary
from ..exceptions import StorageResolutionError
from ..messages import kind_of
from .ports import ResultCache, RunActivity, StoredFiles, WorkLookup

__all__ = ["RunInProgressError", "StoredResults"]

_logger = logging.getLogger(__name__)

_SECONDS_PER_DAY = 86_400

_Answer = TypeVar("_Answer")


class RunInProgressError(Exception):
    """A run is going, so the stored results it is writing are left alone."""


class StoredResults:
    """The results kept for earlier runs: how much, removing them, and expiring them."""

    def __init__(
        self,
        *,
        activity: RunActivity,
        work_store: WorkLookup,
        cache: ResultCache,
        forget: Sequence[Callable[[], None]],
        compare: Callable[[], StoredFiles] | None = None,
        delete_other_work: Callable[[], None] | None = None,
    ) -> None:
        self._activity = activity
        #: The caches that hold the same results in memory, and how to empty them.  The
        #: composition root passes them: a deleted result is gone from the process too, not
        #: only from the disk.
        self._forget = tuple(forget)
        #: The teacher's own work, which only an explicit choice deletes.
        self._work_store = work_store
        #: The results of earlier runs.  It looks its folder up when it is asked, so a computer
        #: without a writable cache folder still starts the app.
        self._cache = cache
        #: The answers of the model comparison, or ``None`` when the app keeps none: a callable,
        #: for the same reason.
        self._compare_of = compare
        #: Deletes the teacher's own work that :attr:`_work_store` does not hold.
        self._delete_other_work = delete_other_work

    def summary(self) -> StoredSummary:
        """Return how much is stored: the documents, and the space they take.

        A compared proofreading is no document: its files count towards the space, and the window
        that holds one says how many there are.
        """
        parts = self._on_stored(lambda files: files.summary())
        return StoredSummary(
            documents=sum(part.documents for part in parts),
            bytes_taken=sum(part.bytes_taken for part in parts),
        )

    def delete(self, *, include_work: bool = False) -> None:
        """Delete everything kept for earlier runs; the output files and the sources stay.

        ``include_work`` also deletes the teacher's own corrections, marks, edited texts and
        verdicts on compared changes — the one thing that cannot be rebuilt, so it is a choice of
        its own.  The memory goes with the files, also when a file could not be removed: the
        teacher asked for the results to be gone, and a locked file does not make the texts
        theirs to keep.

        Raises:
            RunInProgressError: a run is going, so a second writer must not remove its files.
        """
        self._refuse_while_running()
        self._on_stored(lambda files: files.delete())
        if include_work:
            self._work_store.delete_all()
            self._delete_the_other_work()
        for forget in self._forget:
            forget()

    def expire(self, days: int) -> int:
        """Delete the results last written more than *days* days ago; return how many went.

        ``0`` or less keeps everything, which is what "keep" means in the settings.

        Raises:
            RunInProgressError: a run is going, so a second writer must not remove its files.
        """
        if days <= 0:
            return 0
        self._refuse_while_running()
        cutoff = time.time() - days * _SECONDS_PER_DAY
        return sum(self._on_stored(lambda files: files.expire(cutoff)))

    # ── internal ──────────────────────────────────────────────────────────────

    def _refuse_while_running(self) -> None:
        """Refuse while a run is going; it is writing the files this would delete."""
        if self._activity.busy():
            raise RunInProgressError

    def _on_stored(self, ask: Callable[[StoredFiles], _Answer]) -> list[_Answer]:
        """Return the answers of *ask* about the results and about the compared answers.

        One without a writable place for it holds nothing, so it has no answer.
        """
        answers: list[_Answer] = []
        for what, files_of in (("stored", lambda: self._cache), ("compared", self._compare_of)):
            if files_of is None:
                continue
            try:
                answers.append(ask(files_of()))
            except StorageResolutionError as exc:
                _logger.warning("No folder for %s results: %s", what, kind_of(exc))
        return answers

    def _delete_the_other_work(self) -> None:
        """Delete the work beside the store; without a folder for it there is none."""
        if self._delete_other_work is None:
            return
        try:
            self._delete_other_work()
        except StorageResolutionError as exc:
            _logger.warning("No folder for the teacher's work: %s", kind_of(exc))
