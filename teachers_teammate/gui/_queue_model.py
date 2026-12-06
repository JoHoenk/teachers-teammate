"""The queue behind the results table: its files, and what the run is doing with each.

The store says what each file is (:class:`~..application.documents.QueueEntry`); the run says what
it is doing with it right now (:class:`LiveState`).  Both live here, apart from the table, so the
queue's rules can be read and tested without a widget.  The table draws what this holds: it is
told :meth:`QueueModel.shown_by` and redraws what changed.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from pathlib import Path

from ..application.documents import QueueEntry, StageState
from ..domain.formatted_text import PLAIN
from ..domain.run_summary import FileOutcome, FileStatus
from ..domain.stages import Stage
from ..messages import render_all
from ..texts.run import stopped_message
from ._types import StageStatus


def warning_text(outcome: FileOutcome) -> str:
    """Return what a row says about *outcome*: why it failed, or the remarks about it."""
    if outcome.status is FileStatus.SAVED:
        return render_all(outcome.warnings)
    if outcome.status is FileStatus.STOPPED:
        return stopped_message(outcome.stopped_stage)
    return "" if outcome.error is None else str(outcome.error)


@dataclass(frozen=True)
class LiveState:
    """What the run is doing with one file, drawn on top of what the store says.

    The store's answer is the row; this is the run's, and it is replaced whenever the file
    starts again or its result arrives.
    """

    stage: str = ""
    """The stage that is running, or ``""`` while none is."""
    finished: bool = False
    """The run finished this file: its results are the run's, not an older cache's."""
    failed: bool = False
    skipped: bool = False
    stopped: bool = False
    stopped_stage: str = ""
    warning: str = ""
    duration_s: float | None = None


def _nothing(_source_ids: frozenset[str] | None) -> None:
    """Redraw nothing: the queue has no table to show it yet."""


class QueueModel:
    """The files of a run, in the order the teacher put them.

    Every rule of the queue is here — which files a run takes, which of them Check can open, what
    a stop or a skip does to a row — and none of them needs a widget.
    """

    def __init__(self) -> None:
        self._rows: dict[str, QueueEntry] = {}
        """What the store says about each file, keyed by source id, in queue order."""
        self._live: dict[str, LiveState] = {}
        """What the run is doing with each file, on top of its row."""
        self._skipped: dict[str, str] = {}
        """Files a run will leave out because text recognition is off, and why."""
        self._redraw: Callable[[frozenset[str] | None], None] = _nothing
        self._everything_changed = False
        self._changed_ids: set[str] = set()
        self._drawing = False

    def shown_by(self, redraw: Callable[[frozenset[str] | None], None]) -> None:
        """Show this queue through *redraw*, which is called whenever it changes.

        It is given the files whose rows changed, or ``None`` when the rows themselves did: a
        file came or went, or the order changed.  The queue is drawn once at once.
        """
        self._redraw = redraw
        redraw(None)

    def redraw(self) -> None:
        """Draw every row again, for a change the queue does not know of (the cell tooltips)."""
        self._changed()

    # ── The store's answer ────────────────────────────────────────────────

    def set_queue(self, rows: Sequence[QueueEntry]) -> None:
        """Take *rows*: one row per file, as the store says it is.

        What the run did with a file survives the refresh: only the store's answer is new.
        """
        self._rows = {row.source_id: row for row in rows}
        self._live = {sid: live for sid, live in self._live.items() if sid in self._rows}
        self._skipped = {sid: why for sid, why in self._skipped.items() if sid in self._rows}
        self._changed()

    def update_row(self, row: QueueEntry) -> None:
        """Replace what the store says about one file, keeping what the run did with it."""
        queued = row.source_id in self._rows
        self._rows[row.source_id] = row
        self._changed({row.source_id} if queued else None)

    def row_for(self, source_id: str) -> QueueEntry | None:
        """Return what the store says about *source_id*, or ``None`` when it is not queued."""
        return self._rows.get(source_id)

    def has_text(self, source_id: str) -> bool:
        """Whether *source_id* has a transcription to show or to send."""
        row = self._rows.get(source_id)
        return bool(row is not None and row.has_text)

    # ── What the run is doing ─────────────────────────────────────────────

    def live_for(self, source_id: str) -> LiveState:
        """Return what the run is doing with *source_id*; the empty state when nothing is."""
        return self._live.get(source_id, LiveState())

    def skipped_reason(self, source_id: str) -> str:
        """Return why a run leaves *source_id* out because text recognition is off."""
        return self._skipped.get(source_id, "")

    def mark_stage_running(self, source_id: str, stage: str) -> None:
        """Show *stage* of *source_id* as running, on top of what the store says; ``""`` none."""
        if source_id not in self._rows:
            return
        self._live[source_id] = LiveState(stage=stage)
        self._changed({source_id})

    def mark_processing(self, source_id: str) -> None:
        """Mark the recognition stage as running for the given file."""
        self.mark_stage_running(source_id, Stage.OCR)

    def add_result(self, outcome: FileOutcome, total_s: float) -> None:
        """Show how the run ended for one file, on top of what the store says.

        The stored row is refreshed separately (:meth:`update_row`), so the cells come from
        the same place as on start-up; this only says what the run itself did.  *total_s* is how
        long the file took, which the row shows beside it.
        """
        source_id = outcome.source_id
        queued = source_id in self._rows
        if not queued:
            self._rows[source_id] = QueueEntry(
                source_id=source_id, name=outcome.name, text_format=PLAIN
            )
        if outcome.status is FileStatus.SKIPPED:
            # The readiness check owns the reason; an outcome without a remark keeps it.
            self._skipped[source_id] = warning_text(outcome) or self._skipped.get(source_id, "")
        self._live[source_id] = LiveState(
            stage=self.live_for(source_id).stage,
            finished=True,
            failed=outcome.status is FileStatus.FAILED,
            skipped=outcome.status is FileStatus.SKIPPED,
            stopped=outcome.status is FileStatus.STOPPED,
            stopped_stage=outcome.stopped_stage,
            warning=warning_text(outcome),
            duration_s=None
            if outcome.status in (FileStatus.SKIPPED, FileStatus.STOPPED)
            else total_s,
        )
        self._changed({source_id} if queued else None)

    def set_skipped_sources(self, source_ids: Collection[str], reason: str = "") -> None:
        """Say which queued files a run will leave out because text recognition is off.

        A row in *source_ids* that has not started shows "skipped" in the recognition cell (with
        *reason* as its tooltip); a row that was marked before and is no longer in *source_ids*
        goes back to what the store says.  Idempotent: the readiness check calls it after every
        answer.
        """
        wanted = dict.fromkeys(source_ids, reason)
        if wanted == self._skipped:
            return
        changed = {
            source_id
            for source_id in wanted.keys() | self._skipped.keys()
            if wanted.get(source_id) != self._skipped.get(source_id)
        }
        self._skipped = wanted
        self._changed(changed)

    def clear(self) -> None:
        """Forget every file and everything the run did with them."""
        self._rows.clear()
        self._live.clear()
        self._skipped.clear()
        self._changed()

    # ── Reading the queue ─────────────────────────────────────────────────

    def queued_source_ids(self) -> list[str]:
        """Return all queued source IDs in queue order."""
        return list(self._rows)

    def files(self, ids: list[str] | None = None) -> list[Path]:
        """Return the queued files in queue order, restricted to *ids* when given."""
        wanted = None if ids is None else set(ids)
        return [
            row.path
            for source_id, row in self._rows.items()
            if wanted is None or source_id in wanted
        ]

    def recognised_files(self) -> set[Path]:
        """Return the queued files whose text is stored, so a run does not read them again."""
        return {row.path for row in self._rows.values() if row.ocr is StageState.DONE}

    def has_result(self, source_id: str) -> bool:
        """Whether *source_id* has something to show: text that was read or a page."""
        row = self._rows.get(source_id)
        return bool(row is not None and row.openable)

    def checkable_source_ids(self) -> list[str]:
        """Return the documents that can be opened in the Check tab, in queue order.

        A row without a result (waiting, failed, skipped, running) does not open: there would
        be nothing to check.
        """
        return [source_id for source_id in self._rows if self.has_result(source_id)]

    def checked_source_ids(self) -> list[str]:
        """Return the documents marked as checked, in queue order."""
        return [source_id for source_id, row in self._rows.items() if row.checked]

    def stage_statuses(self, source_id: str) -> tuple[StageStatus, StageStatus, StageStatus]:
        """Return (recognition, proofreading, review) as the row shows them for *source_id*."""
        row = self._rows.get(source_id)
        if row is None:
            return StageStatus.PENDING, StageStatus.PENDING, StageStatus.PENDING
        live = self.live_for(source_id)
        return (
            self._status(row.ocr, live, Stage.OCR, source_id),
            self._status(row.correction, live, Stage.CORRECTION, source_id),
            self._status(row.evaluation, live, Stage.EVALUATION, source_id),
        )

    def _status(
        self, state: StageState, live: LiveState, stage: str, source_id: str
    ) -> StageStatus:
        """Return how the cell of *stage* is showing right now, as the table draws it."""
        if stage == Stage.OCR and (live.skipped or source_id in self._skipped):
            return StageStatus.SKIPPED
        if live.stage == stage and not live.finished:
            return StageStatus.RUNNING
        if live.failed and live.stage == stage:
            return StageStatus.ERROR
        if live.stopped and is_cut_short(live, stage):
            return StageStatus.STOPPED
        if state in (StageState.DONE, StageState.KEPT):
            return StageStatus.DONE
        return StageStatus.PENDING

    def _changed(self, source_ids: Collection[str] | None = None) -> None:
        """Tell the table which rows are out of date; ``None`` means the rows themselves.

        A change made while the table is drawing is not lost and not drawn inside the draw: it is
        drawn when the draw returns.
        """
        if source_ids is None:
            self._everything_changed = True
        else:
            self._changed_ids.update(source_ids)
        if self._drawing:
            return
        self._drawing = True
        try:
            while self._everything_changed or self._changed_ids:
                wanted = None if self._everything_changed else frozenset(self._changed_ids)
                self._everything_changed = False
                self._changed_ids.clear()
                self._redraw(wanted)
        finally:
            self._drawing = False


def is_cut_short(live: LiveState, stage: str) -> bool:
    """Whether *stage* is the step a stop cut short."""
    if live.stopped_stage:
        return live.stopped_stage == stage
    return live.stage == stage
