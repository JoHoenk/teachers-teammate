"""The queue's own rules, with no table and no window: what a run takes, opens and marks.

The table draws these answers; it does not decide them.  Every test here builds a
:class:`QueueModel` and nothing else — no ``qtbot``, no widget — so a rule of the queue can be
read and changed without a screen.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from teachers_teammate.application.documents import StageState
from teachers_teammate.domain.run_summary import FileOutcome, FileStatus
from teachers_teammate.domain.stages import Stage
from teachers_teammate.gui._queue_model import QueueModel
from teachers_teammate.gui._types import StageStatus
from teachers_teammate.texts import run as run_text

from ._gui_harness import queue_entry


def _saved(source_id: str = "/in/a.png") -> FileOutcome:
    """Return the outcome of a file a run finished."""
    return FileOutcome(source_id=source_id, name=Path(source_id).name, status=FileStatus.SAVED)


def _queue(*rows) -> QueueModel:
    """Return a queue holding *rows*."""
    queue = QueueModel()
    queue.set_queue(list(rows))
    return queue


def test_the_queue_keeps_the_order_of_its_files() -> None:
    """
    Given  three queued files
    When   the queue is asked for its source ids and files
    Then   both come in queue order, and the files are their paths
    """
    queue = _queue(
        queue_entry("/in/b.png"),
        queue_entry("/in/a.png"),
        queue_entry("/in/c.png"),
    )

    assert queue.queued_source_ids() == ["/in/b.png", "/in/a.png", "/in/c.png"]
    assert queue.files() == [Path("/in/b.png"), Path("/in/a.png"), Path("/in/c.png")]
    assert queue.files(["/in/c.png"]) == [Path("/in/c.png")]


def test_only_a_stored_transcription_counts_as_recognised() -> None:
    """
    Given  a recognised file and one whose recognition went stale
    When   the recognised files are asked for
    Then   only the stored one is answered, so a run reads the other again
    """
    queue = _queue(
        queue_entry("/in/done.png", ocr=StageState.DONE),
        queue_entry("/in/stale.png", ocr=StageState.STALE),
    )

    assert queue.recognised_files() == {Path("/in/done.png")}


def test_a_row_opens_only_when_it_has_something_to_show() -> None:
    """
    Given  a file with text, one with only a scan, and one with nothing
    When   the documents Check can open are asked for
    Then   the first two are answered, in queue order, and the third is not
    """
    queue = _queue(
        queue_entry("/in/text.png", ocr=StageState.DONE, has_text=True),
        queue_entry("/in/scan.png", has_scan=True),
        queue_entry("/in/nothing.png"),
    )

    assert queue.checkable_source_ids() == ["/in/text.png", "/in/scan.png"]
    assert queue.has_result("/in/nothing.png") is False


def test_the_checked_marks_come_from_the_rows() -> None:
    """
    Given  rows marked checked, marked for their text, and unmarked
    When   the checked documents are asked for
    Then   the two marked ones are answered in queue order
    """
    queue = _queue(
        queue_entry("/in/a.png", checked="checked"),
        queue_entry("/in/b.png"),
        queue_entry("/in/c.png", checked="text"),
    )

    assert queue.checked_source_ids() == ["/in/a.png", "/in/c.png"]


@pytest.mark.criterion("Batch_OCR_Processing_List_Shows_Each_Step")
def test_a_running_stage_shows_as_running_and_a_result_as_done_or_failed() -> None:
    """
    Given  a queued file
    When   the run marks a stage as running and then reports how the file ended
    Then   the stage shows as running, and afterwards as done, or as failed
    """
    queue = _queue(queue_entry("/in/a.png"))

    queue.mark_stage_running("/in/a.png", Stage.CORRECTION)
    assert queue.stage_statuses("/in/a.png")[1] is StageStatus.RUNNING

    queue.add_result(_saved(), 2.5)
    assert queue.stage_statuses("/in/a.png")[1] is StageStatus.PENDING
    assert queue.live_for("/in/a.png").duration_s == 2.5

    queue.mark_processing("/in/a.png")
    queue.add_result(
        FileOutcome(
            source_id="/in/a.png",
            name="a.png",
            status=FileStatus.FAILED,
            error=None,
        ),
        1.0,
    )
    assert queue.stage_statuses("/in/a.png")[0] is StageStatus.ERROR


def test_a_file_the_run_skipped_gets_a_row_and_takes_no_duration() -> None:
    """
    Given  an empty queue whose run leaves a file out because recognition is off
    When   the skipped result arrives
    Then   the file is queued, marked skipped rather than failed, and takes no duration
    """
    queue = QueueModel()
    queue.set_skipped_sources({"/in/scan.png"}, run_text.needs_recognition())

    queue.add_result(
        FileOutcome(source_id="/in/scan.png", name="scan.png", status=FileStatus.SKIPPED),
        0.0,
    )

    live = queue.live_for("/in/scan.png")
    assert queue.queued_source_ids() == ["/in/scan.png"]
    assert queue.skipped_reason("/in/scan.png") == run_text.needs_recognition()
    assert live.skipped is True
    assert live.failed is False
    assert live.duration_s is None


def test_a_refresh_keeps_what_the_run_did_and_drops_the_files_it_lost() -> None:
    """
    Given  a queue the run has marked
    When   the store's answer is replaced by one with a file fewer
    Then   the marked file keeps its state, and the dropped file is gone with it
    """
    queue = _queue(queue_entry("/in/a.png"), queue_entry("/in/b.png"))
    queue.mark_stage_running("/in/a.png", Stage.CORRECTION)
    queue.mark_stage_running("/in/b.png", Stage.CORRECTION)

    queue.set_queue([queue_entry("/in/a.png")])

    assert queue.stage_statuses("/in/a.png")[1] is StageStatus.RUNNING
    assert queue.row_for("/in/b.png") is None
    assert queue.live_for("/in/b.png").stage == ""


def test_every_change_is_shown_once() -> None:
    """
    Given  a queue with a table that watches it
    When   a change and a non-change are made
    Then   only the change redraws, and an unchanged skip list does not
    """
    drawn: list[frozenset[str] | None] = []
    queue = QueueModel()
    queue.shown_by(drawn.append)
    assert drawn == [None]  # taken by the table: the empty queue is drawn straight away

    queue.set_queue([queue_entry("/in/a.png")])
    queue.set_skipped_sources({"/in/a.png"}, "text recognition is off")
    queue.set_skipped_sources({"/in/a.png"}, "text recognition is off")

    assert len(drawn) == 3


def test_a_change_to_one_file_redraws_that_file_only() -> None:
    """
    Given  a queue of two files shown by a table
    When   the run marks a stage of one of them, and the skip list gains the other
    Then   each change redraws the one row it concerns, and only a new file redraws every row
    """
    drawn: list[frozenset[str] | None] = []
    queue = _queue(queue_entry("/in/a.png"), queue_entry("/in/b.png"))
    queue.shown_by(drawn.append)
    drawn.clear()

    queue.mark_stage_running("/in/a.png", Stage.CORRECTION)
    queue.set_skipped_sources({"/in/b.png"}, "text recognition is off")
    queue.update_row(queue_entry("/in/b.png", checked="checked"))
    queue.update_row(queue_entry("/in/c.png"))

    assert drawn == [
        frozenset({"/in/a.png"}),
        frozenset({"/in/b.png"}),
        frozenset({"/in/b.png"}),
        None,
    ]


def test_a_change_made_while_the_table_draws_is_drawn_afterwards() -> None:
    """
    Given  a table that, while it draws, causes another change (a selection that updates a note)
    When   a file changes
    Then   the second change is drawn after the first one returns, not inside it and not lost
    """
    drawn: list[frozenset[str] | None] = []
    inside: list[bool] = []
    queue = _queue(queue_entry("/in/a.png"), queue_entry("/in/b.png"))
    drawing = False

    def draw(source_ids: frozenset[str] | None) -> None:
        nonlocal drawing
        inside.append(drawing)
        drawing = True
        drawn.append(source_ids)
        if source_ids == frozenset({"/in/a.png"}):
            queue.set_skipped_sources({"/in/b.png"}, "text recognition is off")
        drawing = False

    queue.shown_by(draw)
    drawn.clear()
    inside.clear()

    queue.mark_stage_running("/in/a.png", Stage.CORRECTION)

    assert drawn == [frozenset({"/in/a.png"}), frozenset({"/in/b.png"})]
    assert inside == [False, False]


def test_a_stage_the_run_leaves_out_or_a_stop_cuts_short_says_so() -> None:
    """
    Given  a queued file, and a second one that a stop reached while it proofread
    When   recognition is off for the first, and the second reports that it was stopped
    Then   the first reads as skipped in recognition, and the second as stopped in proofreading
    """
    queue = _queue(queue_entry("/in/a.png"), queue_entry("/in/b.png"))

    queue.set_skipped_sources({"/in/a.png"}, "text recognition is off")
    queue.mark_stage_running("/in/b.png", Stage.CORRECTION)
    queue.add_result(
        FileOutcome(
            source_id="/in/b.png",
            name="b.png",
            status=FileStatus.STOPPED,
            stopped_stage=Stage.CORRECTION,
        ),
        1.0,
    )

    assert queue.stage_statuses("/in/a.png")[0] is StageStatus.SKIPPED
    assert queue.stage_statuses("/in/b.png")[1] is StageStatus.STOPPED
    assert queue.stage_statuses("/in/b.png")[0] is StageStatus.PENDING


@pytest.mark.parametrize("stage", ["", Stage.OCR])
def test_marking_a_file_that_is_not_queued_changes_nothing(stage: str) -> None:
    """
    Given  a queue without the file a run reports on
    When   a stage is marked as running for it
    Then   nothing is added and nothing is drawn
    """
    drawn: list[frozenset[str] | None] = []
    queue = _queue(queue_entry("/in/a.png"))
    queue.shown_by(drawn.append)
    drawn.clear()

    queue.mark_stage_running("/in/elsewhere.png", stage)

    assert queue.queued_source_ids() == ["/in/a.png"]
    assert drawn == []
