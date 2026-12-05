"""Tests for teachers_teammate.application.run._timing: the seconds a run's files take."""

from __future__ import annotations

from pathlib import Path

from teachers_teammate.application.documents import source_id_of
from teachers_teammate.application.run._timing import RunTiming
from teachers_teammate.domain.run_events import FileSeconds, FileStarted, QueueReading, ReadingDone

FIRST = Path("/tmp/a.png")
SECOND = Path("/tmp/b.png")
FIRST_ID = source_id_of(FIRST)
SECOND_ID = source_id_of(SECOND)


class _Time:
    """A clock a test moves by hand."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def test_a_files_time_is_split_at_the_end_of_its_reading() -> None:
    """
    Given  a file read for 3 seconds in its turn and proofread for 5
    When   its seconds are taken
    Then   they are the reading's and the proofreading's, and their sum is the file's time
    """
    time = _Time()
    timing = RunTiming(time)

    timing.feed(FileStarted(FIRST, 1, 1, source_id=FIRST_ID))
    time.now = 3.0
    timing.feed(ReadingDone(pages=1, file=FIRST, source_id=FIRST_ID))
    time.now = 8.0

    seconds = timing.seconds_of(FIRST_ID)

    assert seconds == FileSeconds(3.0, 5.0)
    assert seconds.total == 8.0


def test_the_reading_pass_counts_as_the_files_reading() -> None:
    """
    Given  a reading pass that spends 4 seconds on a first file and 2 on a second
    When   each file's turn and its seconds are taken
    Then   what the pass spent on it is added to its reading
    """
    time = _Time()
    timing = RunTiming(time)

    timing.feed(QueueReading(FIRST, 1, 2, source_id=FIRST_ID))
    time.now = 4.0
    timing.feed(QueueReading(SECOND, 2, 2, source_id=SECOND_ID))
    time.now = 6.0
    timing.feed(FileStarted(FIRST, 1, 2, source_id=FIRST_ID))
    time.now = 7.0
    timing.feed(ReadingDone(pages=0, file=FIRST, source_id=FIRST_ID))
    time.now = 10.0
    first = timing.seconds_of(FIRST_ID)
    timing.feed(FileStarted(SECOND, 2, 2, source_id=SECOND_ID))
    time.now = 11.0
    timing.feed(ReadingDone(pages=0, file=SECOND, source_id=SECOND_ID))
    time.now = 12.0

    assert first == FileSeconds(5.0, 3.0)
    assert timing.seconds_of(SECOND_ID) == FileSeconds(3.0, 1.0)


def test_a_file_whose_pages_were_never_read_spent_its_turn_reading() -> None:
    """
    Given  a file whose turn ends without a finished reading
    When   its seconds are taken
    Then   all of them count as reading, and none as proofreading
    """
    time = _Time()
    timing = RunTiming(time)

    timing.feed(FileStarted(FIRST, 1, 1, source_id=FIRST_ID))
    time.now = 2.0

    assert timing.seconds_of(FIRST_ID) == FileSeconds(2.0, 0.0)


def test_a_file_that_is_asked_twice_for_its_seconds_has_none_the_second_time() -> None:
    """
    Given  a file whose seconds were taken once
    When   they are taken again
    Then   nothing is left of them: a file's time is answered once
    """
    time = _Time()
    timing = RunTiming(time)
    timing.feed(FileStarted(FIRST, 1, 1, source_id=FIRST_ID))
    time.now = 2.0
    timing.seconds_of(FIRST_ID)

    assert timing.seconds_of(FIRST_ID) == FileSeconds(0.0, 0.0)


def test_a_stop_in_the_reading_pass_leaves_the_next_run_its_own_seconds() -> None:
    """
    Given  a run that stopped while its reading pass was on a file, and a second run after it
    When   the second run measures its first file
    Then   that file carries only its own seconds, never the stopped run's
    """
    stopping = _Time()
    stopped = RunTiming(stopping)
    stopped.feed(QueueReading(FIRST, 1, 1, source_id=FIRST_ID))
    stopping.now = 30.0

    time = _Time()
    second = RunTiming(time)
    second.feed(QueueReading(SECOND, 1, 1, source_id=SECOND_ID))
    time.now = 2.0
    second.feed(FileStarted(SECOND, 1, 1, source_id=SECOND_ID))
    time.now = 3.0

    assert second.seconds_of(SECOND_ID) == FileSeconds(3.0, 0.0)
    assert second.seconds_of(FIRST_ID) == FileSeconds(0.0, 0.0)
