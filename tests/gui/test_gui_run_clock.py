"""Tests for :mod:`teachers_teammate.gui._run_clock`: the seconds read off a run's events."""

from __future__ import annotations

from pathlib import Path

from teachers_teammate.domain.run_events import FileStarted, QueueReading, ReadingDone
from teachers_teammate.gui._run_clock import RunClock, source_id_of

FIRST = Path("/tmp/a.png")
SECOND = Path("/tmp/b.png")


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
    Then   they are the reading's and the proofreading's
    """
    time = _Time()
    clock = RunClock(time)

    clock.feed(FileStarted(FIRST, 1, 1))
    time.now = 3.0
    clock.feed(ReadingDone(pages=1, file=FIRST))
    time.now = 8.0

    assert clock.take(source_id_of(FIRST)) == (3.0, 5.0)


def test_the_reading_pass_counts_as_the_files_reading() -> None:
    """
    Given  a reading pass that spends 4 seconds on a first file and 2 on a second
    When   each file's turn ends
    Then   what the pass spent on it is added to its reading
    """
    time = _Time()
    clock = RunClock(time)

    clock.feed(QueueReading(FIRST, 1, 2))
    time.now = 4.0
    clock.feed(ReadingDone(pages=1, file=FIRST, in_reading_pass=True))
    clock.feed(QueueReading(SECOND, 2, 2))
    time.now = 6.0
    clock.feed(FileStarted(FIRST, 1, 2))
    time.now = 7.0
    clock.feed(ReadingDone(pages=0, file=FIRST))
    time.now = 10.0
    first = clock.take(source_id_of(FIRST))
    clock.feed(FileStarted(SECOND, 2, 2))
    time.now = 11.0
    clock.feed(ReadingDone(pages=0, file=SECOND))
    time.now = 12.0

    assert first == (5.0, 3.0)
    assert clock.take(source_id_of(SECOND)) == (3.0, 1.0)


def test_a_file_whose_pages_were_never_read_spent_its_turn_reading() -> None:
    """
    Given  a file whose turn ends without a finished reading
    When   its seconds are taken
    Then   all of them count as reading
    """
    time = _Time()
    clock = RunClock(time)

    clock.feed(FileStarted(FIRST, 1, 1))
    time.now = 2.0

    assert clock.take(source_id_of(FIRST)) == (2.0, 0.0)


def test_taking_a_files_seconds_forgets_it() -> None:
    """
    Given  a file that stands first of two
    When   its seconds are taken
    Then   its place and its times are gone
    """
    time = _Time()
    clock = RunClock(time)
    clock.feed(QueueReading(FIRST, 1, 2))
    time.now = 1.0
    clock.feed(FileStarted(FIRST, 1, 2))
    assert clock.place(source_id_of(FIRST)) == (1, 2)

    clock.take(source_id_of(FIRST))

    assert clock.place(source_id_of(FIRST)) == (0, 0)
    assert clock.take(source_id_of(FIRST)) == (0.0, 0.0)
