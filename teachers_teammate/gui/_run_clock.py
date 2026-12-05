"""How long each file of a run took, read off the run's events.

The run says what happened, never how long it took: whoever shows it keeps the time.  The reading
pass reads the whole queue before anything is proofread, so the seconds it spends on a file count
as that file's reading.  Qt-free, so the figures are tested without a window.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import time

from ..domain.run_events import FileStarted, QueueReading, ReadingDone, RunEvent


def source_id_of(file: Path) -> str:
    """Return the path a row, the store and the run all key a document by."""
    return str(file.resolve())


class RunClock:
    """The time a run's files take, fed by the run's events.

    It answers two questions: where in the queue a file stands (:meth:`place`), which a line
    about a file names, and how long the file took (:meth:`take`), which its row shows.
    """

    def __init__(self, now: Callable[[], float] = time.monotonic) -> None:
        self._now = now
        self._place: dict[str, tuple[int, int]] = {}
        self._passing: tuple[str, float] | None = None
        self._pass_seconds: dict[str, float] = {}
        self._began: dict[str, float] = {}
        self._read: dict[str, float] = {}

    def feed(self, event: RunEvent) -> None:
        """Take what *event* says about where the run is and when it got there."""
        match event:
            case QueueReading():
                self._leave_pass()
                source_id = source_id_of(event.file)
                self._place[source_id] = (event.number, event.total)
                self._passing = (source_id, self._now())
            case FileStarted():
                self._leave_pass()
                source_id = source_id_of(event.file)
                self._place[source_id] = (event.number, event.total)
                self._began[source_id] = self._now()
                self._read.pop(source_id, None)
            case ReadingDone():
                if event.file is not None:
                    self._read[source_id_of(event.file)] = self._now()

    def place(self, source_id: str) -> tuple[int, int]:
        """Return ``(number, total)`` of *source_id* in the queue; ``(0, 0)`` when it is unknown."""
        return self._place.get(source_id, (0, 0))

    def take(self, source_id: str) -> tuple[float, float]:
        """Return how many seconds *source_id* was read and proofread, and forget them.

        A file whose pages were never read (a text file, a stop before the reading) spent all its
        time in its turn, so that time counts as its reading and none as its proofreading.
        """
        now = self._now()
        began = self._began.pop(source_id, now)
        read = self._read.pop(source_id, None)
        reading, proofreading = (now - began, 0.0) if read is None else (read - began, now - read)
        self._place.pop(source_id, None)
        return reading + self._pass_seconds.pop(source_id, 0.0), proofreading

    def _leave_pass(self) -> None:
        """The reading pass moved off its file: count what it spent there."""
        if self._passing is None:
            return
        source_id, since = self._passing
        self._pass_seconds[source_id] = self._pass_seconds.get(source_id, 0.0) + (
            self._now() - since
        )
        self._passing = None
