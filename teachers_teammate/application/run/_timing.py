"""How long each file of a run takes, measured by the run on the clock it was handed.

The reading pass reads the whole queue before anything is proofread, so the seconds it spends on a
file count as that file's reading.  One of these is built per run: a stopped run's open reading
pass and its stamps end with it, and the next run starts from nothing.
"""

from __future__ import annotations

from collections.abc import Callable

from ...domain.run_events import FileSeconds, FileStarted, QueueReading, ReadingDone, RunEvent


class RunTiming:
    """The seconds a run's files take, fed by the events the run says.

    It answers one question: how long a file took (:meth:`seconds_of`), which its ``FileDone``
    carries to whoever shows the run.
    """

    def __init__(self, now: Callable[[], float]) -> None:
        self._now = now
        self._passing: tuple[str, float] | None = None
        self._pass_seconds: dict[str, float] = {}
        self._began: dict[str, float] = {}
        self._read: dict[str, float] = {}

    def feed(self, event: RunEvent) -> None:
        """Take what *event* says about when the run got where: the events that carry a file."""
        match event:
            case QueueReading():
                self._leave_pass()
                self._passing = (event.source_id, self._now())
            case FileStarted():
                self._leave_pass()
                self._began[event.source_id] = self._now()
                self._read.pop(event.source_id, None)
            case ReadingDone():
                self._read[event.source_id] = self._now()

    def seconds_of(self, source_id: str) -> FileSeconds:
        """Return how many seconds *source_id* was read and proofread, and forget them.

        A file whose pages were never read (a text file, a stop before the reading) spent all its
        time in its turn, so that time counts as its reading and none as its proofreading.
        """
        now = self._now()
        began = self._began.pop(source_id, now)
        read = self._read.pop(source_id, None)
        reading, proofreading = (now - began, 0.0) if read is None else (read - began, now - read)
        return FileSeconds(
            reading + self._pass_seconds.pop(source_id, 0.0), proofreading=proofreading
        )

    def _leave_pass(self) -> None:
        """The reading pass moved off its file: count what it spent there."""
        if self._passing is None:
            return
        source_id, since = self._passing
        self._pass_seconds[source_id] = self._pass_seconds.get(source_id, 0.0) + (
            self._now() - since
        )
        self._passing = None
