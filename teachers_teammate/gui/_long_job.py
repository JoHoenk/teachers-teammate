"""The one way a long job runs in the GUI.

A pip install, a model download, an Ollama pull, a comparison and a run report while they
run, a window must not close before they ended, and one can be stopped only
between two chunks.  That whole shape lives here once; a subclass implements :meth:`work`
only.

A one-shot query or fetch belongs on the shared pool instead (``gui/_background.py``).
"""

from __future__ import annotations

import atexit
from enum import StrEnum
import logging
import threading
from typing import Any

from PySide6.QtCore import QObject, Qt, QThread, Signal, Slot

from ..exceptions import ModelDownloadCancelledError, RunStoppedError
from ..messages import Message, log_failure, message_of

_logger = logging.getLogger(__name__)


class Stop(StrEnum):
    """The one thing ``finished_err`` carries that is no failure."""

    ABORTED = "aborted"


#: What ``finished_err`` says about a job the teacher stopped.
ABORTED = Stop.ABORTED

#: What ``finished_err`` carries: the failure's message, or :data:`ABORTED` for a stop.
Failure = Message | Stop

#: How long the application waits for the running jobs when it closes.
_WAIT_MS = 3000

#: The jobs that are running.  A running ``QThread`` must not be destroyed — Qt aborts the
#: whole process — and a window may be closed while its job runs, so a job is held here from
#: its start until it has ended, whatever happened to the window that started it.
_LIVE: set[LongJobThread] = set()


class LongJobThread(QThread):
    """A job that runs off the GUI thread and reports while it runs.

    A subclass implements :meth:`work` and watches :attr:`stop_event` where it waits, so
    :meth:`stop` ends it at the next chunk; :meth:`work` then raises
    :class:`~teachers_teammate.exceptions.ModelDownloadCancelledError` (a download) or
    :class:`~teachers_teammate.exceptions.RunStoppedError` (anything else) to say it ended
    unfinished.  A job that finished anyway reports success.  Whatever :meth:`work` returns
    is :attr:`result` and travels with ``finished_ok``.
    """

    #: One line for the window's log.
    log_line = Signal(str)
    #: The job's own progress payload: ``(done, total)`` bytes for a download,
    #: ``(status, done, total)`` for a pull, a ``RunEvent`` for a run or a comparison.
    progress = Signal(object)
    #: The job ended; carries :attr:`result`.
    finished_ok = Signal(object)
    #: The job failed (:data:`Failure`: a message, worded when a window shows it), or was
    #: stopped (:data:`ABORTED`).
    finished_err = Signal(object)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        #: What :meth:`work` returned; it is set when ``finished_ok`` arrives.
        self.result: Any = None
        #: Set by :meth:`stop`, watched by :meth:`work`.
        self.stop_event = threading.Event()
        # The hold on the job is dropped on the GUI thread: dropping it from run() could be
        # the last reference to an object whose thread is still running.
        self.finished.connect(self._release, Qt.ConnectionType.QueuedConnection)

    # ── what a subclass provides ─────────────────────────────────────────────────

    def work(self) -> Any:
        """Do the job; return what ``finished_ok`` should carry.

        Raise ``ModelDownloadCancelledError`` or ``RunStoppedError`` when :attr:`stop_event` ended
        it unfinished.
        """
        raise NotImplementedError

    def failure_message(self, exc: BaseException) -> Message:
        """Return what a window shows for *exc*: its message, never an error's own words.

        A foreign error's words can quote the document that choked it, so a job that words its
        failures differently overrides this.
        """
        return message_of(exc)

    # ── what a window drives ─────────────────────────────────────────────────────

    def run(self) -> None:
        try:
            self.result = self.work()
        except ModelDownloadCancelledError, RunStoppedError:
            self.finished_err.emit(ABORTED)
        except Exception as exc:  # noqa: BLE001  # any failure reaches the window as a message
            log_failure(_logger, "A long job ended with an error", exc)
            self.finished_err.emit(self.failure_message(exc))
        else:
            self.finished_ok.emit(self.result)

    def start(self) -> None:
        """Start the job, which is then held until it has ended."""
        self._park()
        super().start()

    def _park(self) -> None:
        """Hold the job until it has ended, dropping the ones that ended before it."""
        for job in [job for job in _LIVE if job.isFinished()]:
            _LIVE.discard(job)
        _LIVE.add(self)

    def stop(self) -> None:
        """Ask the job to end at the next chunk; nothing half done is kept."""
        self.stop_event.set()

    @property
    def stopped(self) -> bool:
        """True once :meth:`stop` was called."""
        return self.stop_event.is_set()

    @Slot()
    def _release(self) -> None:
        _LIVE.discard(self)


def reason_text(reason: Failure) -> str:
    """Return the line a window shows for a finished job: a stop, or the failure's sentence."""
    return str(reason)


def long_jobs_running() -> bool:
    """Return whether a long job is running now."""
    return any(job.isRunning() for job in _LIVE)


def wait_for_long_jobs() -> None:
    """Give the running jobs a moment to end before the interpreter shuts down."""
    for job in list(_LIVE):
        job.wait(_WAIT_MS)


atexit.register(wait_for_long_jobs)
