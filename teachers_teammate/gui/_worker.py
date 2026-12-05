"""The worker that runs one batch in a background thread."""

from __future__ import annotations

from collections.abc import Sequence
import logging
from pathlib import Path
import threading

from ..application.run import RunService
from ..config import Config
from ..domain.run_events import RunEvent, RunFinished
from ..domain.run_summary import RunSummary
from ..messages import log_failure, reported_run_message
from ._long_job import LongJobThread
from ._run_log import write_lines

_logger = logging.getLogger(__name__)


class OCRWorker(LongJobThread):
    """Runs :class:`~teachers_teammate.application.run.RunBatch` as the GUI's long job.

    Its events travel through :attr:`progress`, in order, ending with one ``RunFinished``; the
    summary it returns is :attr:`result`, and ``finished_ok`` carries it.

    Two events stop a run: ``stop_after_file_event`` lets the file being processed finish and
    starts no other; the inherited ``stop_event`` ("Stop now") also stops that file at its next
    step.  :meth:`request_stop` sets them.  A stop is not a failure: the summary says the file
    was not reached.
    """

    def __init__(
        self,
        config: Config,
        files: Sequence[Path],
        *,
        run_service: RunService,
    ) -> None:
        super().__init__()
        self._config = config
        self._files = list(files)
        self._run_service = run_service
        self.stop_after_file_event = threading.Event()
        #: The summary of the ``RunFinished`` this worker said, or ``None`` before it said one.
        self._finished: RunSummary | None = None

    def request_stop(self, *, now: bool) -> None:
        """Ask the run to stop: after the file being processed, or (*now*) at its next step."""
        self.stop_after_file_event.set()
        if now:
            self.stop()

    def _said(self, event: RunEvent) -> None:
        """Keep *event* in the log, then hand it to whoever shows the run.

        A run that ends here is noted before it is shown: a window that fails while it shows the
        end must not make this worker say a second one.
        """
        write_lines(event)
        if isinstance(event, RunFinished):
            self._finished = event.summary
        self.progress.emit(event)

    def work(self) -> RunSummary:
        """Run the batch; a failure is the summary's error, so the run ends through ``finished_ok``."""
        # The pipeline's story goes to the log, where a run that stopped can be read afterwards.
        try:
            return self._run_service.run_selected(
                self._config,
                self._files,
                stop_event=self.stop_event,
                stop_after_file_event=self.stop_after_file_event,
                events=self._said,
            )
        except (Exception, SystemExit) as exc:  # noqa: BLE001  # catch SystemExit to prevent the worker thread from killing the GUI process; also catches unexpected exceptions
            log_failure(_logger, "The run ended with an error", exc)
            if self._finished is not None:
                # The run said its end before it raised: that one is the run's end, and its
                # summary the one the window shows.
                return self._finished
            summary = RunSummary(error=reported_run_message(exc))
            self.progress.emit(RunFinished(summary=summary))
            return summary
