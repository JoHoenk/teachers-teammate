"""The run's narrative in the log.

The seam itself is :class:`~teachers_teammate.application.ports.Reporter`; this sink writes what a
run reports to :mod:`logging`, which is where a run that stopped early can be read afterwards.
``gui/_worker.py``, the compare window and the composition root all hand it to the run.
"""

from __future__ import annotations

import logging

#: The logger a run's own story is written to, and the only place it is kept.
RUN_LOGGER = "teachers_teammate.run"


class LoggingReporter:
    """Writes the run's narrative to the log: status at INFO, warning at WARNING.

    The log file is where a run's story is kept, so a run that stopped early can still be read
    afterwards.  The teacher hears about a failure from the row of the file and the end-of-run
    line, never from these.
    """

    def __init__(self, logger: logging.Logger | None = None) -> None:
        self._logger = logging.getLogger(RUN_LOGGER) if logger is None else logger

    def status(self, line: str) -> None:
        self._logger.info("%s", line.rstrip("\n"))

    def warn(self, line: str) -> None:
        self._logger.warning("%s", line.rstrip("\n"))

    def error(self, line: str) -> None:
        self._logger.error("%s", line.rstrip("\n"))
