"""A run's narrative in the log.

The lines a run says are worded once, in ``texts/report.py``, for the command line and the
window alike; this module writes them to :mod:`logging`, which is where a run that stopped early
can be read afterwards.  The teacher hears about a failure from the row of the file and the
end-of-run line, never from these.
"""

from __future__ import annotations

from collections.abc import Iterable
import logging

from ..domain.run_events import RemarkKind, RunEvent
from ..texts import report as report_text

#: The logger a run's own story is written to, and the only place it is kept.
RUN_LOGGER = "teachers_teammate.run"

#: The level each kind of line is written at: a progress line at INFO, a warning and a failure up.
_LEVEL: dict[RemarkKind, int] = {
    RemarkKind.STATUS: logging.INFO,
    RemarkKind.WARNING: logging.WARNING,
    RemarkKind.ERROR: logging.ERROR,
}


def log_lines(lines: Iterable[report_text.Line], logger: logging.Logger | None = None) -> None:
    """Write *lines* to *logger*, each at the level it carries."""
    log = logging.getLogger(RUN_LOGGER) if logger is None else logger
    for line in lines:
        said = line.text.rstrip("\n")
        log.log(_LEVEL[line.level], "%s", said)


def write_lines(event: RunEvent, logger: logging.Logger | None = None) -> None:
    """Write what *event* says to *logger*, each line at the level it carries."""
    log_lines(report_text.lines(event), logger)
