"""A run's narrative in the log: the window writes the lines the command line prints."""

from __future__ import annotations

import logging

import pytest

from teachers_teammate.domain.run_events import Remark, RemarkKind
from teachers_teammate.gui._run_log import RUN_LOGGER, write_lines
from teachers_teammate.messages import detail


def test_each_line_of_an_event_is_written_at_its_level(caplog: pytest.LogCaptureFixture) -> None:
    """
    Given  a run's events: a remark of each kind
    When   the window keeps them in the log
    Then   the run's logger holds them at INFO, WARNING and ERROR, without a newline
    """
    caplog.set_level(logging.INFO, logger=RUN_LOGGER)

    write_lines(Remark(message=detail("reading anna.png\n"), kind=RemarkKind.STATUS))
    write_lines(Remark(message=detail("the page models are missing")))
    write_lines(Remark(message=detail("the reader found no text"), kind=RemarkKind.ERROR))

    assert [(record.levelno, record.getMessage()) for record in caplog.records] == [
        (logging.INFO, "reading anna.png"),
        (logging.WARNING, "WARNING: the page models are missing"),
        (logging.ERROR, "ERROR: the reader found no text"),
    ]
