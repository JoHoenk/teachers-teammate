"""Tests for :mod:`teachers_teammate.gui._run_controller`: what a run's events do to the bar."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from PySide6.QtWidgets import QWidget

from teachers_teammate.domain.data_location import SentRecord, StageLocation
from teachers_teammate.domain.run_events import FileStarted, QueueReading, ReadingDone
from teachers_teammate.gui._chart_widget import ChartWidget
from teachers_teammate.gui._results_table import ResultsTable
from teachers_teammate.gui._run_controller import RunController, RunHooks
from teachers_teammate.gui._run_session import RunSession
from tests.conftest import make_config

from ._gui_harness import DummyWorker, queue_row, real_service


def _nothing(*_args: Any, **_kwargs: Any) -> None:
    """Do nothing: a part of the window this test does not look at."""


def _never_asked(_sent: SentRecord) -> StageLocation:
    """Refuse to place a stored result: no row of this test holds one."""
    raise AssertionError("no stored result is shown")


@pytest.mark.gui
def test_only_a_reading_in_a_files_turn_moves_on_to_the_proofreading(qtbot, tmp_path: Path) -> None:
    """
    Given  a two-step run over two files
    When   the reading pass says a file is read, and later its turn says so too
    Then   only the second one moves the bar
    """
    workers: list[DummyWorker] = []

    def build(*args: Any, **kwargs: Any) -> DummyWorker:
        workers.append(DummyWorker(*args, **kwargs))
        return workers[0]

    files = [tmp_path / "a.png", tmp_path / "b.png"]
    ids = [str(file.resolve()) for file in files]
    host = QWidget()
    qtbot.addWidget(host)
    table = ResultsTable(host, sent_location=_never_asked)
    table.set_queue([queue_row(source_id) for source_id in ids])
    controller = RunController(
        host,
        services=real_service(),
        table=table,
        session=RunSession(),
        chart=ChartWidget(),
        hooks=RunHooks(
            apply_lock=_nothing,
            update_check_tab=_nothing,
            refresh_check_run=_nothing,
            sync_row=_nothing,
            load_check=lambda _source: False,
            current_source_id=lambda: "",
            queued_files=lambda _ids: files,
            save_settings=_nothing,
            show_documents=_nothing,
            enable_export=_nothing,
            announce=_nothing,
            worker_factory=lambda: build,
            preflight_running=lambda: False,
        ),
    )
    controller.start(make_config(tmp_path, correction_enabled=True), ids, files)
    said = workers[0].progress.emit

    said(QueueReading(files[0], 1, 2))
    said(ReadingDone(pages=1, file=files[0], in_reading_pass=True))
    after_the_pass = controller.progress_bar.value()
    said(FileStarted(files[0], 1, 2))
    said(ReadingDone(pages=0, file=files[0]))

    assert after_the_pass == 0
    assert controller.progress_bar.value() > after_the_pass
