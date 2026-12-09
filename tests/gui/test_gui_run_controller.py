"""Tests for :mod:`teachers_teammate.gui._run_controller`: what a run's events do to the bar."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from PySide6.QtWidgets import QWidget

from teachers_teammate.application.documents import source_id_of
from teachers_teammate.domain.data_location import SentRecord, StageLocation
from teachers_teammate.domain.run_events import (
    FileDone,
    FileSeconds,
    FileStarted,
    QueueReading,
    ReadingDone,
)
from teachers_teammate.domain.run_summary import FileOutcome, FileStatus
from teachers_teammate.gui._chart_widget import ChartWidget
from teachers_teammate.gui._queue_model import QueueModel
from teachers_teammate.gui._results_table import QueueView, ResultsTable
from teachers_teammate.gui._run_controller import RunController, RunHooks
from teachers_teammate.gui._run_session import RunSession
from tests.conftest import make_config

from tests.fakes.scripted_worker import ScriptedWorker

from ._gui_harness import queue_entry, real_service


def _nothing(*_args: Any, **_kwargs: Any) -> None:
    """Do nothing: a part of the window this test does not look at."""


def _never_asked(_sent: SentRecord) -> StageLocation:
    """Refuse to place a stored result: no row of this test holds one."""
    raise AssertionError("no stored result is shown")


def _started(
    qtbot, tmp_path: Path, files: list[Path], session: RunSession | None = None
) -> tuple[RunController, RunSession, ScriptedWorker]:
    """Return a controller over *files*, its run's session, and the worker it started."""
    workers: list[ScriptedWorker] = []

    def build(*args: Any, **kwargs: Any) -> ScriptedWorker:
        workers.append(ScriptedWorker(*args, **kwargs))
        return workers[0]

    ids = [source_id_of(file) for file in files]
    host = QWidget()
    qtbot.addWidget(host)
    queue = QueueModel()
    table = ResultsTable(queue, host, sent_location=_never_asked)
    queue.set_queue([queue_entry(source_id) for source_id in ids])
    run = session or RunSession()
    services = real_service()
    controller = RunController(
        host,
        run=services.run,
        speeds=services.speeds,
        view=QueueView(queue, table),
        session=run,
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
    return controller, run, workers[0]


@pytest.mark.gui
def test_only_a_reading_in_a_files_turn_moves_on_to_the_proofreading(qtbot, tmp_path: Path) -> None:
    """
    Given  a two-step run over two files
    When   the reading pass says a file is read, and later its turn says so too
    Then   only the second one moves the bar
    """
    files = [tmp_path / "a.png", tmp_path / "b.png"]
    controller, _session, worker = _started(qtbot, tmp_path, files)
    said = worker.progress.emit

    first = source_id_of(files[0])
    said(QueueReading(files[0], 1, 2, source_id=first))
    said(ReadingDone(pages=1, file=files[0], in_reading_pass=True, source_id=first))
    after_the_pass = controller.progress_bar.value()
    said(FileStarted(files[0], 1, 2, source_id=first))
    said(ReadingDone(pages=0, file=files[0], source_id=first))

    assert after_the_pass == 0
    assert controller.progress_bar.value() > after_the_pass


@pytest.mark.gui
def test_a_files_seconds_are_the_runs_own(qtbot, tmp_path: Path) -> None:
    """
    Given  a run that says a file is done after four seconds of reading and six of proofreading
    When   the window handles that
    Then   the session keeps those seconds as they came, having measured none of its own
    """
    files = [tmp_path / "a.png"]
    controller, session, worker = _started(qtbot, tmp_path, files)
    outcome = FileOutcome(source_id=source_id_of(files[0]), name="a.png", status=FileStatus.SAVED)

    worker.progress.emit(FileStarted(files[0], 1, 1, source_id=source_id_of(files[0])))
    worker.progress.emit(FileDone(outcome=outcome, seconds=FileSeconds(4.0, 6.0)))

    assert session.ocr_times == [4.0]
    assert session.correction_times == [6.0]
    assert controller.progress_bar.value() >= 0
