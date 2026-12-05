"""GUI worker/thread tests using pytest-qt."""

from __future__ import annotations

from collections.abc import Callable
import logging
from pathlib import Path

import pytest

from teachers_teammate.gui._long_job import LongJobThread
from teachers_teammate.gui._worker import OCRWorker
from teachers_teammate.domain.run_events import (
    FileSeconds,
    FileDone,
    FileStarted,
    FirstToken,
    RunEvent,
    RunFinished,
    StepSource,
    StepStarted,
)
from teachers_teammate.domain.run_summary import (
    FileOutcome,
    FileStatus,
    RunStatus,
    RunSummary,
)
from teachers_teammate.domain.stages import ProgressStage
from teachers_teammate.messages import MessageKey, detail
from tests.conftest import make_config
from tests.fakes.recorded_events import RecordedEvents

from ._service_stubs import services_of


class _DummyAppService:
    def run_selected(
        self,
        _config,
        _files,
        *,
        stop_event=None,
        stop_after_file_event=None,
        events: Callable[[RunEvent], None],
    ) -> RunSummary:
        _ = stop_event
        _ = stop_after_file_event
        source_id = Path("/tmp/a.png")
        events(FileStarted(source_id, 1, 1, source_id=str(source_id)))
        events(
            StepStarted(
                ProgressStage.PREPROCESSING, StepSource.RUN, source_id, source_id=str(source_id)
            )
        )
        events(StepStarted(ProgressStage.OCR, StepSource.RUN, source_id, source_id=str(source_id)))
        events(FirstToken(source_id, source_id=str(source_id)))
        events(
            FileDone(
                FileOutcome(
                    str(source_id), "a.png", FileStatus.SAVED, warnings=(detail("a remark"),)
                ),
                seconds=FileSeconds(),
            )
        )
        summary = RunSummary(succeeded=("a.png",))
        events(RunFinished(summary=summary))
        return summary


def _events_of(worker: OCRWorker) -> RecordedEvents:
    """Connect *worker*'s one signal to a recorder and return the recorder."""
    recorded = RecordedEvents()
    worker.progress.connect(recorded)
    return recorded


@pytest.mark.gui
def test_ocr_worker_passes_every_event_of_the_run_on(qtbot, tmp_path: Path) -> None:
    """
    Given  an OCRWorker with a run that says a few things and then ends
    When   run() is invoked
    Then   every event of the run arrives, in order, and one RunFinished ends it
    """
    cfg = make_config(tmp_path)
    worker = OCRWorker(cfg, [Path("/tmp/a.png")], run_service=services_of(_DummyAppService()).run)
    recorded = _events_of(worker)

    worker.run()
    qtbot.wait(10)

    assert recorded.kinds() == [
        "FileStarted",
        "StepStarted",
        "StepStarted",
        "FirstToken",
        "FileDone",
        "RunFinished",
    ]


@pytest.mark.gui
def test_ocr_worker_names_the_steps_of_a_file(qtbot, tmp_path: Path) -> None:
    """
    Given  a run that begins the preprocessing and the reading of one file
    When   run() is invoked
    Then   each StepStarted event carries its step and the file
    """
    cfg = make_config(tmp_path)
    worker = OCRWorker(cfg, [Path("/tmp/a.png")], run_service=services_of(_DummyAppService()).run)
    recorded = _events_of(worker)

    worker.run()
    qtbot.wait(10)

    assert [(e.step, e.file) for e in recorded.of(StepStarted)] == [
        (ProgressStage.PREPROCESSING, Path("/tmp/a.png")),
        (ProgressStage.OCR, Path("/tmp/a.png")),
    ]


@pytest.mark.gui
def test_ocr_worker_passes_its_files(qtbot, tmp_path: Path) -> None:
    """
    Given  an OCRWorker created with two files
    When   run() is invoked
    Then   the application service receives exactly those files
    """

    captured: dict[str, list[Path]] = {"files": []}

    class _CaptureAppService(_DummyAppService):
        def run_selected(self, _config, files, **kwargs) -> RunSummary:
            captured["files"] = list(files)
            return super().run_selected(_config, files, **kwargs)

    cfg = make_config(tmp_path)
    worker = OCRWorker(
        cfg,
        [Path("/tmp/a.png"), Path("/tmp/b.png")],
        run_service=services_of(_CaptureAppService()).run,
    )

    worker.run()
    qtbot.wait(10)

    assert captured["files"] == [Path("/tmp/a.png"), Path("/tmp/b.png")]


@pytest.mark.gui
def test_ocr_worker_logs_a_crashed_run_and_reports_it(
    qtbot, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """
    Given  an OCRWorker whose application service run path raises
    When   run() is invoked
    Then   the log file holds the error's type and frames but not its message, and
           the closing event carries a failed RunSummary worded as a run that broke off
    """
    quoted = "boom over page forty-two"

    class _RaiseAppService:
        def run_selected(self, *_args, **_kwargs):
            raise RuntimeError(quoted)

    cfg = make_config(tmp_path)
    worker = OCRWorker(cfg, [Path("/tmp/a.png")], run_service=services_of(_RaiseAppService()).run)
    recorded = _events_of(worker)

    with caplog.at_level(logging.ERROR, logger="teachers_teammate.gui._worker"):
        worker.run()
        qtbot.wait(10)

    summaries = [event.summary for event in recorded.of(RunFinished)]
    assert [(s.status, s.error.key if s.error else None) for s in summaries] == [
        (RunStatus.FAILED, MessageKey.RUN_BROKE_OFF)
    ]
    assert quoted not in str(summaries[0].error)
    failure = next(one for one in caplog.records if one.name == "teachers_teammate.gui._worker")
    assert failure.levelno == logging.ERROR
    assert failure.getMessage().startswith("The run ended with an error: RuntimeError")
    assert "in run" in failure.getMessage()
    assert "page forty-two" not in failure.getMessage()


@pytest.mark.gui
def test_ocr_worker_file_done_event_carries_the_outcome(qtbot, tmp_path: Path) -> None:
    """
    Given  a pipeline that reports a saved file with a remark
    When   run() is invoked
    Then   the FileDone event carries the run's outcome, not a copy of it
    """
    worker = OCRWorker(
        make_config(tmp_path), [Path("/tmp/a.png")], run_service=services_of(_DummyAppService()).run
    )
    recorded = _events_of(worker)

    worker.run()
    qtbot.wait(10)

    assert [event.outcome.status for event in recorded.of(FileDone)] == [FileStatus.SAVED]
    assert [event.outcome.warnings for event in recorded.of(FileDone)] == [(detail("a remark"),)]


@pytest.mark.gui
def test_ocr_worker_is_a_long_job_that_carries_its_summary(tmp_path: Path) -> None:
    """
    Given  an OCRWorker
    When   it runs to its end
    Then   it is a LongJobThread whose result and finished_ok carry the run's summary
    """
    worker = OCRWorker(
        make_config(tmp_path), [Path("/tmp/a.png")], run_service=services_of(_DummyAppService()).run
    )
    assert isinstance(worker, LongJobThread)
    summaries: list[RunSummary] = []
    worker.finished_ok.connect(summaries.append)

    worker.run()

    assert worker.result == RunSummary(succeeded=("a.png",))
    assert summaries == [worker.result]


@pytest.mark.gui
def test_ocr_worker_request_stop_sets_the_right_events(tmp_path: Path) -> None:
    """
    Given  an OCRWorker
    When   request_stop(now=False) and then request_stop(now=True) are called
    Then   the first sets only the stop-after-file event, the second also "Stop now"
    """
    worker = OCRWorker(
        make_config(tmp_path), [Path("/tmp/a.png")], run_service=services_of(_DummyAppService()).run
    )

    worker.request_stop(now=False)
    assert worker.stop_after_file_event.is_set() is True
    assert worker.stop_event.is_set() is False

    worker.request_stop(now=True)
    assert worker.stop_event.is_set() is True


@pytest.mark.gui
def test_ocr_worker_passes_both_stop_events_to_the_service(qtbot, tmp_path: Path) -> None:
    """
    Given  an OCRWorker
    When   run() is invoked
    Then   the application service receives the worker's two stop events
    """
    seen: dict = {}

    class _Capture(_DummyAppService):
        def run_selected(self, _config, _files, **kwargs) -> RunSummary:
            seen.update(kwargs)
            return RunSummary()

    worker = OCRWorker(
        make_config(tmp_path), [Path("/tmp/a.png")], run_service=services_of(_Capture()).run
    )

    worker.run()
    qtbot.wait(10)

    assert seen["stop_event"] is worker.stop_event
    assert seen["stop_after_file_event"] is worker.stop_after_file_event


@pytest.mark.gui
def test_ocr_worker_file_done_event_carries_the_stopped_flag(qtbot, tmp_path: Path) -> None:
    """
    Given  a pipeline that reports a file as stopped
    When   run() is invoked
    Then   the FileDone event has stopped set and is no success
    """

    class _Stopped(_DummyAppService):
        def run_selected(self, _config, _files, *, events: Callable[[RunEvent], None], **_kwargs):
            events(
                FileDone(
                    FileOutcome(
                        "/tmp/a.png",
                        "a.png",
                        FileStatus.STOPPED,
                        stopped_stage="correction",
                    ),
                    seconds=FileSeconds(),
                )
            )
            return RunSummary(stopped=("a.png",))

    worker = OCRWorker(
        make_config(tmp_path), [Path("/tmp/a.png")], run_service=services_of(_Stopped()).run
    )
    recorded = _events_of(worker)

    worker.run()
    qtbot.wait(10)

    assert [(e.outcome.status, e.outcome.stopped_stage) for e in recorded.of(FileDone)] == [
        (FileStatus.STOPPED, "correction")
    ]


@pytest.mark.gui
def test_a_run_that_raises_after_its_end_ends_the_events_once(qtbot, tmp_path: Path) -> None:
    """
    Given  a run service that says the run's end and then raises
    When   run() is invoked
    Then   the worker shows one RunFinished, not a second one of its own, and its result is the
           summary the run said
    """
    said = RunSummary(succeeded=("a.png",))

    class _RaisedAfterItsEnd:
        def run_selected(self, _config, _files, *, events: Callable[[RunEvent], None], **_kwargs):
            events(RunFinished(summary=said))
            raise RuntimeError("the log could not be written")

    worker = OCRWorker(
        make_config(tmp_path),
        [Path("/tmp/a.png")],
        run_service=services_of(_RaisedAfterItsEnd()).run,
    )
    recorded = _events_of(worker)

    worker.run()

    assert recorded.kinds() == ["RunFinished"]
    assert worker.result is said
