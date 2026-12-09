"""The run: what a queue of documents does, its progress and the notes beside it."""

from __future__ import annotations

import dataclasses
import logging
from pathlib import Path
import threading

import pytest

from teachers_teammate.application.documents import WorkedOn
from teachers_teammate.application.run import RunChecks, RunPreflight
from teachers_teammate.application.settings import SettingsService
from teachers_teammate.cli import run_cli
from teachers_teammate.cli_composition import cli_services
from teachers_teammate.domain.stages import Stage
from teachers_teammate.domain.requirements import (
    IssueKind,
    MemoryShortfall,
    RequirementIssue,
)
from teachers_teammate.gui import _dialogs, _handles, _theme
from teachers_teammate.gui import _run_controller as run_controller_module
from teachers_teammate.gui import _run_session as run_session_module
from teachers_teammate.gui._dependency_guard_dialog import DependencyGuardDialog
from teachers_teammate.gui._main_window import MainWindow
from teachers_teammate.gui._readiness_controller import ReadinessController
from teachers_teammate.gui._results_table import ResultsTable
from teachers_teammate.domain.run_events import (
    FileDone,
    FileSeconds,
    FileStarted,
    FirstToken,
    QueueReading,
    ReadingDone,
    RunFinished,
    RunStarted,
    StepSource,
    StepStarted,
    Waiting,
)
from teachers_teammate.gui.composition import build_main_window
from teachers_teammate.gui.settings import SettingsPage, SettingsResult
from teachers_teammate.messages import detail
from teachers_teammate.domain.ollama_discovery import (
    OLLAMA_DOWNLOAD_URL,
    WaitDetail,
    WaitKind,
)
from teachers_teammate.domain.run_summary import (
    FileOutcome,
    FileStatus,
    KeepAwakeState,
    RunSummary,
)
from teachers_teammate.texts import check as check_text
from teachers_teammate.texts import dialogs as dlg
from teachers_teammate.texts._types import Answer, Notice, Question, StandardButton
from teachers_teammate.texts.issues import issue_text
from teachers_teammate.texts import main_window as win_text
from teachers_teammate.texts import fixes as fixes_text
from teachers_teammate.texts import privacy as privacy_text
from teachers_teammate.texts import run as run_text
from teachers_teammate.texts.settings import WHERE_READING_MODELS
from tests.e2e._drivers import MainWindowDriver
from tests.conftest import make_config, with_settings
from tests.fakes.scripted_worker import run_settings

from ._gui_harness import (
    app_services,
    drain,
    driver,
    fake_pull_threads,
    install_scripted_settings_window,
    main_window,
    no_network_in_gui_tests,
    no_privacy_prompt,
    no_update_check,
    pretend_a_run_is_going,
    queue_entry,
    real_service,
    record_notices,
    record_update_checks,
    store_document,
    stored,
    wait_until,
    workers,
)

from tests.gui._main_window_helpers import (
    _SHORTFALL,
    _answer_questions,
    _answer_with,
    _capture_stage_run,
    _menu,
    _online_proofreading_config,
    _queue_a,
    confirm_box,
)


@pytest.mark.gui
def test_main_window_run_shows_error_for_invalid_config(
    main_window, driver, workers, monkeypatch
) -> None:
    """
    Given  a MainWindow whose config panel values raise a configuration error
    When   the Run action is triggered
    Then   a warning is shown and no worker is created
    """
    monkeypatch.setattr(
        driver.config_panel().values,
        "to_config",
        lambda: (_ for _ in ()).throw(ValueError("bad config")),
    )
    shown = record_notices(monkeypatch)

    driver.click_run()

    assert [notice.title for notice in shown] == ["Configuration error"]
    assert not workers


@pytest.mark.gui
def test_main_window_run_shows_info_when_no_files(
    qtbot, main_window, driver, workers, monkeypatch, tmp_path: Path
) -> None:
    """
    Given  a MainWindow with a valid config but no discoverable files
    When   the Run action is triggered
    Then   an information dialog is shown and processing does not start
    """
    cfg = make_config(tmp_path)
    monkeypatch.setattr(driver.config_panel().values, "to_config", lambda: cfg)
    shown = record_notices(monkeypatch)

    driver.click_run()
    qtbot.waitUntil(lambda: bool(shown), timeout=3000)

    assert [notice.title for notice in shown] == [dlg.no_files_found("").title]
    assert not workers


@pytest.mark.gui
@pytest.mark.criterion("Selective_Queue_Execution_Run_Selected_Takes_The_Selection")
def test_main_window_run_starts_worker_and_updates_ui(
    qtbot, main_window, driver, workers, monkeypatch, tmp_path: Path
) -> None:
    """
    Given  a MainWindow with valid config and queued files
    When   the Run action is triggered
    Then   a worker is started and run/stop/progress UI enters active state
    """
    cfg = make_config(tmp_path)
    monkeypatch.setattr(driver.config_panel().values, "to_config", lambda: cfg)
    first, second = tmp_path / "a.png", tmp_path / "b.txt"
    main_window.queue.set_queue(
        [queue_entry(str(first.resolve())), queue_entry(str(second.resolve()))]
    )
    driver.table().selectRow(0)

    driver.click_run()
    qtbot.waitUntil(lambda: bool(workers), timeout=3000)

    assert workers[-1].files == [first]
    assert driver.button(_handles.RUN_BUTTON).isEnabled() is False
    assert driver.button(_handles.STOP_BUTTON).isEnabled() is True
    assert driver.progress().maximum() == 1
    driver.click_stop()
    assert workers[-1].stop_after_file_event.is_set()


@pytest.mark.gui
def test_main_window_passes_its_service_to_the_worker(
    qtbot, main_window, driver, app_services, workers, monkeypatch, tmp_path: Path
) -> None:
    """
    Given  a MainWindow with its own application service
    When   a run starts the worker
    Then   the worker gets that service, so a run fills the anonymization cache the
           window's previews and exports read
    """
    cfg = make_config(tmp_path)
    monkeypatch.setattr(driver.config_panel().values, "to_config", lambda: cfg)

    main_window.queue.set_queue([queue_entry("a.png")])
    driver.table().selectRow(0)

    driver.click_run()
    qtbot.waitUntil(lambda: bool(workers), timeout=3000)

    assert workers[-1].run_service is app_services.run


@pytest.mark.gui
@pytest.mark.criterion("Selective_Queue_Execution_Run_Selected_Takes_The_Selection")
def test_main_window_run_shows_info_when_no_selection(
    qtbot, main_window, driver, workers, monkeypatch, tmp_path: Path
) -> None:
    """
    Given  a MainWindow with queued files but no selected rows
    When   the Run action is triggered
    Then   an information dialog is shown and no worker is started
    """
    cfg = make_config(tmp_path)
    monkeypatch.setattr(driver.config_panel().values, "to_config", lambda: cfg)
    shown = record_notices(monkeypatch)
    main_window.queue.set_queue([queue_entry("a.png"), queue_entry("b.txt")])

    driver.click_run()
    qtbot.waitUntil(lambda: bool(shown), timeout=3000)

    assert [notice.title for notice in shown] == [dlg.no_files_selected().title]
    assert not workers


@pytest.mark.gui
@pytest.mark.criterion("Selective_Queue_Execution_Folder_Lists_Its_Files")
def test_the_list_holds_the_files_of_sub_folders_too(main_window, driver, tmp_path: Path) -> None:
    """
    Given  a folder with a scan, and another in a sub-folder of it
    When   it is chosen as the documents folder
    Then   the list holds both
    """
    cfg = make_config(tmp_path)
    (cfg.input_dir / "9b").mkdir()
    (cfg.input_dir / "a.png").touch()
    (cfg.input_dir / "9b" / "c.png").touch()

    driver.config_panel().set_input_dir(str(cfg.input_dir))

    assert [Path(source).name for source in driver.sources()] == ["c.png", "a.png"]


@pytest.mark.gui
@pytest.mark.criterion("Selective_Queue_Execution_Folder_Lists_Its_Files")
def test_main_window_refreshes_queue_on_input_folder_change(
    main_window, driver, tmp_path: Path
) -> None:
    """
    Given  input/output fields and an input directory with supported files
    When   the input folder field is updated
    Then   the queue is refreshed immediately with discovered files
    """
    cfg = make_config(tmp_path)
    (cfg.input_dir / "a.png").touch()
    (cfg.input_dir / "b.pdf").touch()

    driver.config_panel().load_from_dict(
        {
            "input": str(cfg.input_dir),
            "output": str(cfg.output_dir),
            "recursive": False,
        }
    )
    driver.config_panel().set_input_dir(str(cfg.input_dir))

    assert driver.table().rowCount() == 2


@pytest.mark.gui
@pytest.mark.criterion("Batch_OCR_Processing_Failed_File_Does_Not_End_The_Run")
def test_a_run_whose_files_failed_asks_nothing_and_counts_them(
    main_window, driver, app_services, monkeypatch
) -> None:
    """
    Given  three files of a run that each failed
    When   the run reports them and ends
    Then   no box opens for any of them, and the bar says how many failed
    """
    shown = record_notices(monkeypatch)
    monkeypatch.setattr(app_services.documents, "load_view", lambda *_a, **_k: None)
    failed = ("a.png", "b.png", "c.png")
    main_window.queue.set_queue([queue_entry(f"/tmp/{name}", name) for name in failed])
    worker = pretend_a_run_is_going(main_window, monkeypatch)

    for name in failed:
        worker.say(
            FileDone(
                FileOutcome(
                    source_id=f"/tmp/{name}",
                    name=name,
                    status=FileStatus.FAILED,
                    error=detail("OCR failed"),
                ),
                seconds=FileSeconds(),
            )
        )
    worker.say(RunFinished(RunSummary(failed=failed)))

    assert shown == []
    assert driver.progress().format() == run_text.run_failed_count(3)


@pytest.mark.gui
def test_main_window_finished_updates_progress_and_tray(main_window, driver, monkeypatch) -> None:
    """
    Given  a MainWindow that already processed one file
    When   the run finishes with a successful summary
    Then   buttons/progress are reset and a tray notification is sent
    """
    worker = pretend_a_run_is_going(main_window, monkeypatch)
    main_window._run_session.names = ["a.png"]
    driver.progress().setRange(0, 2)
    seen: list[str] = []
    monkeypatch.setattr(main_window._tray, "showMessage", lambda *_args: seen.append("tray"))

    worker.say(RunFinished(RunSummary(succeeded=("a.png",))))

    assert driver.button(_handles.RUN_BUTTON).isEnabled() is True
    assert driver.button(_handles.STOP_BUTTON).isEnabled() is False
    assert driver.button(_handles.STOP_BUTTON).text() == "Stop"
    assert driver.progress().value() == driver.progress().maximum()
    assert "Done" in driver.progress().format()
    assert seen == ["tray"]


@pytest.mark.gui
@pytest.mark.criterion("Keep_The_Computer_Awake_No_Sleep_During_A_Run")
def test_the_awake_note_shows_during_a_run_and_warns_on_battery(
    main_window, driver, monkeypatch
) -> None:
    """
    Given  a run that holds the computer awake on battery power
    When   the keep-awake state arrives, and later the run finishes
    Then   the note and the battery warning show, and both are hidden after the run
    """
    worker = pretend_a_run_is_going(main_window, monkeypatch)
    worker.say(
        RunStarted(
            settings=run_settings(),
            keep_awake=KeepAwakeState(enabled=True, held=True, on_battery=True),
        )
    )

    assert driver.label(_handles.AWAKE_NOTE).isHidden() is False
    assert "awake" in driver.label(_handles.AWAKE_NOTE).text()
    assert driver.label(_handles.BATTERY_NOTE).isHidden() is False

    worker.say(RunFinished(RunSummary()))

    assert driver.label(_handles.AWAKE_NOTE).isHidden() is True
    assert driver.label(_handles.BATTERY_NOTE).isHidden() is True


@pytest.mark.gui
def test_the_awake_note_says_so_when_the_system_refused(main_window, driver, monkeypatch) -> None:
    """
    Given  the system did not allow staying awake
    When   the keep-awake state arrives
    Then   the note says the computer may go to sleep, and there is no battery warning
    """
    worker = pretend_a_run_is_going(main_window, monkeypatch)
    worker.say(
        RunStarted(
            settings=run_settings(),
            keep_awake=KeepAwakeState(enabled=True, held=False, on_battery=False),
        )
    )

    assert driver.label(_handles.AWAKE_NOTE).text() == run_text.AWAKE_REFUSED
    assert driver.label(_handles.BATTERY_NOTE).isHidden() is True


@pytest.mark.gui
def test_the_awake_note_does_not_blame_the_system_when_nothing_was_requested(
    main_window, driver, monkeypatch
) -> None:
    """
    Given  a computer with no way to ask for staying awake (nothing was requested)
    When   the keep-awake state arrives
    Then   the note says the app cannot do it, not that the system did not allow it
    """
    worker = pretend_a_run_is_going(main_window, monkeypatch)
    worker.say(
        RunStarted(
            settings=run_settings(),
            keep_awake=KeepAwakeState(enabled=True, held=False, available=False),
        )
    )

    text = driver.label(_handles.AWAKE_NOTE).text()
    assert text == run_text.AWAKE_UNAVAILABLE


@pytest.mark.gui
def test_no_awake_note_when_keep_awake_is_off(main_window, driver, monkeypatch) -> None:
    """
    Given  keep_awake switched off
    When   the keep-awake state arrives
    Then   no note and no battery warning are shown
    """
    worker = pretend_a_run_is_going(main_window, monkeypatch)
    worker.say(
        RunStarted(
            settings=run_settings(),
            keep_awake=KeepAwakeState(enabled=False, held=False, on_battery=True),
        )
    )

    assert driver.label(_handles.AWAKE_NOTE).isHidden() is True
    assert driver.label(_handles.BATTERY_NOTE).isHidden() is True


@pytest.mark.gui
def test_main_window_on_finished_shows_error_format(main_window, driver, monkeypatch) -> None:
    """
    Given  a MainWindow
    When   the run finishes with a failed file
    Then   progress bar format shows 'error'
    """
    worker = pretend_a_run_is_going(main_window, monkeypatch)
    seen: list[str] = []
    monkeypatch.setattr(main_window._tray, "showMessage", lambda *_args: seen.append("tray"))
    main_window._run_session.names = []
    worker.say(RunFinished(RunSummary(failed=("a.png",))))
    assert "error" in driver.progress().format().lower()


@pytest.mark.gui
def test_main_window_on_file_started_updates_progress(main_window, driver, monkeypatch) -> None:
    """
    Given  a MainWindow with steps_per_file=1
    When   the run says it starts file 2 of 3
    Then   progress value advances and format shows file index
    """
    worker = pretend_a_run_is_going(main_window, monkeypatch)
    main_window._run_session.steps_per_file = 1
    driver.progress().setRange(0, 3)
    main_window.queue.set_queue([queue_entry("a.png"), queue_entry("b.png"), queue_entry("c.png")])

    worker.say(FileStarted(Path("b.png"), 2, 3, source_id="b.png"))

    assert "2/3" in driver.progress().format()


@pytest.mark.gui
def test_the_bar_and_the_time_left_follow_the_clock(main_window, driver, monkeypatch) -> None:
    """
    Given  a run of one file whose time is estimated at 100 seconds, started at second 990 and
           proofread from second 1000 (the model loaded until then)
    When   the clock reaches second 1050 and the timer ticks
    Then   the bar stands at half of its way and the time left reads about 50 s; a second later
           both have moved on
    """
    from teachers_teammate.domain.performance_estimate import TimeRange  # noqa: PLC0415
    from teachers_teammate.gui._run_status import RunPace  # noqa: PLC0415

    clock = {"now": 1000.0}
    monkeypatch.setattr(run_controller_module.time, "monotonic", lambda: clock["now"])
    worker = pretend_a_run_is_going(main_window, monkeypatch)
    main_window._run_session.pace = RunPace(TimeRange(100.0, 100.0))
    main_window._run_session.pace.set_files(1)
    main_window._run_session.pace.set_pages(1)
    main_window.queue.set_queue([queue_entry("a.png")])
    driver.progress().setRange(0, 2)

    clock["now"] = 990.0
    worker.say(FileStarted(Path("a.png"), 1, 1, source_id="a.png"))
    clock["now"] = 1000.0
    worker.say(StepStarted(Stage.CORRECTION, StepSource.RUN, Path("a.png"), source_id="a.png"))
    clock["now"] = 1050.0
    driver.tick()

    assert driver.progress().maximum() == run_session_module.PROGRESS_RESOLUTION
    assert driver.progress().value() == 500
    assert run_text.time_left("50 s") in driver.progress().format()

    clock["now"] = 1051.0
    driver.tick()

    assert driver.progress().value() == 510
    assert run_text.time_left("49 s") in driver.progress().format()

    # An event of the run does not push the bar back to a step count.
    worker.say(ReadingDone(1, Path("a.png"), source_id="a.png"))
    assert driver.progress().value() == 510


@pytest.mark.gui
def test_the_clock_waits_for_the_first_token_of_a_local_model(
    main_window, driver, monkeypatch, stored, workers
) -> None:
    """
    Given  a run whose proofreading waits for a local Ollama server, on a document open in Check
    When   the proofreading starts, the server says it is busy with another model, and then the
           first token arrives
    Then   the bar and the strip say what the server is doing, and the run's clock starts only
           at the first token, so neither figure moves during the wait
    """
    [a] = stored("a.png")
    driver.open_document(a)
    monkeypatch.setattr(main_window._run_controller, "_start_pace", lambda *_a, **_kw: None)
    monkeypatch.setattr(main_window, "_save_settings", lambda **_kw: None)
    clock = {"now": 1000.0}
    monkeypatch.setattr(run_controller_module.time, "monotonic", lambda: clock["now"])
    main_window._run_controller.start(make_config(Path("/tmp")), [a])
    worker = workers[-1]
    main_window._run_session.waits_for_ollama = True
    worker.say(FileStarted(Path(a), 1, 1, source_id=a))

    clock["now"] = 1005.0
    worker.say(StepStarted(Stage.CORRECTION, StepSource.RUN, Path(a), source_id=a))

    assert main_window._run_session.pace._work_started_at is None

    clock["now"] = 1010.0
    worker.say(
        Waiting(WaitDetail(WaitKind.BUSY, "gemma4:e4b", "ministral-3:8b"), Path(a), source_id=a)
    )

    assert (
        check_text.RUN_WAITING_FOR_MODEL.format(other="ministral-3:8b")
        in driver.progress().format()
    )
    assert (
        check_text.RUN_WAITING_FOR_MODEL.format(other="ministral-3:8b") in driver.run_strip().text
    )
    assert main_window._run_session.pace._work_started_at is None

    clock["now"] = 1020.0
    worker.say(FirstToken(Path(a), source_id=a))

    assert main_window._run_session.pace._work_started_at == 1020.0
    assert "correcting" in driver.progress().format()
    assert "still working" not in driver.run_strip().text


@pytest.mark.gui
def test_a_wait_note_of_another_stage_goes_with_the_first_token(
    main_window, driver, monkeypatch, stored, workers
) -> None:
    """
    Given  a run that reads with a local model, which shows a loading note while it waits
    When   the first token arrives
    Then   the note is gone and the bar and the strip say what the reading says again, not what
           the proofreading says
    """
    [a] = stored("a.png")
    driver.open_document(a)
    monkeypatch.setattr(main_window._run_controller, "_start_pace", lambda *_a, **_kw: None)
    monkeypatch.setattr(main_window, "_save_settings", lambda **_kw: None)
    main_window._run_controller.start(make_config(Path("/tmp")), [a])
    worker = workers[-1]
    worker.say(FileStarted(Path(a), 1, 1, source_id=a))
    worker.say(StepStarted(Stage.OCR, StepSource.RUN, Path(a), source_id=a))

    worker.say(Waiting(WaitDetail(WaitKind.LOADING, "qwen3-vl:8b"), Path(a), source_id=a))

    assert "Loading qwen3-vl:8b" in driver.progress().format()

    worker.say(FirstToken(Path(a), source_id=a))

    assert "Loading" not in driver.progress().format()
    assert "OCR" in driver.progress().format()
    assert "Loading" not in driver.run_strip().text
    assert main_window._run_session.pace._work_started_at is not None


@pytest.mark.gui
def test_a_run_without_a_local_model_starts_its_clock_at_the_stage(
    main_window, driver, monkeypatch, stored, workers
) -> None:
    """
    Given  a run that does not proofread on a local server
    When   a stage of its file starts
    Then   the clock starts there, so a run that never waits for a model is not held back
    """
    [a] = stored("a.png")
    driver.open_document(a)
    monkeypatch.setattr(main_window._run_controller, "_start_pace", lambda *_a, **_kw: None)
    monkeypatch.setattr(main_window, "_save_settings", lambda **_kw: None)
    clock = {"now": 1000.0}
    monkeypatch.setattr(run_controller_module.time, "monotonic", lambda: clock["now"])
    main_window._run_controller.start(make_config(Path("/tmp")), [a])
    worker = workers[-1]
    worker.say(FileStarted(Path(a), 1, 1, source_id=a))

    clock["now"] = 1005.0
    worker.say(StepStarted(Stage.CORRECTION, StepSource.RUN, Path(a), source_id=a))

    assert main_window._run_session.pace._work_started_at == 1005.0


@pytest.mark.gui
def test_the_reading_pass_says_which_file_it_reads_and_keeps_the_bar(
    main_window, driver, monkeypatch
) -> None:
    """
    Given  a MainWindow of a two-step run over three files
    When   the reading pass reads file 2 of 3
    Then   the progress line names that file as read first, and the bar has not moved
    """
    worker = pretend_a_run_is_going(main_window, monkeypatch)
    main_window._run_session.steps_per_file = 2
    driver.progress().setRange(0, 6)
    driver.progress().setValue(0)
    main_window.queue.set_queue([queue_entry("a.png"), queue_entry("b.png"), queue_entry("c.png")])

    worker.say(QueueReading(Path("b.png"), 2, 3, source_id="b.png"))

    assert "[2/3] b.png" in driver.progress().format()
    assert check_text.PROGRESS_READING_FIRST in driver.progress().format()
    assert driver.progress().value() == 0


@pytest.mark.gui
def test_main_window_on_ocr_done_updates_progress_in_two_step(
    main_window, driver, monkeypatch
) -> None:
    """
    Given  a MainWindow with steps_per_file=2
    When   the run says it read file 1 of 2
    Then   progress value advances to 1 and format mentions correcting
    """
    worker = pretend_a_run_is_going(main_window, monkeypatch)
    main_window._run_session.steps_per_file = 2
    driver.progress().setRange(0, 4)
    main_window.queue.set_queue([queue_entry("a.png"), queue_entry("b.png")])
    worker.say(FileStarted(Path("a.png"), 1, 2, source_id="a.png"))

    worker.say(ReadingDone(1, Path("a.png"), source_id="a.png"))

    assert driver.progress().value() == 1
    assert "correct" in driver.progress().format().lower()


@pytest.mark.gui
def test_stage_run_warns_on_config_error(main_window, driver, monkeypatch) -> None:
    """
    Given  the config panel values cannot build a Config
    When   start_stage is invoked
    Then   a warning dialog is shown and no worker starts
    """
    from unittest.mock import patch  # noqa: PLC0415

    monkeypatch.setattr(
        driver.config_panel().values,
        "to_config",
        lambda: (_ for _ in ()).throw(ValueError("bad config")),
    )
    started: list = []
    monkeypatch.setattr(main_window._run_controller, "start", lambda *a, **k: started.append(a))

    shown = record_notices(monkeypatch)
    main_window._run_start.start_stage(["/tmp/a.png"], "ocr")

    assert [notice.title for notice in shown] == ["Configuration error"]
    assert started == []


@pytest.mark.gui
def test_stage_run_force_runs_correction_when_checkbox_disabled(
    main_window, driver, app_services, monkeypatch
) -> None:
    """
    Given  correction is disabled in the config
    When   start_stage is invoked for the correction stage (right-click)
    Then   the stage runs anyway with a config where correction_enabled is forced True
    """
    cfg = make_config(Path("/tmp"), correction_enabled=False)
    _queue_a(main_window)
    monkeypatch.setattr(driver.config_panel().values, "to_config", lambda: cfg)
    captured: list = []
    monkeypatch.setattr(
        app_services.commands,
        "invalidate_from_stage",
        lambda config, **k: captured.append(config) or (),
    )
    started: list = []
    monkeypatch.setattr(main_window._run_controller, "start", lambda *a, **k: started.append(a))

    main_window._run_start.start_stage(["/tmp/a.png"], "correction")
    wait_until(lambda: bool(started))

    assert captured and captured[0].proofreading.enabled is True
    assert started  # worker started despite the checkbox being off


@pytest.mark.gui
def test_stage_run_force_runs_evaluation_when_checkbox_disabled(
    main_window, driver, app_services, monkeypatch
) -> None:
    """
    Given  evaluation is disabled in the config
    When   start_stage is invoked for the evaluation stage (right-click)
    Then   the stage runs with evaluation_enabled and correction_enabled forced True
    """
    cfg = make_config(Path("/tmp"), evaluation_enabled=False, correction_enabled=False)
    _queue_a(main_window)
    monkeypatch.setattr(driver.config_panel().values, "to_config", lambda: cfg)
    captured: list = []
    monkeypatch.setattr(
        app_services.commands,
        "invalidate_from_stage",
        lambda config, **k: captured.append(config) or (),
    )
    started: list = []
    monkeypatch.setattr(main_window._run_controller, "start", lambda *a, **k: started.append(a))

    main_window._run_start.start_stage(["/tmp/a.png"], "evaluation")
    wait_until(lambda: bool(started))

    assert captured
    assert captured[0].review.enabled is True
    assert captured[0].proofreading.enabled is True
    assert started


@pytest.mark.gui
def test_queued_files_of_an_empty_selection_is_no_file(main_window) -> None:
    """
    Given  a queue of one file
    When   the files of an empty id list, of the queued id and of no list are asked
    Then   the empty list names no file, only None names the whole queue
    """
    _queue_a(main_window)

    assert main_window._queued_files([]) == []
    assert main_window._queued_files(["/tmp/a.png"]) == [Path("/tmp/a.png")]
    assert main_window._queued_files() == [Path("/tmp/a.png")]


@pytest.mark.gui
def test_stage_run_informs_when_the_selection_is_not_in_the_queue(
    main_window, driver, app_services, monkeypatch
) -> None:
    """
    Given  selected rows that are no longer in the queue
    When   start_stage is invoked for the OCR stage
    Then   a 'Selection mismatch' dialog is shown, nothing is invalidated and no worker starts
    """
    cfg = make_config(Path("/tmp"))
    monkeypatch.setattr(driver.config_panel().values, "to_config", lambda: cfg)
    invalidated: list = []
    monkeypatch.setattr(
        app_services.commands,
        "invalidate_from_stage",
        lambda *a, **k: invalidated.append(a) or (),
    )
    started: list = []
    monkeypatch.setattr(main_window._run_controller, "start", lambda *a, **k: started.append(a))

    shown = record_notices(monkeypatch)
    main_window._run_start.start_stage(["/tmp/a.png"], "ocr")
    wait_until(lambda: bool(shown))

    assert [notice.title for notice in shown] == ["Selection mismatch"]
    assert invalidated == []
    assert started == []


@pytest.mark.gui
def test_stage_run_warns_on_invalidation_failure(
    main_window, driver, app_services, monkeypatch
) -> None:
    """
    Given  invalidate_from_stage reports failures
    When   start_stage is invoked
    Then   a warning dialog is shown and no worker starts
    """
    from unittest.mock import patch  # noqa: PLC0415

    cfg = make_config(Path("/tmp"))
    _queue_a(main_window)
    monkeypatch.setattr(driver.config_panel().values, "to_config", lambda: cfg)
    monkeypatch.setattr(
        app_services.commands,
        "invalidate_from_stage",
        lambda *a, **k: (("a.png", "locked"),),
    )
    started: list = []
    monkeypatch.setattr(main_window._run_controller, "start", lambda *a, **k: started.append(a))

    shown = record_notices(monkeypatch)
    main_window._run_start.start_stage(["/tmp/a.png"], "ocr")
    wait_until(lambda: bool(shown))

    assert [notice.title for notice in shown] == [dlg.cache_invalidation_failed(()).title]
    assert started == []


@pytest.mark.gui
def test_stage_run_starts_worker_on_success(main_window, driver, app_services, monkeypatch) -> None:
    """
    Given  invalidate_from_stage returns runnable source ids with no failures
    When   start_stage is invoked
    Then   the worker is started with those source ids
    """
    cfg = make_config(Path("/tmp"), correction_enabled=False)
    _queue_a(main_window)
    monkeypatch.setattr(driver.config_panel().values, "to_config", lambda: cfg)
    monkeypatch.setattr(
        app_services.commands,
        "invalidate_from_stage",
        lambda *a, **k: (),
    )
    started: list = []
    monkeypatch.setattr(
        main_window._run_controller,
        "start",
        lambda config, ids, _files=None: started.append((config, ids)),
    )

    main_window._run_start.start_stage(["/tmp/a.png"], "ocr")
    wait_until(lambda: bool(started))

    assert started == [(cfg, ["/tmp/a.png"])]


@pytest.mark.gui
@pytest.mark.criterion("Stage_Specific_Rerun_Later_Steps_Run_Again")
def test_ocr_rerun_does_not_run_later_stages(main_window, monkeypatch) -> None:
    """
    Given  proofreading, content review and anonymization are all enabled
    When   "Re-run Text Recognition" is chosen from the queue context menu
    Then   the run is limited to text recognition (no later stage is enabled)
    """
    cfg = make_config(
        Path("/tmp"),
        correction_enabled=True,
        evaluation_enabled=True,
        anonymization_enabled=True,
    )

    run_config = _capture_stage_run(main_window, monkeypatch, cfg, "ocr")

    assert run_config.proofreading.enabled is False
    assert run_config.review.enabled is False
    assert run_config.anonymizer.enabled is False
    assert main_window._run_session.steps_per_file == 1


@pytest.mark.gui
def test_correction_rerun_does_not_run_evaluation(main_window, monkeypatch) -> None:
    """
    Given  content review is enabled in the config
    When   "Re-run Proofreading" is chosen from the queue context menu
    Then   proofreading runs and content review is not enabled for that run
    """
    cfg = make_config(Path("/tmp"), correction_enabled=False, evaluation_enabled=True)

    run_config = _capture_stage_run(main_window, monkeypatch, cfg, "correction")

    assert run_config.proofreading.enabled is True
    assert run_config.review.enabled is False


@pytest.mark.gui
def test_ocr_rerun_keeps_panel_settings_untouched(main_window, driver, monkeypatch) -> None:
    """
    Given  proofreading is ticked in the panel
    When   text recognition is re-run from the context menu
    Then   the panel's checkboxes (and so the saved settings) are unchanged
    """
    cfg = make_config(Path("/tmp"), correction_enabled=True)
    driver.checkbox(_handles.PROOFREAD_BOX).setChecked(True)

    _capture_stage_run(main_window, monkeypatch, cfg, "ocr")

    assert driver.checkbox(_handles.PROOFREAD_BOX).isChecked() is True


@pytest.mark.gui
@pytest.mark.criterion("Service_Availability_Check_Window_And_Command_Line_Ask_The_Same")
def test_run_with_ollama_unreachable_shows_clear_message_and_does_not_start(
    qtbot, main_window, driver, workers, monkeypatch, tmp_path: Path
) -> None:
    """
    Given  Ollama is needed but not reachable
    When   Run is pressed
    Then   the dialog says Ollama is not running and offers the server address, no worker
           starts and the Run button is usable again
    """
    cfg = make_config(tmp_path)
    monkeypatch.setattr(driver.config_panel().values, "to_config", lambda: cfg)
    monkeypatch.setattr(
        RunChecks,
        "check_run_preflight",
        lambda self, config, **_kw: RunPreflight(
            ollama_unreachable=detail("Cannot connect to Ollama")
        ),
    )
    shown: list[DependencyGuardDialog] = []
    monkeypatch.setattr(DependencyGuardDialog, "exec", lambda self: shown.append(self))

    driver.click_run()
    qtbot.waitUntil(lambda: bool(shown), timeout=3000)

    dialog = shown[0]
    assert dialog.windowTitle() == win_text.RUN_BLOCKED_TITLE
    assert "Cannot connect to Ollama" in issue_text(dialog.issues[0])
    assert [a.label for a in dialog.fix_actions] == ["Find server…"]  # "Check again" is no button
    assert not workers
    assert driver.button(_handles.RUN_BUTTON).isEnabled() is True


@pytest.mark.gui
@pytest.mark.criterion("Service_Availability_Check_Window_And_Command_Line_Ask_The_Same")
def test_the_window_and_the_command_line_ask_one_check_and_name_what_it_finds(
    qtbot, main_window, driver, app_services, monkeypatch, capsys, tmp_path: Path
) -> None:
    """
    Given  one requirement check that finds the built-in reader missing
    When   Run is pressed in the window and the same services run from the command line
    Then   both ask that check and both name the missing reader
    """
    issue = RequirementIssue(IssueKind.READER_MODEL_MISSING)
    asked: list[str] = []

    def check(_self, config, **_kw) -> RunPreflight:
        asked.append(str(config.input_dir))
        return RunPreflight(stage=Stage.OCR, stage_issues=(issue,))

    monkeypatch.setattr(RunChecks, "check_run_preflight", check)
    cfg = make_config(tmp_path)
    monkeypatch.setattr(driver.config_panel().values, "to_config", lambda: cfg)
    shown: list[DependencyGuardDialog] = []
    monkeypatch.setattr(DependencyGuardDialog, "exec", lambda self: shown.append(self))
    documents = tmp_path / "documents"
    documents.mkdir()
    (documents / "scan.png").write_bytes(b"page")

    driver.click_run()
    qtbot.waitUntil(lambda: bool(shown), timeout=3000)
    code = run_cli(
        argv=["-i", str(documents), "--no-docx", "--ocr-engine", "ppocr"],
        services=cli_services(app_services),
    )

    assert code == 1
    assert len(asked) == 2
    assert [found.kind for found in shown[0].issues] == [issue.kind]
    assert issue_text(issue) in capsys.readouterr().err


@pytest.mark.gui
def test_run_checks_requirements_off_the_gui_thread(
    qtbot, main_window, driver, workers, monkeypatch, tmp_path: Path
) -> None:
    """
    Given  a requirement check that blocks until released
    When   Run is pressed
    Then   _on_run returns immediately (the GUI thread is free) and the run only
           continues after the check finished
    """
    cfg = make_config(tmp_path)
    monkeypatch.setattr(driver.config_panel().values, "to_config", lambda: cfg)
    main_window.queue.set_queue([queue_entry("/tmp/a.png", "a.png")])
    driver.table().selectRow(0)
    release = threading.Event()

    def _slow_preflight(self, config, **_kw):
        assert release.wait(timeout=5), "test never released the check"
        return RunPreflight()

    monkeypatch.setattr(RunChecks, "check_run_preflight", _slow_preflight)

    driver.click_run()

    assert not workers  # still checking
    assert driver.button(_handles.RUN_BUTTON).isEnabled() is False
    release.set()
    qtbot.waitUntil(lambda: bool(workers), timeout=3000)


@pytest.mark.gui
def test_run_shows_unmet_stage_requirement_dialog(
    qtbot, main_window, driver, workers, monkeypatch, tmp_path: Path
) -> None:
    """
    Given  a stage whose requirements are not met
    When   Run is pressed
    Then   the dependency guard dialog is shown and no worker starts
    """
    cfg = make_config(tmp_path)
    monkeypatch.setattr(driver.config_panel().values, "to_config", lambda: cfg)
    monkeypatch.setattr(
        RunChecks,
        "check_run_preflight",
        lambda self, config, **_kw: RunPreflight(
            stage="correction",
            stage_issues=(RequirementIssue(IssueKind.MODEL_MISSING),),
        ),
    )
    shown: list[str] = []
    monkeypatch.setattr(
        DependencyGuardDialog, "exec", lambda self: shown.append(self.windowTitle())
    )

    driver.click_run()
    qtbot.waitUntil(lambda: bool(shown), timeout=3000)

    assert shown == [win_text.RUN_BLOCKED_TITLE]
    assert not workers


@pytest.mark.gui
def test_insufficient_memory_runs_anyway_only_when_the_user_says_so(
    qtbot, main_window, driver, workers, monkeypatch, tmp_path: Path
) -> None:
    """
    Given  a run whose models do not fit the memory that is free now
    When   the user presses "Run anyway" in the warning
    Then   the run continues (a worker starts) — the warning is not a refusal
    """
    cfg = make_config(tmp_path)
    monkeypatch.setattr(driver.config_panel().values, "to_config", lambda: cfg)
    monkeypatch.setattr(
        RunChecks,
        "check_run_preflight",
        lambda self, config, **_kw: RunPreflight(memory_shortfall=_SHORTFALL),
    )
    asked = _answer_questions(monkeypatch, yes=True)
    main_window.queue.set_queue([queue_entry(str(tmp_path / "a.png"), "a.png")])
    driver.table().selectRow(0)

    driver.click_run()
    qtbot.waitUntil(lambda: bool(workers), timeout=3000)

    assert asked[0].title == dlg.not_enough_memory(_SHORTFALL).title
    assert asked[0].body == dlg.memory_shortfall_text(_SHORTFALL)
    assert asked[0].choices[0].label == "Run anyway"
    # Enter must not start a run that could swap: the default is the platform's Cancel.
    assert asked[0].choices[1].standard is StandardButton.CANCEL
    assert asked[0].choices[1].default is True


@pytest.mark.gui
def test_cancelling_the_memory_warning_does_not_start_the_run(
    qtbot, main_window, driver, workers, monkeypatch, tmp_path: Path
) -> None:
    """
    Given  the same memory warning
    When   the user presses "Cancel" (the default button)
    Then   no run starts and the Run button is usable again
    """
    cfg = make_config(tmp_path)
    monkeypatch.setattr(driver.config_panel().values, "to_config", lambda: cfg)
    monkeypatch.setattr(
        RunChecks,
        "check_run_preflight",
        lambda self, config, **_kw: RunPreflight(memory_shortfall=_SHORTFALL),
    )
    asked = _answer_questions(monkeypatch, yes=False)
    main_window.queue.set_queue([queue_entry(str(tmp_path / "a.png"), "a.png")])
    driver.table().selectRow(0)

    driver.click_run()
    qtbot.waitUntil(lambda: bool(asked), timeout=3000)
    assert not workers
    assert driver.button(_handles.RUN_BUTTON).isEnabled() is True


@pytest.mark.gui
def test_run_refuses_online_ocr_with_an_explanation(
    qtbot, main_window, driver, workers, monkeypatch, tmp_path: Path
) -> None:
    """
    Given  a preflight that refuses text recognition (e.g. an Ollama cloud model)
    When   Run is pressed
    Then   the reason is shown with a way to choose another model, no worker starts and Run
           is usable again
    """
    cfg = make_config(tmp_path)
    monkeypatch.setattr(driver.config_panel().values, "to_config", lambda: cfg)
    monkeypatch.setattr(
        RunChecks,
        "check_run_preflight",
        lambda self, config, **_kw: RunPreflight(ocr_not_allowed="Runs on Ollama's servers."),
    )
    shown: list[DependencyGuardDialog] = []
    monkeypatch.setattr(DependencyGuardDialog, "exec", lambda self: shown.append(self))

    driver.click_run()
    qtbot.waitUntil(lambda: bool(shown), timeout=3000)

    assert "Runs on Ollama's servers." in issue_text(shown[0].issues[0])
    assert [a.label for a in shown[0].fix_actions] == [fixes_text.CHOOSE_MODEL]
    assert not workers
    assert driver.button(_handles.RUN_BUTTON).isEnabled() is True


@pytest.mark.gui
def test_run_with_text_files_in_the_input_folder_is_refused(
    qtbot, main_window, driver, workers, monkeypatch, tmp_path: Path
) -> None:
    """
    Given  text files switched on with the output folder being the input folder
    When   Run is pressed
    Then   the reason and where to change it are shown, no check or worker starts, and
           Run stays usable
    """
    cfg = make_config(tmp_path, output_dir=tmp_path / "input", text_enabled=True)
    monkeypatch.setattr(driver.config_panel().values, "to_config", lambda: cfg)
    preflight: list[object] = []
    monkeypatch.setattr(
        RunChecks,
        "check_run_preflight",
        lambda self, config: preflight.append(config) or RunPreflight(),
    )
    shown = record_notices(monkeypatch)

    driver.click_run()

    assert shown[0].title == "Choose another output folder"
    assert "next run would read them as new documents" in shown[0].body
    assert "Results" in shown[0].body
    assert preflight == []
    assert not workers
    assert driver.button(_handles.RUN_BUTTON).isEnabled() is True


@pytest.mark.gui
def test_local_run_starts_without_a_privacy_question(
    qtbot, main_window, confirm_box, tmp_path: Path
) -> None:
    """
    Given  a run where everything stays on this computer
    When   the data flow is confirmed
    Then   the run continues straight away and nothing is asked
    """
    started: list[int] = []

    main_window._run_start._confirm_data_flow_then(make_config(tmp_path), lambda: started.append(1))

    assert started == [1]
    assert confirm_box.texts == []


@pytest.mark.gui
def test_online_run_asks_first_and_cancel_stops_it(
    qtbot, main_window, confirm_box, tmp_path: Path
) -> None:
    """
    Given  proofreading on an online service
    When   the user is asked and presses Cancel
    Then   the question names the step and says names are as written, and the run does not
           start
    """
    confirm_box.clicks = "Cancel"
    started: list[int] = []

    main_window._run_start._confirm_data_flow_then(
        _online_proofreading_config(tmp_path), lambda: started.append(1)
    )

    assert started == []
    assert "Proofreading" in confirm_box.texts[0]
    assert "Online service (OpenAI (ChatGPT))" in confirm_box.texts[0]
    assert privacy_text.NAMES_AS_WRITTEN in confirm_box.texts[0]
    assert privacy_text.REMOVE_PERSONAL_INFO in confirm_box.texts[0]


@pytest.mark.gui
def test_online_run_continues_and_is_asked_again_by_default(
    qtbot, main_window, confirm_box, tmp_path: Path
) -> None:
    """
    Given  an online run the user confirms without ticking "don't ask again"
    When   the same run is started twice
    Then   it continues both times and is asked both times
    """
    started: list[int] = []
    cfg = _online_proofreading_config(tmp_path)

    main_window._run_start._confirm_data_flow_then(cfg, lambda: started.append(1))
    main_window._run_start._confirm_data_flow_then(cfg, lambda: started.append(1))

    assert started == [1, 1]
    assert len(confirm_box.texts) == 2


@pytest.mark.gui
@pytest.mark.criterion("Remember_Sending_Answers_For_Exactly_These_Settings")
def test_dont_ask_again_applies_only_to_the_same_data_flow(
    qtbot, main_window, confirm_box, tmp_path: Path
) -> None:
    """
    Given  an online run confirmed with "don't ask again"
    When   the same run starts again, then a run that also reviews online
    Then   the first is not asked, the changed one is
    """
    confirm_box.remember = True
    started: list[int] = []
    cfg = _online_proofreading_config(tmp_path)

    main_window._run_start._confirm_data_flow_then(cfg, lambda: started.append(1))
    asked_before = len(confirm_box.texts)
    main_window._run_start._confirm_data_flow_then(cfg, lambda: started.append(2))
    main_window._run_start._confirm_data_flow_then(
        with_settings(cfg, evaluation_enabled=True, evaluate_provider="openai"),
        lambda: started.append(3),
    )

    assert started == [1, 2, 3]
    assert asked_before == 1
    assert len(confirm_box.texts) == 2


@pytest.mark.gui
@pytest.mark.criterion("Remember_Sending_Answers_Listed_And_Asked_Again")
def test_taking_back_the_answer_in_privacy_settings_asks_again(
    qtbot, main_window, confirm_box, tmp_path: Path, monkeypatch
) -> None:
    """
    Given  an online run confirmed with "don't ask again"
    When   the user opens Settings → Privacy, presses "Ask again for all" and OK
    Then   the page opens on the sending tab, and the same run is asked about again
    """
    from PySide6.QtWidgets import QDialog  # noqa: PLC0415

    from teachers_teammate.application.anonymization import AnonymizationService  # noqa: PLC0415
    from teachers_teammate.gui.settings import SettingsWindow  # noqa: PLC0415
    from teachers_teammate.gui.settings._page import FOCUS_SENDING  # noqa: PLC0415

    confirm_box.remember = True
    cfg = _online_proofreading_config(tmp_path)
    main_window._run_start._confirm_data_flow_then(cfg, lambda: None)
    main_window._run_start._confirm_data_flow_then(cfg, lambda: None)
    assert len(confirm_box.texts) == 1

    opened_on: list[str] = []

    def fake_exec(window: SettingsWindow) -> QDialog.DialogCode:
        page = window.page(SettingsPage.PRIVACY)
        tabs = page.rules().tabs()
        opened_on.append(tabs.tabText(tabs.currentIndex()))
        page.sending_tab()._forget_all_btn.click()
        window.accept()
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(SettingsWindow, "exec", fake_exec)
    monkeypatch.setattr(main_window, "_save_settings", lambda **_kw: None)
    # No spaCy here: the page's model discovery answers with nothing.
    monkeypatch.setattr(AnonymizationService, "list_installed_spacy_models", lambda _self: [])
    main_window.open_settings(SettingsPage.PRIVACY, focus=FOCUS_SENDING)
    main_window._run_start._confirm_data_flow_then(cfg, lambda: None)

    assert opened_on == [privacy_text.PAGE_TAB_SENDING]
    assert len(confirm_box.texts) == 2


@pytest.mark.gui
def test_a_remembered_answer_is_kept_with_a_readable_summary(
    qtbot, main_window, confirm_box, tmp_path: Path
) -> None:
    """
    Given  an online run confirmed with "don't ask again"
    When   the remembered answers are read
    Then   the answer carries a sentence naming the step and the service, which Privacy Settings
           lists
    """
    confirm_box.remember = True

    main_window._run_start._confirm_data_flow_then(
        _online_proofreading_config(tmp_path), lambda: None
    )

    [entry] = main_window.acknowledgements().remembered()
    assert entry.summary.startswith("Proofreading: Online service (OpenAI")
    assert privacy_text.NAMES_SENT_AS_WRITTEN in entry.summary


@pytest.mark.gui
def test_the_settings_menu_has_one_privacy_entry(qtbot, main_window) -> None:
    """
    Given  the main window
    When   the Settings menu is read
    Then   it has "Privacy…" and neither the old "Anonymizer Settings…" nor the separate
           "Ask Before Sending Data Away Again" entry
    """
    entries = [a.text() for a in _menu(main_window, "Settings").actions()]

    assert "Privacy\u2026" in entries
    assert "Anonymizer Settings\u2026" not in entries
    assert "Ask Before Sending Data Away Again" not in entries


@pytest.mark.gui
def test_online_ocr_engine_in_saved_settings_is_announced(
    qtbot, monkeypatch, tmp_path: Path
) -> None:
    """
    Given  a settings file from an older version that names an online OCR engine
    When   the window loads it
    Then   the teacher is told the engine was replaced, instead of it changing silently
    """
    config_path = tmp_path / "ocr.toml"
    config_path.write_text('ocr_engine = "openai"\nocr_model = "gpt-4o"\n', encoding="utf-8")
    shown = record_notices(monkeypatch)
    monkeypatch.setattr(ReadinessController, "start_check", lambda self, **_kw: None)
    monkeypatch.setattr(SettingsService, "resolve_config_path", lambda self, _: config_path)

    win = build_main_window(app_service=real_service())
    qtbot.addWidget(win)

    assert shown and shown[0].title == dlg.text_recognition_changed_online("", "", []).title
    assert "openai" in shown[0].body
    assert "ollama" in shown[0].body


@pytest.mark.gui
@pytest.mark.parametrize(("old", "name"), [("tesseract", "Tesseract"), ("paddleocr", "PaddleOCR")])
def test_a_removed_local_engine_in_saved_settings_is_announced(
    qtbot, monkeypatch, tmp_path: Path, old: str, name: str
) -> None:
    """
    Given  a settings file from an older version that names Tesseract or PaddleOCR
    When   the window loads it
    Then   the teacher is told, once, that the built-in reader replaced it and where to
           download it (31 MB), and the panel uses the reader
    """
    config_path = tmp_path / "ocr.toml"
    config_path.write_text(f'ocr_engine = "{old}"\n', encoding="utf-8")
    shown = record_notices(monkeypatch)
    monkeypatch.setattr(ReadinessController, "start_check", lambda self, **_kw: None)
    monkeypatch.setattr(SettingsService, "resolve_config_path", lambda self, _: config_path)

    win = build_main_window(app_service=real_service())
    qtbot.addWidget(win)

    assert [notice.title for notice in shown] == [dlg.text_recognition_changed_retired("").title]
    text = shown[0].body
    assert f"used {name} for text recognition" in text
    assert "built-in reader" in text and "31 MB" in text
    assert WHERE_READING_MODELS in text
    assert MainWindowDriver(win).config_panel().values["ocr_engine"] == "ppocr"


@pytest.mark.gui
def test_local_ocr_engine_in_saved_settings_is_not_announced(
    qtbot, monkeypatch, tmp_path: Path
) -> None:
    """
    Given  a settings file that names a local OCR engine
    When   the window loads it
    Then   no notice is shown
    """
    config_path = tmp_path / "ocr.toml"
    config_path.write_text('ocr_engine = "ppocr"\n', encoding="utf-8")
    shown = record_notices(monkeypatch)
    monkeypatch.setattr(ReadinessController, "start_check", lambda self, **_kw: None)
    monkeypatch.setattr(SettingsService, "resolve_config_path", lambda self, _: config_path)

    qtbot.addWidget(build_main_window(app_service=real_service()))

    assert dlg.text_recognition_changed_retired("").title not in [notice.title for notice in shown]


@pytest.mark.gui
def test_an_unusable_saved_value_is_logged_not_shown_as_a_dialog(
    qtbot, monkeypatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """
    Given  a settings file with a usable setting and a value its key cannot take (a text for
           a switch)
    When   the window loads it
    Then   the log says which setting was not used, in a sentence, and no dialog interrupts
    """
    config_path = tmp_path / "ocr.toml"
    config_path.write_text('language = "German"\ndebug = "false"\n', encoding="utf-8")
    shown = record_notices(monkeypatch)
    monkeypatch.setattr(ReadinessController, "start_check", lambda self, **_kw: None)
    monkeypatch.setattr(SettingsService, "resolve_config_path", lambda self, _: config_path)

    with caplog.at_level(logging.INFO, logger="teachers_teammate.gui._settings_file"):
        win = build_main_window(app_service=real_service())
        qtbot.addWidget(win)

    assert shown == []
    log = "\n".join(record.getMessage() for record in caplog.records)
    assert "the saved setting 'debug' was not used as written (value_ignored)" in log
    assert "Traceback" not in log and "ValueError" not in log


@pytest.mark.gui
def test_stage_rerun_with_unmet_requirement_keeps_the_cached_results(
    main_window, driver, app_services, workers, monkeypatch, tmp_path: Path
) -> None:
    """
    Given  Ollama is not running
    When   "Re-run Proofreading" is chosen from the queue context menu
    Then   the dialog that says the run can't start is shown and the cache is left untouched
    """
    cfg = make_config(tmp_path)
    monkeypatch.setattr(driver.config_panel().values, "to_config", lambda: cfg)
    monkeypatch.setattr(
        RunChecks,
        "check_run_preflight",
        lambda self, config, **_kw: RunPreflight(
            ollama_unreachable=detail("Cannot connect to Ollama")
        ),
    )
    invalidated: list = []
    monkeypatch.setattr(
        app_services.commands,
        "invalidate_from_stage",
        lambda *a, **k: invalidated.append(a) or (),
    )
    shown: list[str] = []
    monkeypatch.setattr(
        DependencyGuardDialog, "exec", lambda self: shown.append(self.windowTitle())
    )

    main_window._run_start.start_stage(["/tmp/a.png"], "correction")
    wait_until(lambda: bool(shown))

    assert shown == [win_text.RUN_BLOCKED_TITLE]
    assert invalidated == []
    assert not workers


@pytest.mark.gui
def test_run_pressed_while_requirements_are_checked_starts_nothing_twice(
    qtbot, main_window, driver, workers, monkeypatch, tmp_path: Path
) -> None:
    """
    Given  a requirement check that is still in flight
    When   a right-click re-run is requested and Run is pressed again
    Then   both are refused, and only the first run starts a worker once the check ended
    """
    cfg = make_config(tmp_path)
    monkeypatch.setattr(driver.config_panel().values, "to_config", lambda: cfg)
    main_window.queue.set_queue([queue_entry("/tmp/a.png", "a.png")])
    driver.table().selectRow(0)
    release = threading.Event()
    checks: list[int] = []

    def _slow_preflight(self, config, **_kw):
        checks.append(1)
        assert release.wait(timeout=5), "test never released the check"
        return RunPreflight()

    monkeypatch.setattr(RunChecks, "check_run_preflight", _slow_preflight)
    busy = record_notices(monkeypatch)

    driver.click_run()
    main_window._run_start.start_stage(["/tmp/a.png"], "ocr")
    main_window._run_start.start()  # the button is disabled; the guard behind it holds too

    assert [notice.title for notice in busy] == ["Please wait"]
    release.set()
    qtbot.waitUntil(lambda: bool(workers), timeout=3000)
    drain(qtbot)  # no check is in flight any more, so no second worker can start
    assert len(workers) == 1
    assert len(checks) == 1


@pytest.mark.gui
def test_stage_rerun_is_refused_while_a_worker_runs(
    main_window, driver, app_services, monkeypatch, tmp_path: Path
) -> None:
    """
    Given  a worker that is running
    When   a right-click re-run is requested
    Then   the user is told to wait; no check runs and the cache is untouched
    """
    cfg = make_config(tmp_path)
    monkeypatch.setattr(driver.config_panel().values, "to_config", lambda: cfg)
    pretend_a_run_is_going(main_window, monkeypatch)
    invalidated: list = []
    monkeypatch.setattr(
        app_services.commands,
        "invalidate_from_stage",
        lambda *a, **k: invalidated.append(a) or (),
    )
    busy = record_notices(monkeypatch)

    main_window._run_start.start_stage(["/tmp/a.png"], "ocr")

    assert [notice.title for notice in busy] == ["Please wait"]
    assert invalidated == []
    assert main_window._run_start.preflight_running is False


@pytest.mark.gui
def test_the_run_start_question_does_not_start_when_the_proofreading_cannot_be_dropped(
    main_window, app_services, monkeypatch, tmp_path: Path
) -> None:
    """
    Given  a run-start question answered with *Proofread again*
    When   the cache of that document cannot be invalidated
    Then   the failure is shown and the run does not start
    """
    cfg = make_config(tmp_path)
    _answer_with(monkeypatch, index=1)
    shown: list[object] = []
    started: list[bool] = []
    monkeypatch.setattr(
        app_services.commands,
        "invalidate_from_stage",
        lambda *_a, **_k: (("a.png", "denied"),),
    )
    monkeypatch.setattr(_dialogs, "notify", lambda _parent, notice: shown.append(notice))

    main_window._run_start._confirm_teacher_work_then(
        cfg,
        WorkedOn(kept_stale=(Path("/in/a.png"),), unanswered=(Path("/in/a.png"),)),
        lambda: started.append(True),
    )

    assert len(shown) == 1
    assert started == []


@pytest.mark.gui
def test_the_run_start_question_names_a_document_by_its_resolved_path(
    main_window, app_services, monkeypatch, tmp_path: Path
) -> None:
    """
    Given  a document listed through a symbolic link, so that its path is not its resolved one
    When   the run-start question is answered with *Proofread again*
    Then   the cache is asked about the resolved path, the id the queue is keyed by
    """
    real = tmp_path / "real"
    real.mkdir()
    (tmp_path / "link").symlink_to(real, target_is_directory=True)
    listed = tmp_path / "link" / "a.png"
    cfg = make_config(tmp_path)
    _answer_with(monkeypatch, index=1)
    asked_for: list[list[str]] = []
    monkeypatch.setattr(
        app_services.commands,
        "invalidate_from_stage",
        lambda _cfg, *, files, stage: (
            asked_for.append([str(file.resolve()) for file in files]) or ()
        ),
    )

    main_window._run_start._confirm_teacher_work_then(
        cfg,
        WorkedOn(kept_stale=(listed,), unanswered=(listed,)),
        lambda: None,
    )

    assert asked_for == [[str(listed.resolve())]]
    assert str(listed) != str(listed.resolve())


@pytest.mark.gui
@pytest.mark.criterion("Keep_Worked_On_Corrections_Run_Asks_Once")
def test_the_corrections_of_no_stored_answer_are_dropped_once_the_teacher_went_on(
    main_window, app_services, monkeypatch, tmp_path: Path
) -> None:
    """
    Given  a run-start question about corrections that belong to no stored proofreading
    When   it is answered with *Continue*, and, in another run, cancelled
    Then   they are dropped only for the answered one, so the question does not come back
    """
    cfg = make_config(tmp_path)
    dropped: list[list[Path]] = []
    monkeypatch.setattr(
        app_services.commands,
        "drop_unbound_corrections",
        lambda _cfg, *, files: dropped.append(list(files)),
    )
    worked_on = WorkedOn(unbound=(Path("/in/a.png"),))

    _answer_with(monkeypatch, cancel=True)
    main_window._run_start._confirm_teacher_work_then(cfg, worked_on, lambda: None)
    assert dropped == []

    _answer_with(monkeypatch)
    main_window._run_start._confirm_teacher_work_then(cfg, worked_on, lambda: None)
    assert dropped == [[Path("/in/a.png")]]


@pytest.mark.gui
@pytest.mark.criterion("Stage_Specific_Rerun_Asks_Before_Replacing_My_Work")
def test_rerunning_the_recognition_also_asks_for_corrections_without_a_transcription(
    main_window, monkeypatch, tmp_path: Path
) -> None:
    """
    Given  a document whose corrections the teacher worked on, and no fixed transcription
    When   *Re-run Text Recognition* is asked for
    Then   the question names it, because the new reading removes those corrections too
    """
    cfg = make_config(tmp_path)
    asked: list[Question] = []
    monkeypatch.setattr(_dialogs, "ask", lambda _parent, question: asked.append(question) or False)

    main_window._run_start._confirm_rerun_then(
        cfg, ["/in/a.png"], "ocr", WorkedOn(worked_on=(Path("/in/a.png"),)), None
    )

    assert asked[0].title == "Read again?"
    assert "a.png" in asked[0].body
    assert "corrections" in asked[0].body


@pytest.mark.gui
def test_a_rerun_does_not_go_ahead_when_what_was_worked_on_is_unknown(
    main_window, monkeypatch, tmp_path: Path
) -> None:
    """
    Given  a re-run whose look at the teacher's work failed
    When   the answer arrives
    Then   nothing is invalidated, and the teacher is told why
    """
    cfg = make_config(tmp_path)
    shown: list[object] = []
    ran: list[str] = []
    monkeypatch.setattr(_dialogs, "notify", lambda _parent, notice: shown.append(notice))
    monkeypatch.setattr(
        main_window._run_start, "_invalidate_and_run", lambda *_a: ran.append("run")
    )

    main_window._run_start._confirm_rerun_then(
        cfg, ["/in/a.png"], "correction", None, OSError("disk")
    )

    assert ran == []
    assert len(shown) == 1


@pytest.mark.gui
@pytest.mark.criterion("Mark_Document_Checked_Mark_Shows_In_The_List")
def test_the_queue_shows_the_checked_mark_when_it_is_loaded(
    main_window, driver, monkeypatch, stored
) -> None:
    """
    Given  a document the teacher marked as checked in an earlier session
    When   the queue is built again from the folder
    Then   the Checked column says so, without a run or an edit in between
    """
    [source_id] = stored("page.png", raw="raw text", corrected="corr")
    driver.table().selectRow(0)
    driver.open_document(source_id)
    driver.button(_handles.CHECKED_BUTTON).click()
    monkeypatch.setattr(main_window, "_scan_input_files", lambda: [Path(source_id)])

    main_window._refresh_queue_from_inputs()

    assert driver.table().item(0, ResultsTable._COL_CHECKED).text() == "Checked"
    assert main_window.queue.checked_source_ids() == [source_id]


@pytest.mark.gui
def test_a_run_asks_about_the_teachers_work(main_window, driver, monkeypatch, stored) -> None:
    """
    Given  a queue of documents with one selected
    When   Run is pressed
    Then   its requirement check is told to look for the work the teacher did
    """
    stored("a.png")
    driver.table().selectRow(0)
    captured: dict = {}
    monkeypatch.setattr(
        main_window._run_start,
        "_check_requirements_then",
        lambda _config, _on_ready, **kwargs: captured.update(kwargs),
    )

    driver.click_run()

    assert captured["ask_about_work"] is True
