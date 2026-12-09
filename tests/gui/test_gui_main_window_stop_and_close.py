"""Stopping a run and closing the window: what asks, what waits, what is kept."""

from __future__ import annotations

from pathlib import Path

import pytest

from teachers_teammate.application.documents import QueueEntry, StageState
from teachers_teammate.gui import _dialogs, _handles, _theme
from teachers_teammate.gui import _run_controller as run_controller_module
from teachers_teammate.gui import _run_session as run_session_module
from teachers_teammate.domain.run_events import (
    FileDone,
    FileSeconds,
    FileStarted,
    RunFinished,
    StepSource,
    StepStarted,
)
from teachers_teammate.domain.stages import Stage
from teachers_teammate.domain.run_summary import (
    FileOutcome,
    FileStatus,
    KeepAwakeState,
    RunSummary,
)
from teachers_teammate.texts import dialogs as dlg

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

from tests.fakes.scripted_worker import Hold

from tests.gui._main_window_helpers import (
    _SpontaneousClose,
)


@pytest.mark.gui
@pytest.mark.criterion("Stop_A_Run_First_Click_Finishes_The_File")
def test_main_window_stop_is_a_two_step_button(main_window, driver, monkeypatch) -> None:
    """
    Given  a run that is going
    When   Stop is clicked once and then again
    Then   the first click only asks to stop after this document and turns the button into
           "Stop now"; the second sets the worker's stop_event and disables the button
    """
    worker = pretend_a_run_is_going(main_window, monkeypatch)
    assert driver.button(_handles.STOP_BUTTON).text() == "Stop"

    driver.click_stop()

    assert worker.stop_after_file_event.is_set() is True
    assert worker.stop_event.is_set() is False
    assert driver.button(_handles.STOP_BUTTON).text() == "Stop now"
    assert driver.button(_handles.STOP_BUTTON).isEnabled() is True

    driver.click_stop()

    assert worker.stop_event.is_set() is True
    assert driver.button(_handles.STOP_BUTTON).isEnabled() is False
    assert "Stopping" in driver.progress().format()


@pytest.mark.gui
def test_main_window_progress_says_it_stops_after_this_document(
    main_window, driver, monkeypatch
) -> None:
    """
    Given  a run that has begun a file's turn
    When   Stop is clicked once and the next phase changes the progress text
    Then   the text keeps the note that the run stops after this document
    """
    worker = pretend_a_run_is_going(main_window, monkeypatch)
    source = "/tmp/a.png"
    worker.play(
        FileStarted(Path(source), 1, 3, source_id=source),
        Hold(),
        StepStarted(Stage.OCR, StepSource.RUN, Path(source), source_id=source),
    )
    wait_until(lambda: worker.held)

    driver.click_stop()
    worker.resume()
    wait_until(lambda: worker.done)

    assert driver.progress().format() == "[1/3] a.png — OCR… — stopping after this document"


@pytest.mark.gui
def test_a_stopped_file_opens_no_error_dialog_and_shows_where_it_stopped(
    main_window, driver, app_services, monkeypatch
) -> None:
    """
    Given  a queued scan whose recognition is running when the run is stopped
    When   the run says it is stopped
    Then   no "Processing error" dialog opens, the recognition cell says "stopped", and the
           row is neither green nor red
    """
    shown = record_notices(monkeypatch)
    monkeypatch.setattr(app_services.documents, "load_view", lambda *_a, **_k: None)
    source = "/tmp/scan.png"
    main_window.queue.set_queue([queue_entry(source, "scan.png")])
    main_window.queue.mark_processing(source)

    worker = pretend_a_run_is_going(main_window, monkeypatch)
    worker.say(
        FileDone(
            FileOutcome(
                source_id=source,
                name="scan.png",
                status=FileStatus.STOPPED,
                stopped_stage="ocr",
            ),
            seconds=FileSeconds(),
        )
    )

    assert shown == []
    assert driver.table().item(0, 1).text() == "stopped"
    assert "Stopped before the text was read." in driver.table().item(0, 1).toolTip()
    assert driver.table().item(0, 0).background().color().name() == _theme.ROW_NEUTRAL


@pytest.mark.gui
def test_a_stopped_file_keeps_the_tick_of_the_step_that_finished(
    main_window, driver, app_services, monkeypatch
) -> None:
    """
    Given  a file whose text was read, then proofreading was cut short by "Stop now"
    When   the run says it is stopped, carrying the stored text
    Then   the recognition cell keeps its tick, the proofreading cell says "stopped", and the
           review cell stays pending
    """
    source = "/tmp/essay.png"
    monkeypatch.setattr(
        app_services.documents,
        "queue_entries",
        lambda *_a, **_k: [queue_entry(source, "essay.png", ocr=StageState.DONE)],
    )
    main_window.queue.set_queue([queue_entry(source, "essay.png")])
    main_window.queue.mark_processing(source)
    main_window.queue.mark_stage_running(source, "correction")

    worker = pretend_a_run_is_going(main_window, monkeypatch)
    worker.say(
        FileDone(
            FileOutcome(
                source_id=source,
                name="essay.png",
                status=FileStatus.STOPPED,
                stopped_stage="correction",
            ),
            seconds=FileSeconds(),
        )
    )

    table = driver.table()
    assert [table.item(0, col).text() for col in (1, 2, 3)] == ["✓", "stopped", "-"]


@pytest.mark.gui
def test_main_window_a_stopped_run_is_announced_as_stopped_not_as_an_error(
    main_window, driver, monkeypatch
) -> None:
    """
    Given  a run that was stopped after one of four documents
    When   the run finishes
    Then   the progress bar and the notification say "Stopped" with the counts, the bar is not
           filled, and nothing says "error"
    """
    worker = pretend_a_run_is_going(main_window, monkeypatch)
    main_window._run_session.names = ["a.png", "b.png"]
    driver.progress().setRange(0, 8)
    driver.progress().setValue(3)
    messages: list[str] = []
    monkeypatch.setattr(
        main_window._tray, "showMessage", lambda _title, text, *_a: messages.append(text)
    )

    worker.say(
        RunFinished(
            RunSummary(succeeded=("a.png",), stopped=("b.png",), not_started=("c.png", "d.png"))
        )
    )

    expected = "Stopped — 1 of 4 done, 1 unfinished, 2 not started"
    assert driver.progress().format() == expected
    assert messages == [expected]
    assert driver.progress().value() == 3
    assert "error" not in driver.progress().format().lower()
    assert driver.button(_handles.RUN_BUTTON).isEnabled() is True


@pytest.mark.gui
@pytest.mark.criterion("Stop_A_Run_Closing_Asks_First")
def test_closing_during_a_run_asks_and_keep_running_changes_nothing(
    main_window, monkeypatch
) -> None:
    """
    Given  a running worker and a teacher who answers "Keep running"
    When   the window's X is pressed
    Then   the close is ignored and the worker is not asked to stop
    """
    worker = pretend_a_run_is_going(main_window, monkeypatch)
    monkeypatch.setattr(main_window, "_confirm_close_during_run", lambda: False)
    event = _SpontaneousClose()

    main_window.closeEvent(event)

    assert event.ignored is True
    assert event.accepted is False
    assert worker.stop_event.is_set() is False
    assert worker.isRunning() is True


@pytest.mark.gui
def test_closing_during_a_run_stops_at_once_and_does_not_wait_for_the_run(
    main_window, monkeypatch
) -> None:
    """
    Given  a running worker and a teacher who answers "Stop and close"
    When   the window's X is pressed
    Then   the worker is asked to stop now, given only the short grace period, its signals are
           disconnected (no dialog on a hidden window) and the close is accepted
    """
    worker = pretend_a_run_is_going(main_window, monkeypatch)
    waits: list[int] = []
    messages: list[str] = []
    monkeypatch.setattr(main_window, "_confirm_close_during_run", lambda: True)
    monkeypatch.setattr(
        main_window._tray, "showMessage", lambda _title, text, *_a: messages.append(text)
    )
    monkeypatch.setattr(worker, "wait", lambda ms: waits.append(ms) or True)
    event = _SpontaneousClose()

    main_window.closeEvent(event)
    worker.say(RunFinished(RunSummary(succeeded=("a.png",))))

    assert event.accepted is True
    assert worker.stop_event.is_set() is True
    assert waits == [run_controller_module.CLOSE_GRACE_MS]
    assert run_controller_module.CLOSE_GRACE_MS <= 5000
    assert messages == []


@pytest.mark.gui
def test_closing_waits_once_for_a_worker_that_does_not_stop_in_time(
    main_window, monkeypatch
) -> None:
    """
    Given  a worker that is still running after the grace period (an online service)
    When   the window is closed
    Then   the close is accepted without a second wait, and the worker stays a live long job, so
           the running thread is not destroyed with the window
    """
    worker = pretend_a_run_is_going(main_window, monkeypatch)
    waits: list[int] = []
    messages: list[str] = []
    monkeypatch.setattr(main_window, "_confirm_close_during_run", lambda: True)
    monkeypatch.setattr(
        main_window._tray, "showMessage", lambda _title, text, *_a: messages.append(text)
    )
    monkeypatch.setattr(worker, "wait", lambda ms: waits.append(ms) or False)

    main_window.closeEvent(_SpontaneousClose())
    worker.say(RunFinished(RunSummary(succeeded=("a.png",))))

    assert waits == [run_controller_module.CLOSE_GRACE_MS]
    assert messages == []


@pytest.mark.gui
def test_closing_without_a_run_asks_nothing(main_window, monkeypatch) -> None:
    """
    Given  no running worker
    When   the window's X is pressed
    Then   no question is asked and the close is accepted
    """
    monkeypatch.setattr(
        main_window,
        "_confirm_close_during_run",
        lambda: (_ for _ in ()).throw(AssertionError("must not ask")),
    )
    event = _SpontaneousClose()

    main_window.closeEvent(event)

    assert event.accepted is True


@pytest.mark.gui
def test_a_programmatic_close_stops_the_run_without_asking(main_window, monkeypatch) -> None:
    """
    Given  a running worker
    When   the window is closed by code (not the X)
    Then   no question is asked, the run is stopped at once
    """
    worker = pretend_a_run_is_going(main_window, monkeypatch)
    monkeypatch.setattr(
        main_window,
        "_confirm_close_during_run",
        lambda: (_ for _ in ()).throw(AssertionError("must not ask")),
    )

    main_window.close()

    assert worker.stop_event.is_set() is True


@pytest.mark.gui
def test_quit_asks_while_a_run_is_going(main_window, monkeypatch) -> None:
    """
    Given  a running worker and a teacher who answers "Keep running" to File → Quit
    When   Quit is triggered
    Then   the window stays open and the run is untouched
    """
    worker = pretend_a_run_is_going(main_window, monkeypatch)
    monkeypatch.setattr(main_window, "_confirm_close_during_run", lambda: False)

    main_window._on_quit_requested()

    assert main_window._close_confirmed is False
    assert worker.stop_event.is_set() is False
    assert worker.isRunning() is True


@pytest.mark.gui
@pytest.mark.criterion("Stop_A_Run_Closing_Asks_First")
def test_the_close_question_defaults_to_keep_running(main_window, monkeypatch) -> None:
    """
    Given  the close question
    When   it is shown and answered with "Stop and close", then with "Keep running"
    Then   "Keep running" is the default button; the first answer stops, the second does not
    """
    question = dlg.close_during_run()
    assert [choice.label for choice in question.choices] == ["Stop and close", "Keep running"]
    assert [choice.default for choice in question.choices] == [False, True]

    monkeypatch.setattr(_dialogs, "ask", lambda *_a, **_k: True)
    stop_and_close = main_window._confirm_close_during_run()

    monkeypatch.setattr(_dialogs, "ask", lambda *_a, **_k: False)
    keep_running = main_window._confirm_close_during_run()

    assert stop_and_close is True
    assert keep_running is False
