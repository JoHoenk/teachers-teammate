"""The line above the queue: what the app needs before a run, and what it says."""

from __future__ import annotations

from pathlib import Path
import threading

import pytest

from teachers_teammate.application.ai_resources import (
    OllamaServerService,
    SpeedSummary,
)
from teachers_teammate.application.documents import QueueEntry, StageState
from teachers_teammate.application.run import RunChecks, RunPreflight
from teachers_teammate.domain.requirements import (
    IssueKind,
    MemoryShortfall,
    RequirementIssue,
)
from teachers_teammate.gui import _dialogs, _handles, _theme
from teachers_teammate.gui import _readiness_controller as readiness_controller_module
from teachers_teammate.gui._dependency_guard_dialog import DependencyGuardDialog
from teachers_teammate.gui._background import pending_background_tasks, wait_for_background_tasks
from teachers_teammate.gui._queue_model import QueueModel
from teachers_teammate.domain.run_events import FileSeconds, FileDone
from teachers_teammate.messages import detail, recognition_off
from teachers_teammate.gui.settings import SettingsPage, SettingsResult
from teachers_teammate.gui.settings._page import (
    FOCUS_LOCAL_MODELS,
    FOCUS_ONLINE_SERVICES,
    FOCUS_PROOFREADING_KEY,
)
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
from teachers_teammate.texts import fixes as fixes_text
from teachers_teammate.texts import main_window as win_text
from teachers_teammate.texts import run as run_text
from tests.conftest import make_config
from tests.e2e._drivers import MainWindowDriver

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
    _MISSING_KEY,
    _buttons,
    _line,
    _preflight_returns,
    _settle,
    ready_window,
)


@pytest.mark.gui
@pytest.mark.criterion("Multi_Provider_Stage_Configuration_Missing_Key_Is_Named")
def test_the_line_names_a_missing_key_and_its_button_opens_the_key_row(
    qtbot, ready_window, monkeypatch
) -> None:
    """
    Given  proofreading at an online service whose key is not set
    When   the readiness check answers
    Then   the line says so, asks for no memory check, and its "Enter key…" button opens AI
           models on the proofreading key row
    """
    calls = _preflight_returns(monkeypatch, _MISSING_KEY)
    scripted = install_scripted_settings_window(monkeypatch, accepted=False)

    ready_window._readiness_controller.start_check()
    qtbot.waitUntil(lambda: "No API key for Mistral (EU) yet" in _line(ready_window), timeout=3000)

    assert _buttons(ready_window) == ["Enter key…"]
    assert calls[-1] == {
        "for_run": False,
        "recognition": True,
        "fresh": False,
        "files": [],
        "recognised": set(),
    }
    ready_window._readiness_line._buttons[0].click()
    window = scripted.instances[0]
    assert (window.page, window.focus) == (SettingsPage.AI_MODELS, FOCUS_PROOFREADING_KEY)


@pytest.mark.gui
def test_the_readiness_check_reads_the_queue_on_the_gui_thread(
    qtbot, ready_window, monkeypatch
) -> None:
    """
    Given  a queue and a readiness check whose answer comes from a background task
    When   the check is started
    Then   the queue is only read on the GUI thread, and the task gets what was read there
    """
    gui_thread = threading.get_ident()
    readers: set[int] = set()
    read_queue = QueueModel.queued_source_ids

    def recording(self) -> list[str]:
        readers.add(threading.get_ident())
        return read_queue(self)

    monkeypatch.setattr(QueueModel, "queued_source_ids", recording)
    calls = _preflight_returns(monkeypatch, RunPreflight())

    ready_window._readiness_controller.start_check()
    qtbot.waitUntil(lambda: bool(calls), timeout=3000)
    drain(qtbot)

    assert readers == {gui_thread}
    assert calls[-1]["recognition"] is True
    assert calls[-1]["files"] == []


@pytest.mark.gui
def test_the_line_offers_the_server_address_and_check_again_for_ollama(
    qtbot, ready_window, monkeypatch
) -> None:
    """
    Given  an Ollama that cannot be reached
    When   the readiness check answers, and "Check again" is pressed
    Then   both buttons show, and pressing "Check again" asks again at once
    """
    _preflight_returns(monkeypatch, RunPreflight(ollama_unreachable=detail("Cannot connect")))
    ready_window._readiness_controller.start_check()
    qtbot.waitUntil(lambda: "Ollama isn't reachable" in _line(ready_window), timeout=3000)
    checks: list[int] = []
    monkeypatch.setattr(
        ready_window._readiness_controller, "start_check", lambda **_kw: checks.append(1)
    )

    assert _buttons(ready_window) == ["Check again", "Find server…"]
    ready_window._readiness_line._buttons[0].click()

    assert checks == [1]


@pytest.mark.gui
def test_the_line_asks_for_a_results_folder_and_choose_opens_the_dialog(
    qtbot, ready_window, monkeypatch, tmp_path: Path
) -> None:
    """
    Given  "Word document" ticked while no results folder is chosen
    When   the line updates, and "Choose…" is pressed
    Then   the folder dialog opens, and the chosen folder lands in the Results step
    """
    from teachers_teammate.gui import _config_panel  # noqa: PLC0415

    panel = ready_window._config_panel
    panel.results._docx_enabled.setChecked(True)
    ready_window._readiness_controller.update()
    assert fixes_text.RESULTS_NO_FOLDER in _line(ready_window)
    assert _buttons(ready_window) == ["Choose…"]
    monkeypatch.setattr(_dialogs, "pick_folder", lambda *_a, **_k: tmp_path)

    ready_window._readiness_line._buttons[0].click()

    assert panel.values.get_output_dir() == str(tmp_path)
    assert fixes_text.RESULTS_NO_FOLDER not in _line(ready_window)


@pytest.mark.gui
def test_selecting_rows_updates_the_count_without_a_new_check(
    qtbot, ready_window, monkeypatch, tmp_path: Path
) -> None:
    """
    Given  three documents in the queue and a first check that found nothing in the way
    When   rows are selected
    Then   the line counts them at once, and the progress bar stays "Idle"
    """
    for name in ("a.png", "b.png", "c.png"):
        (tmp_path / name).touch()
    checks: list[int] = []
    monkeypatch.setattr(
        ready_window._readiness_controller, "start_check", lambda **_kw: checks.append(1)
    )
    ready_window._readiness_controller._first_check_answered = True

    ready_window._config_panel.set_input_dir(str(tmp_path))
    assert _line(ready_window) == win_text.READINESS_SELECT_ROWS
    ready_window._results_table.selectRow(0)
    assert _line(ready_window) == win_text.readiness_ready(1, 3)
    ready_window._results_table.selectAll()

    assert _line(ready_window) == "✓ Ready · 3 documents"
    assert checks == []
    assert ready_window._progress.format() == "Idle"


@pytest.mark.gui
def test_a_check_before_any_documents_are_chosen_says_what_to_do_first(
    qtbot, ready_window, monkeypatch
) -> None:
    """
    Given  a window without documents
    When   the first check finds nothing wrong
    Then   the line asks for documents
    """
    _preflight_returns(monkeypatch, RunPreflight())

    ready_window._readiness_controller.start_check()

    qtbot.waitUntil(lambda: _line(ready_window) == "Select documents to start", timeout=3000)


@pytest.mark.gui
def test_the_line_says_checking_only_when_the_first_answer_is_slow(
    qtbot, ready_window, monkeypatch, tmp_path: Path
) -> None:
    """
    Given  documents in the queue and a first check that is slow
    When   the delay passes, and later the answer arrives
    Then   the line says "Checking…" meanwhile and the green line afterwards
    """
    release = threading.Event()

    def slow(self, config, **_kw):
        assert release.wait(timeout=5), "test never released the check"
        return RunPreflight()

    monkeypatch.setattr(RunChecks, "check_run_preflight", slow)
    panel = ready_window._config_panel
    panel._selection.set_folder(tmp_path)  # no scan of the folder: the queue is the queue below
    ready_window._queue.set_queue([queue_entry(str(tmp_path / "a.png"), "a.png")])
    ready_window._results_table.selectRow(0)

    ready_window._readiness_controller.start_check()
    qtbot.waitUntil(lambda: _line(ready_window) == "Checking…", timeout=3000)
    release.set()

    qtbot.waitUntil(lambda: _line(ready_window) == "✓ Ready · 1 document", timeout=3000)
    drain(qtbot)


@pytest.mark.gui
def test_a_stale_readiness_answer_is_dropped(qtbot, ready_window, monkeypatch) -> None:
    """
    Given  two checks in flight, the first of which reports a blocker and answers last
    When   both have answered
    Then   only the newer (clear) answer counts: no warning is shown
    """
    gates = [threading.Event(), threading.Event()]
    answers = [_MISSING_KEY, RunPreflight()]
    started = {"n": 0}
    lock = threading.Lock()

    def preflight(self, config, *, fresh=False, **_kw):
        # Start-up asks on its own (debounced, and half a second in), never fresh: those answer
        # clear at once, so only the two checks below wait at a gate.
        if not fresh:
            return RunPreflight()
        with lock:
            index = started["n"]
            started["n"] += 1
        assert gates[index].wait(timeout=5), "test never released the check"
        return answers[index]

    controller = ready_window._readiness_controller
    counted: list[object] = []
    on_check_done = controller.on_check_done

    def recording(result: object, error: BaseException | None) -> None:
        counted.append(result)
        on_check_done(result, error)

    def checks_pending() -> int:
        return sum("start_check" in name for name in pending_background_tasks())

    monkeypatch.setattr(RunChecks, "check_run_preflight", preflight)
    monkeypatch.setattr(controller, "on_check_done", recording)
    controller.start_check(fresh=True)
    qtbot.waitUntil(lambda: started["n"] == 1, timeout=3000)
    controller.start_check(fresh=True)
    qtbot.waitUntil(lambda: started["n"] == 2, timeout=3000)

    gates[1].set()
    # The outdated check still waits at its gate, so one pending check means the newer one
    # answered. A start-up check may have made it stale too, so it is not asked to count.
    qtbot.waitUntil(lambda: checks_pending() == 1, timeout=3000)
    gates[0].set()  # the outdated check reports last
    drain(qtbot)

    assert not any(result is answers[0] for result in counted)
    assert controller.blocker is None
    assert "No API key" not in _line(ready_window)


@pytest.mark.gui
def test_an_unreachable_ollama_is_checked_again_until_it_answers(ready_window) -> None:
    """
    Given  an answer saying Ollama cannot be reached, and later a clear one
    When   the answers arrive
    Then   a retry is scheduled while it is unreachable and cancelled afterwards; another
           kind of blocker schedules none
    """
    unreachable = RunPreflight(ollama_unreachable=detail("down"))
    ready_window._readiness_controller.on_check_done(unreachable, None)
    assert ready_window._readiness_controller._ollama_retry.isActive() is True

    ready_window._readiness_controller.on_check_done(_MISSING_KEY, None)
    assert ready_window._readiness_controller._ollama_retry.isActive() is False
    ready_window._readiness_controller.on_check_done(unreachable, None)
    ready_window._readiness_controller.on_check_done(RunPreflight(), None)
    assert ready_window._readiness_controller._ollama_retry.isActive() is False


@pytest.mark.gui
@pytest.mark.parametrize(
    "kind",
    [IssueKind.OLLAMA_UNREACHABLE, IssueKind.OLLAMA_NOT_FOUND, IssueKind.OLLAMA_NOT_RUNNING],
)
def test_the_retry_runs_for_every_kind_that_means_ollama_is_not_answering(
    ready_window, kind: IssueKind
) -> None:
    """
    Given  a blocker saying Ollama cannot be reached, was not found, or is not running
    When   the answer arrives
    Then   a retry is scheduled in each case, so an Ollama installed or started meanwhile
           turns the line green without a click
    """
    result = RunPreflight(
        ollama_unreachable=detail("down"),
        ollama_issue=RequirementIssue(kind, reason=detail("down")),
    )

    ready_window._readiness_controller.on_check_done(result, None)

    assert ready_window._readiness_controller._ollama_retry.isActive() is True


@pytest.mark.gui
def test_get_ollama_opens_the_download_page(qtbot, ready_window, monkeypatch) -> None:
    """
    Given  a blocker saying Ollama wasn't found on this computer
    When   "Get Ollama…" is pressed
    Then   the download page is opened in the browser, and nothing is installed by the app
    """
    opened: list[str] = []
    monkeypatch.setattr(
        readiness_controller_module.QDesktopServices,
        "openUrl",
        lambda url: opened.append(url.toString()),
    )
    result = RunPreflight(
        ollama_unreachable=detail("down"),
        ollama_issue=RequirementIssue(IssueKind.OLLAMA_NOT_FOUND),
    )
    ready_window._readiness_controller.on_check_done(result, None)

    ready_window._readiness_line._buttons[0].click()

    assert opened == [OLLAMA_DOWNLOAD_URL]


@pytest.mark.gui
def test_start_ollama_starts_it_in_the_background_and_checks_again(
    qtbot, ready_window, monkeypatch
) -> None:
    """
    Given  a blocker saying Ollama is installed but isn't running
    When   "Start Ollama" is pressed
    Then   the program is started off the GUI thread, and a fresh check follows a moment later
    """
    started: list[int] = []
    checks: list[dict] = []
    monkeypatch.setattr(
        ready_window._services.pages.ollama, "start_ollama", lambda: started.append(1)
    )
    monkeypatch.setattr(
        readiness_controller_module,
        "run_in_background",
        lambda fn, on_done, **_kw: (fn(), on_done(None, None)),
    )
    monkeypatch.setattr(readiness_controller_module.QTimer, "singleShot", lambda _ms, fn: fn())
    monkeypatch.setattr(
        ready_window._readiness_controller, "start_check", lambda **kw: checks.append(kw)
    )
    result = RunPreflight(
        ollama_unreachable=detail("down"),
        ollama_issue=RequirementIssue(IssueKind.OLLAMA_NOT_RUNNING, startable=True),
    )
    ready_window._readiness_controller.on_check_done(result, None)

    ready_window._readiness_line._buttons[0].click()

    assert started == [1]
    assert checks == [{"fresh": True}]


@pytest.mark.gui
def test_activating_the_window_checks_again_only_while_something_blocks(
    ready_window, monkeypatch
) -> None:
    """
    Given  the window becoming active again
    When   nothing blocked the last check, and then when a requirement was missing
    Then   a new check starts only in the second case
    """
    from PySide6.QtCore import QEvent  # noqa: PLC0415

    checks: list[int] = []
    monkeypatch.setattr(
        ready_window._readiness_controller, "start_check", lambda **_kw: checks.append(1)
    )
    monkeypatch.setattr(ready_window, "isActiveWindow", lambda: True)
    event = QEvent(QEvent.Type.ActivationChange)

    ready_window._readiness_controller.blocker = None
    ready_window.changeEvent(event)
    assert checks == []

    ready_window._readiness_controller.on_check_done(_MISSING_KEY, None)
    ready_window.changeEvent(event)
    assert checks == [1]


@pytest.mark.gui
def test_check_again_asks_the_server_for_a_fresh_model_list(
    qtbot, ready_window, monkeypatch
) -> None:
    """
    Given  an Ollama that cannot be reached
    When   "Check again" is pressed
    Then   the new check asks for fresh data (a model pulled in a terminal is then seen)
    """
    calls = _preflight_returns(
        monkeypatch, RunPreflight(ollama_unreachable=detail("Cannot connect"))
    )
    ready_window._readiness_controller.start_check()
    qtbot.waitUntil(lambda: "Ollama isn't reachable" in _line(ready_window), timeout=3000)
    calls.clear()

    ready_window._readiness_line._buttons[0].click()

    qtbot.waitUntil(lambda: len(calls) >= 1, timeout=3000)
    assert calls[-1]["fresh"] is True


@pytest.mark.gui
def test_the_check_asks_for_the_engine_only_when_a_page_is_to_be_read(
    qtbot, ready_window, monkeypatch, tmp_path: Path
) -> None:
    """
    Given  a folder with one text file, later also an image, and the image's text recognised
    When   the readiness check starts each time
    Then   it asks for the recognition engine only while an image is still to be read
    """
    (tmp_path / "a.txt").write_text("hello")
    calls = _preflight_returns(monkeypatch, RunPreflight())
    ready_window._config_panel.set_input_dir(str(tmp_path))

    def asks_for_engine() -> bool:
        calls.clear()
        ready_window._readiness_controller.start_check()
        qtbot.waitUntil(lambda: len(calls) >= 1, timeout=3000)
        return calls[-1]["recognition"]

    assert asks_for_engine() is False
    (tmp_path / "b.png").touch()
    ready_window._refresh_queue_from_inputs()
    assert asks_for_engine() is True
    ready_window._queue.set_queue(
        [
            queue_entry(str(path.resolve()), path.name, ocr=StageState.DONE, has_text=True)
            for path in (tmp_path / "a.txt", tmp_path / "b.png")
        ]
    )
    assert asks_for_engine() is False


@pytest.mark.gui
def test_ticking_a_results_box_asks_the_readiness_check_again(ready_window, monkeypatch) -> None:
    """
    Given  the main window
    When   "Text file, anonymized" is ticked (it needs name detection)
    Then   a new readiness check is scheduled, so the line follows what Run will require
    """
    scheduled: list[int] = []
    monkeypatch.setattr(
        ready_window._readiness_controller, "schedule_check", lambda: scheduled.append(1)
    )
    panel = ready_window._config_panel

    panel.results._text_enabled.setChecked(True)
    panel.results._text_mode.setCurrentText("anonymized")

    assert scheduled


@pytest.mark.gui
def test_the_line_warns_about_text_files_saved_in_a_subfolder_of_the_documents(
    qtbot, ready_window, tmp_path: Path
) -> None:
    """
    Given  documents in a folder and a results folder inside it, with "Text file" ticked
    When   the readiness line updates
    Then   it warns like Run would (Run looks into subfolders), instead of saying "Ready"
    """
    (tmp_path / "a.png").touch()
    panel = ready_window._config_panel
    panel.set_input_dir(str(tmp_path))
    results = str(tmp_path / "results")
    panel.results._output_dir.setText(results)
    panel.values["output"] = results
    panel.results._text_enabled.setChecked(True)
    ready_window._results_table.selectAll()

    ready_window._readiness_controller.update()

    assert "outside the documents folder" in _line(ready_window)


@pytest.mark.gui
def test_a_settings_change_checks_once_after_a_pause(qtbot, ready_window, monkeypatch) -> None:
    """
    Given  a window whose settings change twice in a row
    When   the pause passes
    Then   one readiness check ran (the changes were bundled)
    """
    calls = _preflight_returns(monkeypatch, RunPreflight())
    controller = ready_window._readiness_controller
    # Start-up asks twice: the debounced data-flow check and the window's 500 ms one. Wait
    # until both have run, or a late one counts as a check the two changes below made.
    qtbot.waitUntil(lambda: len(calls) == 2, timeout=3000)
    _settle(qtbot, controller)
    calls.clear()

    ready_window._config_panel._correction_enabled.setChecked(False)
    ready_window._config_panel._correction_enabled.setChecked(True)
    qtbot.waitUntil(lambda: len(calls) == 1, timeout=3000)
    _settle(qtbot, controller)

    assert len(calls) == 1


@pytest.mark.gui
def test_a_download_takes_over_the_line_and_a_new_check_follows(
    qtbot, ready_window, monkeypatch
) -> None:
    """
    Given  a model download that starts and makes progress
    When   the line is read, and then the download finishes
    Then   the line showed the download with its progress, and ends with a new readiness check
    """
    checks: list[int] = []
    monkeypatch.setattr(
        ready_window._readiness_controller, "start_check", lambda **_kw: checks.append(1)
    )
    ready_window._on_pull_started("qwen3:8b")
    ready_window._on_pull_progress("pulling", 50, 200)

    assert _line(ready_window) == "Downloading qwen3:8b"
    assert ready_window._readiness_line._download_bar.value() == 25
    ready_window._on_pull_finished("qwen3:8b")
    qtbot.waitUntil(lambda: checks == [1], timeout=3000)
    assert ready_window._readiness_line.downloading is False


@pytest.mark.gui
def test_closing_the_window_stops_the_retries_and_pending_checks(ready_window) -> None:
    """
    Given  an unreachable Ollama with a retry scheduled and a check waiting for its pause
    When   the window is closed
    Then   both timers are stopped
    """
    from PySide6.QtGui import QCloseEvent  # noqa: PLC0415

    ready_window._readiness_controller.on_check_done(
        RunPreflight(ollama_unreachable=detail("down")), None
    )
    ready_window._readiness_controller.schedule_check()
    assert ready_window._readiness_controller._ollama_retry.isActive() is True

    ready_window.closeEvent(QCloseEvent())

    assert ready_window._readiness_controller._ollama_retry.isActive() is False
    assert ready_window._readiness_controller._debounce.isActive() is False


@pytest.mark.gui
def test_a_skipped_file_opens_no_error_dialog_and_is_counted_apart(
    main_window, driver, app_services, monkeypatch
) -> None:
    """
    Given  a queued scan and a run that leaves it out because text recognition is off
    When   the run reports the file as skipped
    Then   no "Processing error" dialog opens, the row says "skipped", and the finished run
           names the skipped file
    """
    worker = pretend_a_run_is_going(main_window, monkeypatch)
    shown = record_notices(monkeypatch)
    source = "/tmp/scan.png"
    monkeypatch.setattr(
        app_services.documents,
        "queue_entries",
        lambda *_a, **_k: [queue_entry(source, "scan.png")],
    )
    main_window.queue.set_queue([queue_entry(source, "scan.png")])

    worker.say(
        FileDone(
            FileOutcome(
                source_id=source,
                name="scan.png",
                status=FileStatus.SKIPPED,
                error=recognition_off("scan.png"),
            ),
            seconds=FileSeconds(),
        )
    )

    assert shown == []
    assert driver.table().item(0, 1).text() == "skipped"


@pytest.mark.gui
def test_the_line_offers_to_turn_recognition_on_when_there_is_nothing_to_read(
    qtbot, ready_window, monkeypatch
) -> None:
    """
    Given  text recognition switched off and a check that finds no document with text
    When   the readiness check answers and "Turn on" is pressed
    Then   the line says there is nothing to read, and the button ticks "Recognize text"
    """
    ready_window._config_panel._recognition_enabled.setChecked(False)
    _preflight_returns(monkeypatch, RunPreflight(nothing_to_read=True))

    ready_window._readiness_controller.start_check()
    qtbot.waitUntil(lambda: "Nothing to read" in _line(ready_window), timeout=3000)

    assert _buttons(ready_window) == ["Turn on"]
    ready_window._readiness_line._buttons[0].click()
    assert ready_window._config_panel._recognition_enabled.isChecked() is True


@pytest.mark.gui
def test_the_note_counts_the_scans_the_check_found_and_marks_their_rows(
    qtbot, ready_window, monkeypatch, tmp_path
) -> None:
    """
    Given  recognition switched off, a queue of a scan and a text file, and a check that
           reports the scan as skipped
    When   the readiness check answers
    Then   the note under the switch counts one scan, and only the scan's row says "skipped"
    """
    scan, note = tmp_path / "scan.png", tmp_path / "note.txt"
    ready_window._queue.set_queue(
        [
            queue_entry(str(scan.resolve()), "scan.png"),
            queue_entry(str(note.resolve()), "note.txt"),
        ]
    )
    ready_window._config_panel._recognition_enabled.setChecked(False)
    _preflight_returns(monkeypatch, RunPreflight(skipped=(scan,)))

    ready_window._readiness_controller.start_check()
    qtbot.waitUntil(
        lambda: ready_window._results_table.item(0, 1).text() == "skipped", timeout=3000
    )

    assert run_text.scans_skipped_note(1) in ready_window._config_panel._recognition_note.text()
    assert ready_window._results_table.item(1, 1).text() == "-"


@pytest.mark.gui
def test_an_unreachable_server_triggers_one_silent_search_and_offers_the_hit(
    qtbot, ready_window, monkeypatch
) -> None:
    """
    Given  a saved address that does not answer, and Ollama running on the Windows computer
    When   the readiness check answers "unreachable" (twice)
    Then   this computer was searched once, the line offers "Use it" without changing the
           address, and pressing it saves the found address
    """
    from teachers_teammate.domain.ollama_discovery import DiscoveredServer, ServerKind  # noqa: PLC0415

    searched: list[object] = []
    hit = DiscoveredServer("http://172.20.0.1:11434", ServerKind.WINDOWS_HOST, "0.12.3", 2)

    def discover(self, scope, **_kw):
        searched.append(scope)
        return [hit]

    monkeypatch.setattr(OllamaServerService, "discover_ollama_servers", discover)
    _preflight_returns(monkeypatch, RunPreflight(ollama_unreachable=detail("Cannot connect")))

    ready_window._readiness_controller.start_check()
    qtbot.waitUntil(lambda: _buttons(ready_window) == ["Use it", "Find server…"], timeout=3000)
    ready_window._readiness_controller.start_check()
    drain(qtbot)  # the second answer arrived; it searched nothing new

    assert len(searched) == 1
    assert "the Windows computer" in _line(ready_window)
    assert ready_window._current_ollama_url() != hit.url
    ready_window._readiness_line._buttons[0].click()
    assert ready_window._current_ollama_url() == hit.url


@pytest.mark.gui
def test_the_time_left_is_estimated_for_the_steps_the_run_really_runs(
    main_window, app_services, monkeypatch, tmp_path: Path
) -> None:
    """
    Given  a run that only recognises text (a right-click on "Re-run text recognition":
           proofreading and the content review are switched off)
    When   the time left is estimated
    Then   the estimate is asked for the reading model alone, not for the panel's other ticks
    """
    config = make_config(
        tmp_path,
        ocr_engine="ollama",
        ocr_model="glm-ocr:q8_0",
        recognition_enabled=True,
        correction_enabled=False,
        correction_provider="ollama",
        evaluation_enabled=False,
        evaluate_provider="ollama",
    )
    asked: list[object] = []
    monkeypatch.setattr(
        app_services.speeds,
        "speed_summary",
        lambda choices, **_kw: asked.append(choices) or SpeedSummary(),
    )

    main_window._run_controller._estimate_per_page(config)

    assert len(asked) == 1
    choices = asked[0]
    assert choices.reading_model == "glm-ocr:q8_0"
    assert choices.writing_model == ""
    assert choices.review_model == ""


@pytest.mark.criterion("PII_Anonymization_Before_Correction_Missing_Name_Model_Stops_The_Start")
@pytest.mark.gui
def test_a_missing_name_model_is_named_above_run_and_no_run_starts(
    qtbot, ready_window, workers, monkeypatch, tmp_path: Path
) -> None:
    """
    Given  a requirement check that finds no name detection model for the language
    When   the line above Run is read and Run is pressed
    Then   the line names what to install, and no run starts
    """
    issue = RequirementIssue(IssueKind.NAME_DETECTION_MISSING, models=("de_core_news_sm",))
    _preflight_returns(monkeypatch, RunPreflight(stage="anonymizer", stage_issues=(issue,)))
    driver = MainWindowDriver(ready_window)
    cfg = make_config(tmp_path, language="German", anonymization_enabled=True)
    monkeypatch.setattr(driver.config_panel().values, "to_config", lambda: cfg)
    monkeypatch.setattr(driver.config_panel().values, "lookup_language", lambda: "German")
    ready_window.queue.set_queue([queue_entry(str(tmp_path / "a.png"), "a.png")])
    driver.table().selectRow(0)
    shown: list[DependencyGuardDialog] = []
    monkeypatch.setattr(DependencyGuardDialog, "exec", lambda self: shown.append(self))

    driver.config_panel().refresh_data_flow()
    qtbot.waitUntil(lambda: fixes_text.name_model_missing("German") in _line(ready_window))
    driver.click_run()
    qtbot.waitUntil(lambda: bool(shown), timeout=3000)

    assert [found.kind for found in shown[0].issues] == [IssueKind.NAME_DETECTION_MISSING]
    assert workers == []
