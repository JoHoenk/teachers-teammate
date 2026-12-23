"""The settings window and the menus: what each entry opens and what it saves."""

from __future__ import annotations

import logging
import math
import os
from pathlib import Path
import time
from teachers_teammate.domain.anonymization import AnonymizerConfig
from teachers_teammate.domain.install_item import InstallItem, InstallKind
from teachers_teammate.gui._preprocess_preview import PreprocessPreview
from teachers_teammate.gui.composition import build_main_window
from teachers_teammate.messages import detail

import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QShortcut
from PySide6.QtWidgets import QAbstractButton, QApplication, QLabel, QWidget

from teachers_teammate.domain.setting_values import PreprocessMethod
from teachers_teammate.composition import FileParts, build_app_services
from teachers_teammate.application.documents import QueueEntry, StageState
from teachers_teammate.application.ai_resources import (
    ModelRecommendationService,
    SetupService,
)
from teachers_teammate.application.run import RunChecks, RunPreflight
from teachers_teammate.application.settings import SettingsService
from teachers_teammate.infrastructure.settings_store import TomlSettingsFile
from teachers_teammate.infrastructure.storage_root import resolve_artifact_dir
from teachers_teammate.settings_schema import DEFAULTS, LoadedSettings
from teachers_teammate.exceptions import ConfigFileParseError
from teachers_teammate.messages import config_file_not_utf8
from teachers_teammate.domain.hardware_profile import (
    DetectionReason,
    HardwareDetection,
    HardwareProfile,
)
from teachers_teammate.domain.model_catalog import DEFAULT_OCR_MODEL
from teachers_teammate.domain.model_fit import RECOMMENDED
from teachers_teammate.gui import _dialogs, _handles, _theme
from teachers_teammate.gui import _main_window as main_window_module
from teachers_teammate.gui import _menu_bar as menu_bar_module
from teachers_teammate.gui import _preprocess_preview as preprocess_module
from teachers_teammate.gui._data_flow_summary import UsesLine
from teachers_teammate.gui._background import pending_background_tasks, wait_for_background_tasks
from teachers_teammate.gui._main_window import MainWindow
from teachers_teammate.gui._readiness_controller import ReadinessController
from teachers_teammate.gui._settings_file import SettingsFile
from teachers_teammate.gui._setup_launcher import SetupLauncher
from teachers_teammate.domain.run_events import FileDone, FileSeconds, FileStarted, RunFinished
from teachers_teammate.gui.settings import SettingsPage, SettingsResult
from teachers_teammate.gui.settings._page import FOCUS_LOCAL_MODELS, FOCUS_PROOFREADING_KEY
from teachers_teammate.gui.settings._window import SUB_PAGES
from teachers_teammate.domain.run_summary import (
    FileOutcome,
    FileStatus,
    KeepAwakeState,
    RunSummary,
)
from teachers_teammate.texts import menus as menus_text
from teachers_teammate.texts import privacy as privacy_text
from tests.conftest import make_config
from tests.e2e._drivers import MainWindowDriver

from tests.fakes.fake_settings_store import FakeSettingsStore
from tests.fakes.memory_settings import MemorySettings, SharedMemorySettings
from tests.fakes.scripted_worker import ScriptedWorker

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
    THREAD_WAIT_MS,
    _REAL_REMEMBER_VERSION,
    _files_in,
    _make_first_start_window,
    _menu,
    _settings_file_window,
)
from tests._qt_events import deliver_queued_events


def _saved_setup() -> FakeSettingsStore:
    """Return a settings store that answers every read with a setup the teacher saved."""
    return FakeSettingsStore(
        loaded=LoadedSettings({"language": "German"}, keys=frozenset({"language"}))
    )


@pytest.mark.gui
def test_main_window_save_settings_logs_success(main_window, tmp_path, monkeypatch) -> None:
    """
    Given  a MainWindow with a config_path pointing to a writable location
    When   _save_settings() is called
    Then   the status bar says the settings were saved
    """
    out = tmp_path / "ocr.toml"
    main_window._settings_file._config_path = out

    main_window._save_settings()

    assert out.exists()
    assert "Settings saved" in main_window.statusBar().currentMessage()


@pytest.mark.gui
def test_main_window_save_settings_shows_warning_on_error(main_window, monkeypatch) -> None:
    """
    Given  a MainWindow with a config_path that cannot be written
    When   _save_settings() is called
    Then   a warning dialog is shown
    """
    main_window._settings_file._config_path = Path("/nonexistent/dir/ocr.toml")
    shown = record_notices(monkeypatch)

    main_window._save_settings()

    assert [notice.title for notice in shown] == ["Save failed"]


@pytest.mark.gui
def test_ok_in_settings_applies_saves_and_rechecks(main_window, driver, monkeypatch) -> None:
    """
    Given  the Settings window closes with OK and new values from the pages it showed
    When   open_settings() returns
    Then   the config panel holds the new values, the settings are saved once, the services
           are checked again and the queue is refreshed
    """
    install_scripted_settings_window(
        monkeypatch,
        result=SettingsResult(settings={"ocr_model": "my-reader:1b", "hardware_profile": "16gb"}),
    )
    calls: list[str] = []
    monkeypatch.setattr(
        main_window._readiness_controller, "start_check", lambda **_kw: calls.append("check")
    )
    monkeypatch.setattr(main_window, "_save_settings", lambda **_kw: calls.append("save"))
    monkeypatch.setattr(main_window, "_refresh_queue_from_inputs", lambda: calls.append("queue"))

    main_window.open_settings(SettingsPage.AI_MODELS)

    settings = dict(driver.config_panel().values)
    assert settings["ocr_model"] == "my-reader:1b"
    assert settings["hardware_profile"] == "16gb"
    assert calls == ["save", "check", "queue"]


@pytest.mark.gui
def test_the_preview_asked_for_in_settings_opens_over_the_settings_window(
    main_window, monkeypatch
) -> None:
    """
    Given  the Settings window is open and its scan page asks for the image preparation preview
    When   the window emits the request
    Then   the preview is made with the Settings window as the owner of its dialogs
    """
    from teachers_teammate.config import OcrConfig  # noqa: PLC0415

    scripted = install_scripted_settings_window(monkeypatch, accepted=False)
    asked: list[tuple[object, object]] = []
    monkeypatch.setattr(
        main_window._preprocess_preview,
        "request",
        lambda ocr_config, *, parent=None: asked.append((ocr_config, parent)),
    )

    main_window.open_settings(SettingsPage.SCAN_QUALITY)
    window = scripted.instances[0]
    ocr_config = OcrConfig(preprocess_method=PreprocessMethod.NONE)
    window.preprocess_preview_requested.emit(ocr_config)

    assert asked == [(ocr_config, window)]


@pytest.mark.gui
def test_ok_in_settings_can_turn_on_removal_of_personal_info(
    main_window, driver, monkeypatch
) -> None:
    """
    Given  the Settings window closes with OK and asks to turn "Remove personal info" on
    When   open_settings() returns
    Then   the box is ticked through its normal path (the stage guard runs for it), and the
           setting is saved
    """
    install_scripted_settings_window(
        monkeypatch, result=SettingsResult(settings={}, turn_on_anonymization=True)
    )
    panel = driver.config_panel()
    guarded: list[str] = []
    monkeypatch.setattr(panel, "_guard_stage", lambda stage: guarded.append(stage))
    saved: list[bool] = []
    monkeypatch.setattr(
        main_window,
        "_save_settings",
        lambda **_kw: saved.append(panel.values["anonymization_enabled"]),
    )
    assert not panel.values["anonymization_enabled"]

    main_window.open_settings(SettingsPage.AI_MODELS)

    assert driver.checkbox(_handles.ANONYMIZE_BOX).isChecked()
    assert guarded == ["anonymizer"]
    assert saved == [True]


@pytest.mark.gui
@pytest.mark.criterion("PII_Anonymization_Before_Correction_Line_Names_The_Languages")
def test_ok_in_settings_redraws_the_names_line_with_the_new_name_model(
    main_window, driver, monkeypatch
) -> None:
    """
    Given  "Remove personal info" is on and the Settings window closes with another name model
    When   open_settings() returns
    Then   the line under the box names the languages of the new model
    """
    panel = driver.config_panel()
    panel.load_from_dict({"anonymization_enabled": True})
    line = driver.child(UsesLine, _handles.ANONYMIZATION_USES)
    before = line.text()
    install_scripted_settings_window(
        monkeypatch,
        result=SettingsResult(
            settings={}, anonymizer_config=AnonymizerConfig(primary_model="fr_core_news_sm")
        ),
    )

    main_window.open_settings(SettingsPage.PRIVACY)

    assert line.text() != before
    assert "French" in line.text()


@pytest.mark.gui
def test_cancel_in_settings_changes_nothing(main_window, driver, monkeypatch) -> None:
    """
    Given  the Settings window closes with Cancel although its pages hold other values
    When   open_settings() returns
    Then   the config panel is unchanged and nothing is saved or re-checked
    """
    install_scripted_settings_window(
        monkeypatch, accepted=False, result=SettingsResult(settings={"ocr_model": "other"})
    )
    before = dict(driver.config_panel().values)
    calls: list[str] = []
    monkeypatch.setattr(
        main_window._readiness_controller, "start_check", lambda **_kw: calls.append("check")
    )
    monkeypatch.setattr(main_window, "_save_settings", lambda **_kw: calls.append("save"))

    main_window.open_settings(SettingsPage.AI_MODELS)

    assert dict(driver.config_panel().values) == before
    assert calls == []


@pytest.mark.gui
@pytest.mark.criterion("Hardware_Profile_Override_Everywhere_The_Same")
def test_ok_in_settings_persists_a_profile_change_to_ocr_toml(
    main_window, driver, monkeypatch, tmp_path: Path
) -> None:
    """
    Given  the Settings window closes with OK after "This computer" was set to 16 GB
    When   open_settings() returns
    Then   the value is stored in the config panel and saved to ocr.toml
    """
    monkeypatch.setattr(
        SettingsService,
        "default_config_path",
        lambda self: tmp_path / "ocr.toml",
    )
    install_scripted_settings_window(
        monkeypatch, result=SettingsResult(settings={"hardware_profile": "16gb"})
    )

    main_window.open_settings(SettingsPage.AI_SETUP)

    assert driver.config_panel().values["hardware_profile"] == "16gb"
    assert 'hardware_profile = "16gb"' in (tmp_path / "ocr.toml").read_text(encoding="utf-8")


@pytest.mark.gui
def test_restore_all_resets_the_panel_and_saves(main_window, driver, monkeypatch) -> None:
    """
    Given  a changed panel and a Settings window that closed with "Restore defaults → All"
    When   open_settings() returns
    Then   every setting is back to its default, saved, with no further question
    """
    driver.config_panel().update_settings(
        {
            "ocr_model": "my-reader:1b",
            "docx_enabled": not DEFAULTS["docx_enabled"],
        }
    )
    install_scripted_settings_window(
        monkeypatch,
        accepted=False,
        result=SettingsResult(settings={"ocr_model": "ignored"}, restore_all=True),
    )
    saved: list[bool] = []
    monkeypatch.setattr(main_window, "_save_settings", lambda **_kw: saved.append(True))
    monkeypatch.setattr(_dialogs, "ask", lambda *a, **k: 1 / 0)

    main_window.open_settings(SettingsPage.PRIVACY)

    settings = dict(driver.config_panel().values)
    assert settings["ocr_model"] == DEFAULTS["ocr_model"]
    assert settings["docx_enabled"] is DEFAULTS["docx_enabled"]
    assert saved == [True]


@pytest.mark.gui
@pytest.mark.criterion("Remember_Sending_Answers_Restore_Defaults_Forgets")
def test_restore_all_also_forgets_the_remembered_answers_and_the_hide_choice(
    main_window, monkeypatch
) -> None:
    """
    Given  remembered "Don't ask again" answers and "hide personal information" switched off
    When   the Settings window closes with "Restore defaults → All settings"
    Then   the remembered answers are forgotten and the hide choice is back to its default,
           so "Reset everything" really resets what it says
    """
    driver = MainWindowDriver(main_window)
    flow = _flow()
    driver.remember_flow(flow)
    assert driver.remembered_flows() == {flow.fingerprint}
    shown: list[bool] = []
    monkeypatch.setattr(main_window._privacy_controller, "apply_display_anonymized", shown.append)
    monkeypatch.setattr(main_window, "_save_settings", lambda **_kw: None)
    install_scripted_settings_window(
        monkeypatch, accepted=False, result=SettingsResult(settings={}, restore_all=True)
    )

    main_window.open_settings(SettingsPage.PRIVACY)

    assert driver.remembered_flows() == set()
    assert shown == [main_window_module.DISPLAY_ANONYMIZED_DEFAULT]


@pytest.mark.gui
def test_confirming_instructions_saves_the_settings_at_once(
    main_window, driver, monkeypatch
) -> None:
    """
    Given  the main window
    When   an Instructions dialog of the workflow panel is confirmed
    Then   the settings are saved right away, as they were when confirming Proofreading
           Settings (not only when the app closes or a run starts)
    """
    saved: list[bool] = []
    monkeypatch.setattr(main_window, "_save_settings", lambda **_kw: saved.append(True))

    driver.config_panel().instructions_changed.emit()

    assert saved == [True]


@pytest.mark.gui
def test_the_pull_manager_pulls_the_whole_queue_on_its_own(qtbot, monkeypatch) -> None:
    """
    Given  a pull of three models started through the manager (nothing else is listening,
           as after the Settings window was closed)
    When   each pull finishes in turn
    Then   the next model starts by itself, subscribers see the queue as it was when a pull
           ended, and a failed pull drops the rest
    """
    threads = fake_pull_threads(monkeypatch)
    manager = main_window_module.PullManager(ollama=real_service().ollama)
    started: list[str] = []
    queue_seen: list[list[str]] = []
    manager.started.connect(started.append)
    manager.finished.connect(lambda _name: queue_seen.append(manager.queued))

    manager.start("http://host:11434", "a:1b", ["b:1b", "c:1b"])
    threads[0].finished_ok.emit("a:1b")
    threads[1].finished_ok.emit("b:1b")

    assert started == ["a:1b", "b:1b", "c:1b"]
    assert [t.url for t in threads] == ["http://host:11434"] * 3
    assert queue_seen == [["b:1b", "c:1b"], ["c:1b"]]

    errors: list[str] = []
    manager.error.connect(errors.append)
    threads[2].finished_err.emit("boom")
    assert errors == ["boom"]
    assert manager.queued == []


@pytest.mark.gui
def test_a_pull_thread_outlives_the_manager_that_started_it(qtbot, monkeypatch) -> None:
    """
    Given  a pull that reported "finished" from run(), so the manager let go of its thread
    When   the thread is still running its last lines
    Then   the thread is still held (it is parked until it ends), because dropping the last
           reference to a running QThread aborts the whole process
    """
    from teachers_teammate.gui import _long_job  # noqa: PLC0415

    threads = fake_pull_threads(monkeypatch)
    manager = main_window_module.PullManager(ollama=real_service().ollama)
    held_before = set(_long_job._LIVE)

    manager.start("http://host:11434", "a:1b")
    thread = threads[0]
    thread.finished_ok.emit("a:1b")

    try:
        assert manager._thread is None
        assert thread in _long_job._LIVE
    finally:
        thread.wait(5000)  # the hold may only go once the native thread has ended
        _long_job._LIVE.intersection_update(held_before)


@pytest.mark.gui
def test_aborting_a_pull_drops_the_queue(qtbot, monkeypatch) -> None:
    """
    Given  a running pull with two more models queued
    When   it is aborted
    Then   nothing else is queued, so the aborted round does not go on with the next model
    """
    fake_pull_threads(monkeypatch)
    manager = main_window_module.PullManager(ollama=real_service().ollama)
    manager.start("http://host:11434", "a:1b", ["b:1b", "c:1b"])

    manager.abort()

    assert manager.queued == []


@pytest.mark.gui
def test_opening_settings_while_it_is_open_only_switches_the_page(main_window, monkeypatch) -> None:
    """
    Given  a Settings window that is open (a dialog on top of it asks for Add-ons)
    When   open_settings() is called again
    Then   no second window is created; the open one shows the page with the focus
    """
    scripted = install_scripted_settings_window(monkeypatch)
    scripted.isVisible = lambda self: True  # ty: ignore[invalid-assignment]
    first = scripted(
        main_window._settings_launcher.context(), main_window, page=SettingsPage.AI_MODELS
    )
    main_window._settings_launcher._open_window = first
    created_before = len(scripted.instances)

    main_window.open_settings(SettingsPage.ADDONS, focus=FOCUS_LOCAL_MODELS, preselect=["x"])

    assert len(scripted.instances) == created_before
    assert first.shown == [(SettingsPage.ADDONS, FOCUS_LOCAL_MODELS, ["x"])]


@pytest.mark.gui
def test_the_settings_window_gets_the_current_state(main_window, driver, monkeypatch) -> None:
    """
    Given  a main window with its own pull manager and a changed output folder
    When   Settings is opened
    Then   the window is built from a copy of the panel's settings, the language, the anonymizer
           rules, the acknowledgements and the window's pull manager
    """
    scripted = install_scripted_settings_window(monkeypatch, accepted=False)
    driver.config_panel().update_settings({"output": "/tmp/out"})

    main_window.open_settings(SettingsPage.PRIVACY)

    assert len(scripted.instances) == 1
    window = scripted.instances[0]
    context = window.context
    assert context.settings["output"] == "/tmp/out"
    assert context.language == driver.config_panel().values.lookup_language()
    assert context.pull_manager is main_window._pull_manager
    services = main_window._services.pages
    assert context.ollama is services.ollama
    assert context.addons is services.addons
    assert context.anonymizer_config == driver.config_panel().values.build_anonymizer_config()


@pytest.mark.gui
def test_menu_bar_has_file_settings_tools_and_help(main_window) -> None:
    """
    Given  the main window
    When   its menu bar is read
    Then   it has File, Settings, Tools and Help, and no Advanced Settings menu
    """
    titles = [a.text() for a in main_window.menuBar().actions()]

    assert titles == ["File", "Settings", "Tools", "Help"]


@pytest.mark.gui
def test_help_opens_the_folder_the_log_is_written_to(
    main_window, driver, monkeypatch, tmp_path
) -> None:
    """
    Given  the main window and the folder this process logs into
    When   Help → Open Log Folder is triggered
    Then   the file manager is sent exactly that folder
    """
    from teachers_teammate.gui import _errors  # noqa: PLC0415
    from teachers_teammate.infrastructure import logging_setup  # noqa: PLC0415

    monkeypatch.setattr(logging_setup, "resolve_data_root", lambda: tmp_path / "data")
    folder = tmp_path / "data" / "logs"
    opened: list[str] = []
    monkeypatch.setattr(
        _errors.QDesktopServices, "openUrl", lambda url: opened.append(url.toLocalFile())
    )

    driver.action(_handles.OPEN_LOG_FOLDER).trigger()

    assert opened == [str(folder)]
    assert folder.is_dir()


@pytest.mark.gui
def test_tools_menu_lists_the_system_monitor(main_window) -> None:
    """
    Given  the main window
    When   its Tools menu is read
    Then   it offers System Monitor and the comparison, then the Setup Assistant on its own
    """
    labels = [a.text() for a in _menu(main_window, "Tools").actions()]

    assert labels == [
        "System Monitor",
        menus_text.COMPARE_MODELS,
        "",
        "Setup Assistant\u2026",
    ]


@pytest.mark.gui
def test_the_window_has_shortcuts_for_both_tabs(main_window) -> None:
    """
    Given  the main window
    When   its shortcuts are read
    Then   Ctrl+1 and Ctrl+2 reach the two tabs
    """
    keys = {shortcut.key().toString() for shortcut in main_window.findChildren(QShortcut)}

    assert {"Ctrl+1", "Ctrl+2"} <= keys


@pytest.mark.gui
def test_the_first_start_opens_maximized_and_a_saved_geometry_wins(
    qtbot, main_window, monkeypatch
) -> None:
    """
    Given  a window and a settings store, empty at first and then holding a normal geometry
    When   the window restores its state
    Then   it is maximized without a saved geometry, and not maximized with one
    """
    values: dict[str, object] = {}

    class _Store:
        def __init__(self, *_args: object) -> None:
            pass

        def value(self, key: str, default: object = None) -> object:
            return values.get(key, default)

    monkeypatch.setattr(main_window_module, "app_settings", lambda: _Store())
    main_window.setWindowState(Qt.WindowState.WindowNoState)

    main_window._settings_file.restore_gui_state()
    assert main_window.isMaximized()

    main_window.setWindowState(Qt.WindowState.WindowNoState)
    main_window.resize(900, 700)
    values["gui/geometry"] = main_window.saveGeometry()
    main_window._settings_file.restore_gui_state()
    assert not main_window.isMaximized()


@pytest.mark.gui
def test_the_redone_document_is_shown_again_when_its_result_arrives(
    main_window, driver, monkeypatch, stored, workers
) -> None:
    """
    Given  an open document that a run has emptied
    When   the run reports the document done
    Then   it is loaded again, on the tab the teacher is on
    """
    [a] = stored("a.png")
    driver.open_document(a)
    monkeypatch.setattr(main_window._run_controller, "_start_pace", lambda *_a, **_kw: None)
    monkeypatch.setattr(main_window, "_save_settings", lambda **_kw: None)
    main_window._run_controller.start(make_config(Path("/tmp")), [a])

    workers[-1].say(
        FileDone(
            FileOutcome(
                source_id=a,
                name="a.png",
                status=FileStatus.SAVED,
                warnings=(detail("saved"),),
            ),
            seconds=FileSeconds(),
        )
    )

    assert main_window._run_session.pending == set()
    assert driver.tabs().currentIndex() == 0


@pytest.mark.gui
def test_a_run_that_ends_before_the_open_document_shows_it_again(
    main_window, driver, monkeypatch, stored, workers
) -> None:
    """
    Given  an open document that a run emptied and never reached
    When   the run finishes
    Then   the document is loaded again from what it has, so Check is not left empty
    """
    [a] = stored("a.png")
    driver.open_document(a)
    monkeypatch.setattr(main_window._run_controller, "_start_pace", lambda *_a, **_kw: None)
    monkeypatch.setattr(main_window, "_save_settings", lambda **_kw: None)
    main_window._run_controller.start(make_config(Path("/tmp")), [a])
    seen: list[str] = []
    monkeypatch.setattr(main_window._check_controller, "load", seen.append)

    workers[-1].say(RunFinished(RunSummary()))

    assert seen == [a]


@pytest.mark.gui
def test_the_system_monitor_is_hidden_until_the_menu_entry_shows_it(
    qtbot, main_window, driver
) -> None:
    """
    Given  the main window, whose monitor is built at start-up
    When   Tools > System Monitor is chosen
    Then   the monitor window was hidden before and is visible after, as a window of its
           own that no other window owns (an owned window stays on top of its owner)
    """
    monitor = main_window._monitor
    assert not monitor.isVisible()

    driver.action(_handles.SYSTEM_MONITOR).trigger()

    assert monitor.isVisible()
    assert monitor.isWindow()
    assert monitor.parent() is None


@pytest.mark.gui
def test_closing_the_main_window_closes_an_open_system_monitor(qtbot, main_window, driver) -> None:
    """
    Given  an open System Monitor next to the main window
    When   the main window is closed
    Then   the monitor is closed with it, so no window keeps the app alive
    """
    driver.action(_handles.SYSTEM_MONITOR).trigger()
    assert main_window._monitor.isVisible()

    main_window.close()

    assert not main_window._monitor.isVisible()


@pytest.mark.gui
def test_the_system_monitor_stays_open_while_the_main_window_is_used(
    qtbot, main_window, driver
) -> None:
    """
    Given  an open System Monitor
    When   the main window is activated and the menu entry is chosen a second time
    Then   the monitor stays open (it can run in parallel) and is raised, not duplicated
    """
    driver.action(_handles.SYSTEM_MONITOR).trigger()
    main_window.activateWindow()
    driver.action(_handles.SYSTEM_MONITOR).trigger()

    assert main_window._monitor.isVisible()


@pytest.mark.gui
def test_the_stats_poll_only_while_the_monitor_is_visible(qtbot, main_window) -> None:
    """
    Given  the main window and its System Monitor
    When   the monitor is shown and hidden again
    Then   the stats timer runs only in between
    """
    pytest.importorskip("psutil")
    stats = main_window._stats
    assert not stats._timer.isActive()

    main_window._monitor.show()
    assert stats._timer.isActive()

    main_window._monitor.hide()
    assert not stats._timer.isActive()


@pytest.mark.gui
@pytest.mark.criterion("System_Resource_Monitoring_Time_Per_File")
def test_the_chart_collects_a_run_while_the_monitor_is_hidden(main_window) -> None:
    """
    Given  a hidden System Monitor
    When   a file finishes and the chart is updated
    Then   the monitor's own chart holds the data, ready for when it is opened
    """
    assert main_window._chart is main_window._monitor.chart

    main_window._chart.update_data(["a.png"], [1.0], [2.0])

    assert main_window._monitor.chart._names == ["a.png"]


@pytest.mark.gui
def test_the_monitor_remembers_its_geometry(qtbot, main_window, monkeypatch) -> None:
    """
    Given  a System Monitor that was shown and hidden
    When   a new monitor window is built
    Then   it is given the geometry the first one saved
    """
    from teachers_teammate.gui import _system_monitor  # noqa: PLC0415

    store = MemorySettings()
    monkeypatch.setattr(_system_monitor, "app_settings", lambda: store)
    restored: list[object] = []
    monkeypatch.setattr(
        _system_monitor.SystemMonitorWindow,
        "restoreGeometry",
        lambda self, data: restored.append(data) or True,
    )
    monitor = _system_monitor.SystemMonitorWindow(lambda: None, lambda: None)
    qtbot.addWidget(monitor)
    monitor.show()
    monitor.hide()
    assert _system_monitor.GEOMETRY_KEY in store.store

    other = _system_monitor.SystemMonitorWindow(lambda: None, lambda: None)
    qtbot.addWidget(other)

    assert restored == [store.store[_system_monitor.GEOMETRY_KEY]]


@pytest.mark.gui
def test_settings_menu_lists_the_pages_then_all_settings(main_window) -> None:
    """
    Given  the main window
    When   the Settings menu is read
    Then   it lists the five main pages by name (not the two sub-pages that sit under AI models
           in the Settings window), a separator and "All settings…" on Ctrl+,
    """
    menu = _menu(main_window, "Settings")

    entries = [a.text() for a in menu.actions() if not a.isSeparator()]

    assert entries == [
        "General\u2026",
        "AI models\u2026",
        "Scan quality\u2026",
        "Privacy\u2026",
        "Add-ons\u2026",
        "All settings\u2026",
    ]
    all_settings = menu.actions()[-1]
    assert all_settings.shortcut().toString() == "Ctrl+,"


@pytest.mark.gui
@pytest.mark.parametrize("page", [p for p in SettingsPage if p not in SUB_PAGES])
def test_each_settings_menu_entry_opens_its_page(main_window, monkeypatch, page) -> None:
    """
    Given  the Settings menu
    When   the entry of a page is triggered
    Then   the Settings window opens on exactly that page
    """
    scripted = install_scripted_settings_window(monkeypatch, accepted=False)

    main_window._menu_bar.settings_actions[page].trigger()

    assert [w.page for w in scripted.instances] == [page]


@pytest.mark.gui
def test_all_settings_opens_the_page_used_last(main_window, driver, monkeypatch) -> None:
    """
    Given  the page used last was Privacy
    When   "All settings…" is triggered
    Then   the Settings window opens on Privacy
    """
    scripted = install_scripted_settings_window(monkeypatch, accepted=False)
    monkeypatch.setattr(menu_bar_module, "last_page", lambda: SettingsPage.PRIVACY)

    driver.action(_handles.ALL_SETTINGS).trigger()

    assert [w.page for w in scripted.instances] == [SettingsPage.PRIVACY]


@pytest.mark.gui
def test_the_main_panel_has_no_restore_defaults_button(main_window) -> None:
    """
    Given  the main window
    When   its buttons are listed
    Then   Restore Defaults is gone from the left panel (it lives in the Settings window)
    """
    from PySide6.QtWidgets import QPushButton  # noqa: PLC0415

    texts = [b.text() for b in main_window.findChildren(QPushButton)]

    assert "Restore Defaults" not in texts


@pytest.mark.gui
def test_results_step_change_saves_and_refreshes_the_queue(
    main_window, driver, monkeypatch
) -> None:
    """
    Given  the Results step in the main panel
    When   the user ticks text files
    Then   the settings are saved and the queue is refreshed (as the old Output dialog's OK did)
    """
    calls: list[str] = []
    monkeypatch.setattr(main_window, "_save_settings", lambda **_kw: calls.append("save"))
    monkeypatch.setattr(main_window, "_refresh_queue_from_inputs", lambda: calls.append("queue"))

    driver.checkbox(_handles.TEXT_RESULTS_BOX).setChecked(True)

    assert calls == ["save", "queue"]


@pytest.mark.gui
def test_the_preview_opens_on_top_of_the_settings_window(main_window, monkeypatch) -> None:
    """
    Given  the Settings window asks for a preview of the image preparation
    When   the main window shows its result
    Then   the dialogs belong to the Settings window, so they cannot open behind it
    """
    from PySide6.QtGui import QPixmap  # noqa: PLC0415
    from PySide6.QtWidgets import QDialog  # noqa: PLC0415

    from teachers_teammate.config import OcrConfig  # noqa: PLC0415

    owner = QWidget()
    created: list[object] = []

    class _FakeDialog(QDialog):
        def __init__(self, parent=None) -> None:
            super().__init__(parent)
            created.append(parent)

        def exec(self) -> int:
            return 0

    monkeypatch.setattr(preprocess_module, "QDialog", _FakeDialog)
    monkeypatch.setattr(preprocess_module, "load_pixmap", lambda _p: QPixmap())
    owner.show()

    main_window._preprocess_preview._on_done(
        Path("a.png"),
        Path("b.png"),
        ["deskew"],
        None,
        OcrConfig(),
        Path("/tmp/none"),
        parent=owner,
    )

    assert created == [owner]


@pytest.mark.gui
def test_main_window_load_toml_if_present_loads_values(qtbot, monkeypatch, tmp_path) -> None:
    """
    Given  a valid TOML config file exists at the resolved config path
    When   MainWindow is initialised (calls _load_toml_if_present internally)
    Then   the config path is set to the resolved path
    """
    config_path = tmp_path / "ocr.toml"
    config_path.write_text('language = "German"\n', encoding="utf-8")

    monkeypatch.setattr(ReadinessController, "start_check", lambda self, **_kw: None)
    monkeypatch.setattr(
        "teachers_teammate.application.settings.SettingsService.resolve_config_path",
        lambda self, _: config_path,
    )
    win = build_main_window(
        app_service=build_app_services(files=FileParts(settings=_saved_setup()))
    )
    qtbot.addWidget(win)
    assert win._settings_file.config_path == config_path


@pytest.mark.gui
@pytest.mark.criterion("Recommended_Models_On_First_Start_Assistant_Opens_By_Itself")
def test_the_setup_assistant_is_offered_once_after_an_update(qtbot, monkeypatch, tmp_path) -> None:
    """
    Given  a saved setup and a store that has not seen this app version
    When   the main window starts twice
    Then   the Setup Assistant is offered at the first start only, and again for a newer version,
           but not for an older one
    """
    config_path = tmp_path / "ocr.toml"
    config_path.write_text('language = "German"\n', encoding="utf-8")
    opened: list[bool] = []
    kept: dict[str, object] = {}

    class MemoryStore:
        def value(self, key: str, default: object = None) -> object:
            return kept.get(key, default)

        def setValue(self, key: str, value: object) -> None:
            kept[key] = value

    monkeypatch.setattr(SettingsFile, "_remember_version", _REAL_REMEMBER_VERSION)
    monkeypatch.setattr(MainWindow, "_settings_store", lambda self: MemoryStore())
    no_update_check(monkeypatch)
    monkeypatch.setattr(ReadinessController, "start_check", lambda self, **_kw: None)
    monkeypatch.setattr(
        SetupLauncher, "open", lambda self, *, first_start=False: opened.append(True)
    )
    monkeypatch.setattr(SettingsService, "resolve_config_path", lambda self, _: config_path)
    saved = _saved_setup()

    first = build_main_window(app_service=build_app_services(files=FileParts(settings=saved)))
    qtbot.addWidget(first)
    qtbot.waitUntil(lambda: len(opened) == 1)
    second = build_main_window(app_service=build_app_services(files=FileParts(settings=saved)))
    qtbot.addWidget(second)
    deliver_queued_events()
    assert len(opened) == 1

    monkeypatch.setattr("teachers_teammate.gui._settings_file.__version__", "999.0")
    third = build_main_window(app_service=build_app_services(files=FileParts(settings=saved)))
    qtbot.addWidget(third)
    qtbot.waitUntil(lambda: len(opened) == 2)

    monkeypatch.setattr("teachers_teammate.gui._settings_file.__version__", "1.0")
    fourth = build_main_window(app_service=build_app_services(files=FileParts(settings=saved)))
    qtbot.addWidget(fourth)
    deliver_queued_events()
    assert len(opened) == 2


@pytest.mark.gui
def test_main_window_load_toml_if_present_no_path(qtbot, monkeypatch) -> None:
    """
    Given  resolve_config_path returns None
    When   _load_toml_if_present is called
    Then   method returns immediately without setting a config path
    """
    monkeypatch.setattr(ReadinessController, "start_check", lambda self, **_kw: None)
    monkeypatch.setattr(MainWindow, "_load_toml_if_present", lambda self: None)
    win = build_main_window(app_service=real_service())
    qtbot.addWidget(win)

    monkeypatch.setattr(
        "teachers_teammate.application.settings.SettingsService.resolve_config_path",
        lambda self, _: None,
    )
    win._settings_file._config_path = None
    win._load_toml_if_present()
    assert win._settings_file.config_path is None


@pytest.mark.gui
def test_main_window_load_toml_if_present_exception_logged(
    qtbot, monkeypatch, tmp_path, caplog
) -> None:
    """
    Given  reading the settings file fails
    When   the window opens
    Then   the failure is logged and the file is copied
    """
    record_notices(monkeypatch)
    failure = ConfigFileParseError(config_file_not_utf8(tmp_path / "ocr.toml", 0))

    _settings_file_window(
        qtbot, monkeypatch, tmp_path, settings=FakeSettingsStore(load_error=failure)
    )

    assert any(
        record.levelno == logging.WARNING and record.name.endswith("_settings_file")
        for record in caplog.records
    )
    assert _files_in(tmp_path) == ["ocr.toml", "ocr.toml.broken"]


@pytest.mark.gui
def test_main_window_drag_enter_event_accepts_urls(main_window) -> None:
    """
    Given  a drag event carrying URL data
    When   dragEnterEvent is called
    Then   the proposed action is accepted
    """
    from unittest.mock import MagicMock  # noqa: PLC0415

    event = MagicMock()
    mime = MagicMock()
    mime.hasUrls.return_value = True
    event.mimeData.return_value = mime
    main_window.dragEnterEvent(event)
    event.acceptProposedAction.assert_called_once()


@pytest.mark.gui
@pytest.mark.criterion("Selective_Queue_Execution_Folder_Lists_Its_Files")
def test_main_window_drop_event_sets_input_dir(main_window, driver, monkeypatch, tmp_path) -> None:
    """
    Given  a drop event with a directory path URL
    When   dropEvent is called
    Then   the config panel input dir is updated
    """
    from unittest.mock import MagicMock  # noqa: PLC0415
    from PySide6.QtCore import QUrl  # noqa: PLC0415

    spy = MagicMock()
    monkeypatch.setattr(driver.config_panel(), "set_input_dir", spy)

    event = MagicMock()
    mime = MagicMock()
    url = QUrl.fromLocalFile(str(tmp_path))
    mime.urls.return_value = [url]
    event.mimeData.return_value = mime
    main_window.dropEvent(event)
    spy.assert_called_once_with(str(tmp_path))


@pytest.mark.gui
@pytest.mark.criterion("Preview_Preprocessing_No_Page_Asks_For_One")
def test_main_window_on_preprocess_preview_no_source_user_cancels(
    main_window, driver, monkeypatch, tmp_path
) -> None:
    """
    Given  a documents folder without a scan and nothing selected
    When   a preview of the image preparation is asked for and the file dialog is cancelled
    Then   the teacher was asked for a page once
    """
    from teachers_teammate.config import OcrConfig  # noqa: PLC0415

    monkeypatch.setattr(driver.config_panel(), "get_input_dir", lambda: str(tmp_path))
    asked: list[object] = []
    monkeypatch.setattr(_dialogs, "pick_file", lambda _parent, picker: asked.append(picker))

    main_window.findChild(PreprocessPreview).request(
        OcrConfig(preprocess_method=PreprocessMethod.NONE)
    )

    assert len(asked) == 1


@pytest.mark.gui
def test_main_window_on_preprocess_preview_preprocess_error(
    main_window, driver, app_services, monkeypatch, tmp_path, qtbot
) -> None:
    """
    Given  the preview raises an exception
    When   PreprocessPreview.request runs its background task to completion
    Then   a warning dialog is shown and no crash occurs

    The preparation runs off the GUI thread, so the warning only appears once its
    answer has been delivered.
    """
    from teachers_teammate.config import OcrConfig  # noqa: PLC0415

    img_file = tmp_path / "test.png"
    img_file.write_bytes(b"fake")
    monkeypatch.setattr(driver.config_panel(), "get_input_dir", lambda: str(tmp_path))
    monkeypatch.setattr(
        app_services.page_preview,
        "prepare",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(ValueError("bad file")),
    )
    shown = record_notices(monkeypatch)
    main_window._preprocess_preview.request(OcrConfig(preprocess_method=PreprocessMethod.NONE))
    assert main_window._preprocess_preview._busy
    assert wait_for_background_tasks(THREAD_WAIT_MS), "the preview never finished"
    qtbot.waitUntil(lambda: bool(shown), timeout=THREAD_WAIT_MS)

    assert [notice.title for notice in shown] == ["Preview failed"]


@pytest.mark.gui
def test_main_window_on_preprocess_preview_ignores_concurrent_click(
    main_window, driver, app_services, monkeypatch, tmp_path, qtbot
) -> None:
    """
    Given  a preprocessing preview already running in the background
    When   PreprocessPreview.request is called again before it finishes
    Then   the second call is ignored: the preparation runs once, and the error dialog
           for it appears exactly once
    """
    from teachers_teammate.config import OcrConfig  # noqa: PLC0415

    img_file = tmp_path / "test.png"
    img_file.write_bytes(b"fake")
    monkeypatch.setattr(driver.config_panel(), "get_input_dir", lambda: str(tmp_path))

    call_count = {"n": 0}

    def _failing_preview(*_args, **_kwargs):
        call_count["n"] += 1
        raise ValueError("bad file")

    monkeypatch.setattr(app_services.page_preview, "prepare", _failing_preview)

    shown = record_notices(monkeypatch)
    main_window._preprocess_preview.request(OcrConfig(preprocess_method=PreprocessMethod.NONE))
    assert main_window._preprocess_preview._busy
    main_window._preprocess_preview.request(OcrConfig(preprocess_method=PreprocessMethod.NONE))

    assert wait_for_background_tasks(THREAD_WAIT_MS), "the preview never finished"
    qtbot.waitUntil(lambda: bool(shown), timeout=THREAD_WAIT_MS)
    assert call_count["n"] == 1
    assert len(shown) == 1


@pytest.mark.gui
def test_main_window_loads_credentials_on_startup(qtbot, monkeypatch, credential_file) -> None:
    """
    Given  a stored API key for a service (saved by an earlier session)
    When   MainWindow is created
    Then   the app holds the key, and the environment is left alone
    """
    import os  # noqa: PLC0415

    credential_file["OPENAI_API_KEY"] = "test-value-from-settings"
    monkeypatch.setattr(MainWindow, "_load_toml_if_present", lambda self: None)
    monkeypatch.setattr(ReadinessController, "start_check", lambda self, **_kw: None)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    win = build_main_window(app_service=real_service(), worker_factory=ScriptedWorker)
    qtbot.addWidget(win)

    assert win._services.ai.keys.held("OPENAI_API_KEY") == "test-value-from-settings"
    assert "OPENAI_API_KEY" not in os.environ


@pytest.mark.gui
def test_main_window_env_var_takes_priority_over_stored_credential(
    qtbot, monkeypatch, credential_file
) -> None:
    """
    Given  an env var is already set AND the key file has a different value for that key
    When   MainWindow is created
    Then   the key of the environment is the one used, and the stored value is not held
    """
    credential_file["OPENAI_API_KEY"] = "stored-value"
    monkeypatch.setattr(MainWindow, "_load_toml_if_present", lambda self: None)
    monkeypatch.setattr(ReadinessController, "start_check", lambda self, **_kw: None)
    monkeypatch.setenv("OPENAI_API_KEY", "env-value")

    win = build_main_window(app_service=real_service(), worker_factory=ScriptedWorker)
    qtbot.addWidget(win)

    assert win._services.ai.keys.key("OPENAI_API_KEY") == "env-value"
    assert win._services.ai.keys.held("OPENAI_API_KEY") is None


def _flow(service: str = "Mistral"):
    """Return a proofreading run that sends its text to *service*."""
    from teachers_teammate.domain.data_location import (  # noqa: PLC0415
        DataFlow,
        DataFlowStage,
        DataLocation,
        StageLocation,
    )

    online = StageLocation(DataLocation.ONLINE, service)
    return DataFlow((DataFlowStage("correction", online, "text"),))


def _window_reading_config(qtbot, monkeypatch, config_path: Path) -> MainWindow:
    """Build a main window that reads *config_path* as its settings file."""
    no_update_check(monkeypatch)
    monkeypatch.setattr(ReadinessController, "start_check", lambda self, **_kw: None)
    monkeypatch.setattr(SettingsService, "resolve_config_path", lambda self, explicit: config_path)

    win = build_main_window(app_service=real_service(), worker_factory=ScriptedWorker)
    qtbot.addWidget(win)
    return win


@pytest.mark.gui
@pytest.mark.criterion("Remember_Sending_Answers_Kept_On_This_Computer")
def test_a_remembered_answer_survives_a_restart_outside_the_settings_file(
    qtbot, monkeypatch, tmp_path: Path
) -> None:
    """
    Given  an ocr.toml of a setup the teacher made, and an answer given in this session
    When   the app starts again
    Then   the new session honours the answer, and ocr.toml holds none, so a copy of it passed
           to someone else carries no consent
    """
    config_path = tmp_path / "ocr.toml"
    config_path.write_text('language = "German"\n', encoding="utf-8")
    win = _window_reading_config(qtbot, monkeypatch, config_path)
    flow = _flow()

    MainWindowDriver(win).remember_flow(flow)
    win.close()

    restarted = _window_reading_config(qtbot, monkeypatch, config_path)
    assert MainWindowDriver(restarted).remembered_flows() == {flow.fingerprint}
    assert flow.fingerprint not in config_path.read_text("utf-8")


@pytest.mark.gui
@pytest.mark.criterion("Remember_Sending_Answers_Kept_On_This_Computer")
def test_an_answer_left_in_the_window_store_moves_to_its_file_once(
    qtbot, monkeypatch, tmp_path: Path
) -> None:
    """
    Given  an answer an earlier version left in the window store, and one in the answers file
    When   the app starts, and then once more
    Then   both answers are honoured, the window store no longer holds one, and the second
           start still honours both
    """
    from teachers_teammate.gui._privacy_settings import LEGACY_SETTINGS_KEY  # noqa: PLC0415

    config_path = tmp_path / "ocr.toml"
    config_path.write_text('language = "German"\n', encoding="utf-8")
    old, new = _flow("OpenAI"), _flow("Mistral")
    store = MemorySettings({LEGACY_SETTINGS_KEY: f"{old.fingerprint}\tProofreading"})
    monkeypatch.setattr(main_window_module, "app_settings", lambda: store)
    first = _window_reading_config(qtbot, monkeypatch, config_path)
    MainWindowDriver(first).remember_flow(new)

    restarted = _window_reading_config(qtbot, monkeypatch, config_path)

    assert LEGACY_SETTINGS_KEY not in store.store
    assert MainWindowDriver(restarted).remembered_flows() == {old.fingerprint, new.fingerprint}


@pytest.mark.criterion("Recommended_Models_On_First_Start_Assistant_Opens_By_Itself")
def test_a_settings_file_from_the_installer_is_still_a_first_start(
    qtbot, monkeypatch, tmp_path: Path
) -> None:
    """
    Given  an ocr.toml that holds only check_for_updates = false, written by the installer
    When   the main window starts and then saves
    Then   the Setup Assistant still opens, the update check stays off, and the saved file
           keeps that choice
    """
    from PySide6.QtWidgets import QDialog  # noqa: PLC0415
    from teachers_teammate.gui.setup import SetupAssistant  # noqa: PLC0415

    settings = tmp_path / "ocr.toml"
    settings.write_text("check_for_updates = false\n", encoding="utf-8")
    opened: list[bool] = []
    no_update_check(monkeypatch)
    monkeypatch.setattr(ReadinessController, "start_check", lambda self, **_kw: None)
    monkeypatch.setattr(
        SetupLauncher, "_apply_first_start_defaults", lambda self: self._hooks.save()
    )
    monkeypatch.setattr(
        SetupAssistant,
        "exec",
        lambda self: opened.append(True) or QDialog.DialogCode.Rejected,
    )
    monkeypatch.setattr(SettingsService, "resolve_config_path", lambda self, explicit: settings)

    win = build_main_window(app_service=real_service(), worker_factory=ScriptedWorker)
    qtbot.addWidget(win)
    qtbot.waitUntil(lambda: bool(opened), timeout=5000)
    qtbot.waitUntil(lambda: "check_for_updates = false" in settings.read_text("utf-8"))

    assert MainWindowDriver(win).config_panel().values["check_for_updates"] is False


@pytest.mark.criterion("Recommended_Models_On_First_Start_Nothing_Before_Set_Up")
def test_first_start_selects_best_models_for_profile(qtbot, monkeypatch, tmp_path: Path) -> None:
    """
    Given  a first start (no ocr.toml) on a detected 16 GB machine
    When   background detection finishes
    Then   the models are set to the 16 GB BEST picks, the choice is logged,
           and settings are saved (AC12)
    """
    detection = HardwareDetection(
        profile=HardwareProfile.CARD_16GB,
        reason=DetectionReason.GPU_DETECTED,
        gpu_name="RTX 4090",
        memory_gb=24.0,
    )
    shown = record_notices(monkeypatch)
    win = _make_first_start_window(qtbot, monkeypatch, tmp_path, detection)
    qtbot.waitUntil(lambda: bool(shown), timeout=5000)

    settings = dict(MainWindowDriver(win).config_panel().values)
    best_16gb = RECOMMENDED["general"][HardwareProfile.CARD_16GB][0]  # not the default: 8 GB
    assert settings["ocr_model"] == DEFAULT_OCR_MODEL
    assert settings["correction_model"] == best_16gb
    assert settings["evaluate_model"] == best_16gb
    assert best_16gb in shown[0].body
    saved = (tmp_path / "ocr.toml").read_text(encoding="utf-8")
    assert f'ocr_model = "{DEFAULT_OCR_MODEL}"' in saved


@pytest.mark.criterion("Model_Recommendation_By_Hardware_Type_Never_Changes_My_Model")
def test_existing_config_models_untouched(qtbot, monkeypatch, tmp_path: Path) -> None:
    """
    Given  an existing ocr.toml with a custom model
    When   the window starts
    Then   no detection-based model change happens (AC13)
    """

    config_path = tmp_path / "ocr.toml"
    config_path.write_text(
        'ocr_model = "my-model:latest"\n'
        'correction_model = "my-writer:latest"\n'
        'evaluate_model = "my-writer:latest"\n',
        encoding="utf-8",
    )
    detection = HardwareDetection(
        profile=HardwareProfile.CARD_16GB,
        reason=DetectionReason.GPU_DETECTED,
        gpu_name="RTX 4090",
        memory_gb=24.0,
    )
    detect_calls: list = []
    no_update_check(monkeypatch)
    monkeypatch.setattr(ReadinessController, "start_check", lambda self, **_kw: None)
    monkeypatch.setattr(SettingsService, "resolve_config_path", lambda self, explicit: config_path)
    monkeypatch.setattr(
        SettingsService,
        "default_config_path",
        lambda self: config_path,
    )

    def _spy_detect(self, url, **_kw):
        detect_calls.append(url)
        return detection

    monkeypatch.setattr(ModelRecommendationService, "detect_hardware", _spy_detect)
    win = build_main_window(app_service=real_service(), worker_factory=ScriptedWorker)
    qtbot.addWidget(win)

    settings = dict(MainWindowDriver(win).config_panel().values)
    assert settings["ocr_model"] == "my-model:latest"
    assert settings["correction_model"] == "my-writer:latest"
    assert detect_calls == []


def test_first_start_non_ollama_correction_provider_untouched(
    qtbot, monkeypatch, tmp_path: Path
) -> None:
    """
    Given  a first start where the correction provider is not Ollama
    When   background detection finishes
    Then   correction_model is not replaced
    """
    from teachers_teammate.gui import _panel_values  # noqa: PLC0415

    # The panel's values seed their settings from this module's ``DEFAULTS``: patch it there.
    monkeypatch.setattr(_panel_values, "DEFAULTS", {**DEFAULTS, "correction_provider": "openai"})
    detection = HardwareDetection(
        profile=HardwareProfile.CARD_16GB,
        reason=DetectionReason.GPU_DETECTED,
        gpu_name="RTX 4090",
        memory_gb=24.0,
    )
    shown = record_notices(monkeypatch)
    win = _make_first_start_window(qtbot, monkeypatch, tmp_path, detection)
    qtbot.waitUntil(lambda: bool(shown), timeout=5000)
    settings = dict(MainWindowDriver(win).config_panel().values)
    assert settings["correction_model"] == DEFAULTS["correction_model"]
    assert settings["ocr_model"] == DEFAULT_OCR_MODEL  # ocr provider still updated


@pytest.mark.criterion("Recommended_Models_On_First_Start_Nothing_Before_Set_Up")
def test_cancelling_the_assistant_on_a_first_start_keeps_todays_setup(
    qtbot, monkeypatch, tmp_path: Path
) -> None:
    """
    Given  a first start where the teacher closes the assistant without setting anything up
    When   the window goes on
    Then   the system language and the best models for this computer are saved, so the app
           works without the assistant
    """
    monkeypatch.setattr(SetupService, "system_language", lambda self: "German")
    detection = HardwareDetection(
        profile=HardwareProfile.CARD_16GB,
        reason=DetectionReason.GPU_DETECTED,
        gpu_name="RTX 4090",
        memory_gb=24.0,
    )
    shown = record_notices(monkeypatch)
    _make_first_start_window(qtbot, monkeypatch, tmp_path, detection)
    qtbot.waitUntil(lambda: bool(shown), timeout=5000)

    saved = (tmp_path / "ocr.toml").read_text(encoding="utf-8")
    best_16gb = RECOMMENDED["general"][HardwareProfile.CARD_16GB][0]
    assert 'language = "German"' in saved
    assert f'correction_model = "{best_16gb}"' in saved


@pytest.mark.gui
@pytest.mark.criterion("Recommended_Models_On_First_Start_Nothing_Before_Set_Up")
def test_cancelling_the_assistant_from_the_tools_menu_saves_nothing(
    main_window, monkeypatch
) -> None:
    """
    Given  a window that already has settings
    When   the teacher opens the assistant from the Tools menu and closes it
    Then   nothing is written and no model is chosen: the assistant only changes what the
           teacher agreed to
    """
    from PySide6.QtWidgets import QDialog  # noqa: PLC0415
    from teachers_teammate.gui.setup import SetupAssistant  # noqa: PLC0415

    written: list = []
    monkeypatch.setattr(SetupAssistant, "exec", lambda self: QDialog.DialogCode.Rejected)
    monkeypatch.setattr(MainWindow, "_save_settings", lambda self, **_kw: written.append("save"))
    monkeypatch.setattr(
        SetupLauncher, "_apply_first_start_model_settings", lambda self: written.append("models")
    )

    main_window._setup_launcher.open()

    assert written == []


@pytest.mark.gui
def test_an_idle_install_round_does_not_outlive_the_assistant(main_window, monkeypatch) -> None:
    """
    Given  an assistant that was opened and closed without installing anything
    When   the assistant is gone
    Then   its install round is deleted too, so opening the assistant again and again leaves
           nothing behind on the window
    """
    from PySide6.QtCore import QCoreApplication, QEvent  # noqa: PLC0415
    from PySide6.QtWidgets import QDialog  # noqa: PLC0415
    from teachers_teammate.gui._install_round import InstallRound  # noqa: PLC0415
    from teachers_teammate.gui.setup import SetupAssistant  # noqa: PLC0415

    monkeypatch.setattr(SetupAssistant, "exec", lambda self: QDialog.DialogCode.Rejected)
    before = len(main_window.findChildren(InstallRound))

    main_window._setup_launcher.open()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    assert len(main_window.findChildren(InstallRound)) == before


@pytest.mark.gui
def test_closing_the_assistant_after_set_up_keeps_the_setup_on_a_first_start(
    main_window, monkeypatch
) -> None:
    """
    Given  a first start where the teacher pressed Set up
    When   the done page is closed with the window's X (a reject)
    Then   the first-start defaults do not run over the setup the teacher agreed to
    """
    from PySide6.QtWidgets import QDialog  # noqa: PLC0415
    from teachers_teammate.gui.setup import SetupAssistant  # noqa: PLC0415

    ran: list = []

    def _exec(self) -> QDialog.DialogCode:
        self._committed = True
        return QDialog.DialogCode.Rejected

    monkeypatch.setattr(SetupAssistant, "exec", _exec)
    monkeypatch.setattr(SetupLauncher, "_apply_first_start_defaults", lambda self: ran.append(1))

    main_window._setup_launcher.open(first_start=True)

    assert ran == []


@pytest.mark.gui
def test_the_tools_menu_opens_the_assistant_on_the_current_settings(
    main_window, driver, monkeypatch
) -> None:
    """
    Given  a window whose settings name a writing model of the teacher's own
    When   the teacher picks the Setup Assistant from the Tools menu
    Then   the assistant opens on those settings, not on a first start
    """
    from PySide6.QtWidgets import QDialog  # noqa: PLC0415
    from teachers_teammate.gui.setup import SetupAssistant  # noqa: PLC0415

    opened: list = []

    def _record(self) -> QDialog.DialogCode:
        opened.append(self)
        return QDialog.DialogCode.Rejected

    monkeypatch.setattr(SetupAssistant, "exec", _record)
    driver.config_panel().update_settings({"correction_model": "my-writer:latest"})

    driver.action(_handles.SETUP_ASSISTANT).trigger()

    assert len(opened) == 1
    context = opened[0]._context
    assert context.first_start is False
    assert context.settings["correction_model"] == "my-writer:latest"


@pytest.mark.gui
def test_the_setup_result_is_applied_without_a_guard_dialog(
    main_window, driver, monkeypatch, tmp_path: Path
) -> None:
    """
    Given  a setup plan the teacher agreed to, with a new language and a new writing model
    When   the window takes the result over
    Then   the settings and the boxes change without a guard dialog, the window saves and
           checks readiness, and the language's instructions follow
    """
    from teachers_teammate.gui.setup import SetupResult  # noqa: PLC0415

    guarded: list = []
    saved: list = []
    checked: list = []

    def _record_guard(stage: str) -> None:
        # The real guard does nothing while saved settings are being loaded; record only the
        # calls that would have checked a requirement and possibly opened a dialog.
        if not driver.config_panel().loading:
            guarded.append(stage)

    monkeypatch.setattr(driver.config_panel(), "_guard_stage", _record_guard)
    monkeypatch.setattr(MainWindow, "_save_settings", lambda self, **kw: saved.append(kw))
    monkeypatch.setattr(
        ReadinessController, "start_check", lambda self, **_kw: checked.append("check")
    )
    main_window._settings_file._config_path = tmp_path / "ocr.toml"

    main_window._setup_launcher._apply_result(
        SetupResult(
            settings={"correction_provider": "ollama", "correction_model": "qwen3:8b"},
            panel={"language": "German", "anonymization_enabled": True},
        )
    )

    settings = dict(driver.config_panel().values)
    assert settings["correction_model"] == "qwen3:8b"
    assert driver.config_panel().values.lookup_language() == "German"
    assert guarded == []
    assert saved == [{"notify": False}]
    assert checked == ["check"]
    assert (
        privacy_text.NAMES_IN_LANGUAGES.format(languages="German")
        in driver.child(UsesLine, _handles.ANONYMIZATION_USES).text()
    )


def test_missing_model_dialog_opens_addons_with_models_preselected(
    qtbot, main_window, driver, monkeypatch
) -> None:
    """
    Given  a run whose configured models are not installed
    When   the user presses "Download…" in the dialog that stops the run
    Then   Settings opens on Add-ons, on the local models, with exactly the missing models
           preselected
    """
    from unittest.mock import MagicMock  # noqa: PLC0415

    from teachers_teammate.gui._dependency_guard_dialog import (  # noqa: PLC0415
        DependencyGuardDialog,
    )

    monkeypatch.setattr(
        DependencyGuardDialog, "exec", lambda self: self.action_chosen.emit(self.fix_actions[0])
    )
    monkeypatch.setattr(driver.config_panel().values, "to_config", lambda: MagicMock())
    monkeypatch.setattr(
        RunChecks,
        "check_run_preflight",
        lambda self, config, **_kw: RunPreflight(missing_models=("qwen3-vl:8b", "qwen3.5:9b")),
    )
    scripted = install_scripted_settings_window(monkeypatch, accepted=False)

    driver.click_run()
    qtbot.waitUntil(lambda: bool(scripted.instances), timeout=3000)

    assert len(scripted.instances) == 1
    window = scripted.instances[0]
    assert window.page is SettingsPage.ADDONS
    assert window.focus == FOCUS_LOCAL_MODELS
    assert window.preselect == [
        InstallItem(InstallKind.OLLAMA, "qwen3-vl:8b"),
        InstallItem(InstallKind.OLLAMA, "qwen3.5:9b"),
    ]


@pytest.mark.gui
def test_the_privacy_rules_button_opens_settings_on_the_detection_tab(
    main_window, driver, monkeypatch
) -> None:
    """
    Given  anonymization switched on in the main panel
    When   "Privacy rules…" is clicked
    Then   Settings opens on Privacy, focused on detection
    """
    from teachers_teammate.gui.settings._page import FOCUS_DETECTION  # noqa: PLC0415

    scripted = install_scripted_settings_window(monkeypatch, accepted=False)

    driver.button(_handles.PRIVACY_RULES_BUTTON).click()

    assert len(scripted.instances) == 1
    window = scripted.instances[0]
    assert (window.page, window.focus) == (SettingsPage.PRIVACY, FOCUS_DETECTION)


def test_close_waits_for_background_tasks(main_window, monkeypatch, tmp_path: Path) -> None:
    """
    Given  a MainWindow
    When   it is closed
    Then   running background tasks get a bounded moment to finish
    """
    monkeypatch.setattr(SettingsService, "default_config_path", lambda self: tmp_path / "ocr.toml")
    waited: list[bool] = []
    monkeypatch.setattr(
        main_window_module, "wait_for_background_tasks", lambda *a, **k: waited.append(True)
    )
    main_window.close()
    assert waited == [True]


@pytest.mark.gui
def test_main_window_file_done_keeps_the_row_when_the_store_cannot_be_read(
    main_window, app_services, monkeypatch
) -> None:
    """
    Given  a row that shows Markdown texts
    When   the run reports the file done and the store cannot be read back
    Then   the row keeps the Markdown format instead of falling back to plain
    """
    worker = pretend_a_run_is_going(main_window, monkeypatch)
    source = "/tmp/page.png"
    main_window.queue.set_queue(
        [
            queue_entry(
                source, "page.png", ocr=StageState.DONE, has_text=True, text_format="markdown"
            )
        ]
    )

    def _unreadable(*_args: object, **_kwargs: object) -> list[QueueEntry]:
        raise OSError("the state folder is gone")

    monkeypatch.setattr(app_services.documents, "queue_entries", _unreadable)

    worker.say(
        FileDone(
            FileOutcome(
                source_id=source,
                name="page.png",
                status=FileStatus.SAVED,
            ),
            seconds=FileSeconds(),
        )
    )

    assert main_window.queue.row_for(source).text_format == "markdown"


@pytest.mark.gui
def test_main_window_file_started_keeps_the_text_format_of_the_shown_texts(
    main_window, monkeypatch
) -> None:
    """
    Given  a row that shows Markdown OCR text from the previous run
    When   the file is started again (re-run) and the user then edits its OCR text
    Then   the edit is stored with the "markdown" format, not reset to plain: the row still
           holds the old Markdown text until the new result replaces it
    """
    worker = pretend_a_run_is_going(main_window, monkeypatch)
    source = "/tmp/rerun.png"
    main_window.queue.set_queue(
        [
            queue_entry(
                source, "rerun.png", ocr=StageState.DONE, has_text=True, text_format="markdown"
            )
        ]
    )

    worker.say(FileStarted(Path(source), 1, 1, source_id=source))

    assert main_window.queue.row_for(source).text_format == "markdown"


@pytest.mark.gui
def test_an_unreadable_settings_file_is_kept_and_copied(qtbot, monkeypatch, tmp_path) -> None:
    """
    Given  a settings file the app cannot parse
    When   the window opens and the teacher then saves
    Then   the file is left untouched, one copy sits beside it, and the save writes a fresh file
    """
    record_notices(monkeypatch)
    win = _settings_file_window(qtbot, monkeypatch, tmp_path)

    assert (tmp_path / "ocr.toml").read_text(encoding="utf-8") == "this is not toml"
    assert (tmp_path / "ocr.toml.broken").read_text(encoding="utf-8") == "this is not toml"
    assert _files_in(tmp_path) == ["ocr.toml", "ocr.toml.broken"]

    win._settings_file.save(notify=False)

    assert TomlSettingsFile().load(tmp_path / "ocr.toml").values
    assert _files_in(tmp_path) == ["ocr.toml", "ocr.toml.broken"]


@pytest.mark.gui
def test_a_settings_file_that_is_not_utf8_is_kept_and_copied(qtbot, monkeypatch, tmp_path) -> None:
    """
    Given  a settings file an older Windows editor saved in a code page rather than UTF-8
    When   the window opens it and the teacher then saves
    Then   the file keeps its bytes, a copy holds them, and the save writes a file that reads
    """
    kept = 'language = "Français"\n'.encode("cp1252")
    record_notices(monkeypatch)
    win = _settings_file_window(qtbot, monkeypatch, tmp_path, content=kept)

    assert (tmp_path / "ocr.toml").read_bytes() == kept
    assert (tmp_path / "ocr.toml.broken").read_bytes() == kept

    win._settings_file.save(notify=False)

    assert TomlSettingsFile().load(tmp_path / "ocr.toml").values


@pytest.mark.gui
def test_settings_are_not_written_over_a_file_whose_copy_failed(
    qtbot, monkeypatch, tmp_path
) -> None:
    """
    Given  a settings file that cannot be read and cannot be copied either
    When   the window opens and the teacher then saves
    Then   the file keeps its bytes
    """
    record_notices(monkeypatch)
    refusing = FakeSettingsStore(copies_refused=math.inf)
    win = _settings_file_window(qtbot, monkeypatch, tmp_path, settings=refusing)

    win._settings_file.save(notify=False)

    assert (tmp_path / "ocr.toml").read_text(encoding="utf-8") == "this is not toml"
    assert not (tmp_path / "ocr.toml.broken").exists()


@pytest.mark.gui
def test_a_save_copies_the_file_that_could_not_be_copied_at_start(
    qtbot, monkeypatch, tmp_path
) -> None:
    """
    Given  a settings file that could not be read, and a copy that failed while the window opened
    When   the teacher saves once the file can be copied
    Then   the copy is made and the save goes ahead, so the session is not lost to the refusal
    """
    record_notices(monkeypatch)
    refusing = FakeSettingsStore(copies_refused=1)
    win = _settings_file_window(qtbot, monkeypatch, tmp_path, settings=refusing)
    assert not (tmp_path / "ocr.toml.broken").exists()

    win._settings_file.save(notify=False)

    assert (tmp_path / "ocr.toml.broken").read_text(encoding="utf-8") == "this is not toml"
    assert TomlSettingsFile().load(tmp_path / "ocr.toml").values


@pytest.mark.gui
def test_a_save_goes_ahead_when_the_unreadable_file_is_gone(qtbot, monkeypatch, tmp_path) -> None:
    """
    Given  a settings file that could neither be read nor copied, and that is removed afterwards
    When   the teacher saves
    Then   the settings are written: a file that is gone takes nothing with it
    """
    record_notices(monkeypatch)
    refusing = FakeSettingsStore(copies_refused=math.inf)
    win = _settings_file_window(qtbot, monkeypatch, tmp_path, settings=refusing)
    (tmp_path / "ocr.toml").unlink()

    win._settings_file.save(notify=False)

    assert TomlSettingsFile().load(tmp_path / "ocr.toml").values


@pytest.mark.gui
def test_a_save_keeps_the_copy_again_when_the_copy_is_gone(qtbot, monkeypatch, tmp_path) -> None:
    """
    Given  an unreadable settings file whose copy the teacher then deletes
    When   the teacher saves
    Then   a copy is made again before the file is written over
    """
    record_notices(monkeypatch)
    win = _settings_file_window(qtbot, monkeypatch, tmp_path)
    (tmp_path / "ocr.toml.broken").unlink()

    win._settings_file.save(notify=False)

    assert (tmp_path / "ocr.toml.broken").read_text(encoding="utf-8") == "this is not toml"
    assert TomlSettingsFile().load(tmp_path / "ocr.toml").values


@pytest.mark.gui
def test_the_unreadable_settings_file_is_announced_once(qtbot, monkeypatch, tmp_path) -> None:
    """
    Given  a settings file that can neither be read nor copied, saved on every ordinary change
    When   the teacher changes three settings
    Then   one box tells them, instead of a box per save that they can only dismiss
    """
    shown = record_notices(monkeypatch)
    refusing = FakeSettingsStore(copies_refused=math.inf)
    win = _settings_file_window(qtbot, monkeypatch, tmp_path, settings=refusing)

    for _ in range(3):
        win._settings_file.save(notify=False)

    assert [notice.title for notice in shown] == ["Settings file kept"]
    assert (tmp_path / "ocr.toml").read_text(encoding="utf-8") == "this is not toml"


@pytest.mark.criterion("Delete_Stored_Results_Older_Than_At_Start")
@pytest.mark.gui
def test_old_stored_results_are_dropped_as_the_window_opens(
    qtbot, monkeypatch, tmp_path: Path
) -> None:
    """
    Given  "Delete stored results older than" set to 30 days, with one result last written 40 days
           ago and one written yesterday
    When   the app starts
    Then   the old result is gone, the recent one stays, and the status bar says what happened
    """
    cfg = make_config(tmp_path)
    states = resolve_artifact_dir(cfg.output_dir) / "state"
    stored: dict[str, set[Path]] = {}
    for name, days in (("old.txt", 40), ("recent.txt", 1)):
        source = cfg.input_dir / name
        source.write_text(name, encoding="utf-8")
        before = set(states.rglob("*.json"))
        store_document(cfg, source, raw=name)
        stored[name] = set(states.rglob("*.json")) - before
        then = time.time() - days * 86_400
        for record in stored[name]:
            os.utime(record, (then, then))

    window = _settings_file_window(
        qtbot, monkeypatch, tmp_path, content=b"results_keep_days = 30\n"
    )

    assert stored["old.txt"] and not any(path.exists() for path in stored["old.txt"])
    assert all(path.exists() for path in stored["recent.txt"])
    assert MainWindowDriver(window).status()


#: The settings of a proofreading step, and the tone of the dot the guide's table gives it.
_PLACES = {
    "this computer": ({"correction_provider": "ollama"}, _theme.Tone.SUCCESS),
    "another computer": (
        {"correction_provider": "ollama", "ollama_url": "http://192.168.1.9:11434"},
        _theme.Tone.WARNING,
    ),
    "EU service, names hidden": (
        {"correction_provider": "mistral_eu", "anonymization_enabled": True},
        _theme.Tone.CAUTION,
    ),
    "service outside the EU, names hidden": (
        {"correction_provider": "openai", "anonymization_enabled": True},
        _theme.Tone.WARNING,
    ),
    "service, names as written": ({"correction_provider": "openai"}, _theme.Tone.ERROR),
}


@pytest.mark.criterion("See_Where_Each_Step_Runs_Dot_Per_Step")
@pytest.mark.parametrize("place", _PLACES)
@pytest.mark.gui
def test_the_dot_of_a_step_says_where_it_runs(main_window, driver, place: str) -> None:
    """
    Given  pages read by the built-in reader and proofreading at one of the five kinds of place
    When   the window shows the steps
    Then   the dot of reading is green, and the dot of proofreading has the colour of its place
    """
    settings, tone = _PLACES[place]
    panel = driver.config_panel()

    panel.load_from_dict(
        {
            "ocr_engine": "ppocr",
            "correction_enabled": True,
            "anonymization_enabled": False,
            **settings,
        }
    )

    reading, _names, proofreading, _review = panel.findChildren(UsesLine)
    assert _theme.TONE_COLOURS[_theme.Tone.SUCCESS] in reading.text()
    assert _theme.TONE_COLOURS[tone] in proofreading.text()


@pytest.mark.criterion("Multi_Provider_Stage_Configuration_Each_Step_Names_Its_Model")
@pytest.mark.gui
def test_each_step_names_its_own_service_and_model(main_window, driver) -> None:
    """
    Given  pages read by an Ollama model, proofreading at one online service and content review
           at another
    When   the window shows the steps
    Then   the line under each step names its model, and the online ones their service
    """
    panel = driver.config_panel()

    panel.load_from_dict(
        {
            "ocr_engine": "ollama",
            "ocr_model": "scanreader:7b",
            "correction_enabled": True,
            "correction_provider": "openai",
            "correction_model": "writer-model",
            "evaluation_enabled": True,
            "evaluate_provider": "anthropic",
            "evaluate_model": "review-model",
        }
    )

    reading, _names, proofreading, review = (line.text() for line in panel.findChildren(UsesLine))
    assert "scanreader" in reading
    assert "writer-model" in proofreading
    assert "OpenAI" in proofreading
    assert "review-model" in review
    assert "Anthropic" in review


@pytest.mark.gui
@pytest.mark.criterion("Preview_Preprocessing_Shows_Before_And_After")
def test_the_preview_shows_the_page_before_and_after(
    main_window, driver, qtbot, monkeypatch, tmp_path: Path, sample_png: Path
) -> None:
    """
    Given  a documents folder with a scan
    When   a preview of the image preparation is asked for
    Then   its window shows the page as it is and the page as it is prepared
    """
    from PySide6.QtWidgets import QDialog, QLabel  # noqa: PLC0415

    from teachers_teammate.config import OcrConfig  # noqa: PLC0415

    documents = tmp_path / "documents"
    documents.mkdir()
    (documents / "scan.png").write_bytes(sample_png.read_bytes())
    monkeypatch.setattr(driver.config_panel(), "get_input_dir", lambda: str(documents))
    shown: list[list[str]] = []

    class _Dialog(QDialog):
        def exec(self) -> int:
            shown.append([label.text() for label in self.findChildren(QLabel)])
            return 0

    monkeypatch.setattr(preprocess_module, "QDialog", _Dialog)

    preview = main_window.findChild(PreprocessPreview)
    preview.request(OcrConfig(preprocess_method=PreprocessMethod.NONE))
    qtbot.waitUntil(lambda: bool(shown), timeout=THREAD_WAIT_MS)

    assert "Original" in shown[0]
    assert "Processed (unchanged)" in shown[0]
