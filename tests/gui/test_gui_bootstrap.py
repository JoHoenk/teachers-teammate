"""Entry-point / bootstrap regression guards for the GUI.

These cover the seams that previously shipped untested and let launch-time aborts
through: ``create_app`` icon/theme ordering, the ``main_gui`` launch path, and the
window's ``closeEvent`` thread teardown.
"""

from __future__ import annotations

import runpy
import sys

import pytest
from PySide6.QtWidgets import QApplication, QWidget

from teachers_teammate import composition as app_composition
from teachers_teammate.gui import _app_bootstrap
from teachers_teammate.gui import composition as gui_composition
from teachers_teammate.gui._app_bootstrap import create_app, finish_process
from teachers_teammate.gui._app_bootstrap import main_gui
from teachers_teammate.gui.composition import build_main_window
from tests._qt_events import deliver_queued_events

from ._gui_harness import assert_no_running_threads, neutralize_gui_threads


@pytest.fixture(autouse=True)
def _hermetic_gui(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("TEACHERS_TEAMMATE_TMPDIR", str(tmp_path / "storage"))
    neutralize_gui_threads(monkeypatch)


@pytest.mark.gui
def test_create_app_returns_configured_singleton(qtbot) -> None:
    """
    Given  a running Qt test session
    When   create_app() is called twice
    Then   it returns the same QApplication instance with the app name set
    """
    app1 = create_app(apply_theme=False)
    app2 = create_app(apply_theme=False)
    assert app1 is app2
    assert app1.applicationName() == "teachers-teammate"


@pytest.mark.gui
def test_create_app_invokes_icon_factory_after_app_exists(qtbot) -> None:
    """
    Given  an icon_factory that inspects whether a QApplication exists
    When   create_app() is called with it
    Then   the factory runs only after the QApplication is constructed
           (guards the 'QPixmap before QGuiApplication' regression)
    """
    seen: dict[str, bool] = {}

    def factory():
        seen["app_existed"] = QApplication.instance() is not None

    create_app(icon_factory=factory, apply_theme=False)
    assert seen["app_existed"] is True


@pytest.mark.gui
def test_create_app_apply_theme_sets_stylesheet(qtbot) -> None:
    """
    Given  the application
    When   create_app(apply_theme=True) is called
    Then   a (qdarkstyle) stylesheet is applied
    """
    app = create_app(apply_theme=True)
    assert app.styleSheet() != ""


@pytest.mark.gui
def test_main_gui_constructs_and_shows_window(qtbot, monkeypatch) -> None:
    """
    Given  exec/exit stubbed so launch does not block
    When   main_gui() runs with an injected window factory
    Then   it constructs and shows the window without raising
    """
    monkeypatch.setattr(QApplication, "exec", lambda self: 0)
    monkeypatch.setattr(sys, "exit", lambda *a: None)
    shown: list[QWidget] = []

    def factory():
        win = build_main_window()
        qtbot.addWidget(win)
        shown.append(win)
        return win

    main_gui(window_factory=factory, start=_app_bootstrap.GuiStart())
    assert shown and shown[0].isVisible()


@pytest.mark.gui
def test_the_window_is_built_after_this_computers_names_are_looked_up(monkeypatch) -> None:
    """
    Given  the GUI's composition root, which builds the window a process starts
    When   it builds the main window
    Then   it starts the lookup of this computer's own names first, so no widget waits for the
           network to say where a step runs
    """
    order: list[str] = []
    groups = object()
    monkeypatch.setattr(gui_composition, "warm_up_own_host_names", lambda: order.append("lookup"))
    monkeypatch.setattr(
        gui_composition, "build_app_services", lambda: order.append("services") or None
    )
    monkeypatch.setattr(gui_composition, "window_services", lambda _services: groups)
    monkeypatch.setattr(gui_composition, "MainWindow", lambda **_kw: order.append("window"))

    gui_composition.build_main_window()

    assert order == ["lookup", "services", "window"]


@pytest.mark.gui
def test_main_window_close_saves_settings_and_stops_threads(qtbot, monkeypatch) -> None:
    """
    Given  an open main window
    When   it is closed
    Then   settings are saved and no background thread is left running
    """
    win = build_main_window()
    qtbot.addWidget(win)
    saved: list[bool] = []
    monkeypatch.setattr(win, "_save_settings", lambda **_kw: saved.append(True))
    win.show()
    deliver_queued_events()
    win.close()
    deliver_queued_events()
    assert saved == [True]
    assert_no_running_threads(win)


@pytest.mark.gui
def test_finish_process_exits_normally_without_a_live_long_job(monkeypatch) -> None:
    """
    Given  no long job still running after its window closed
    When   the process is finished with code 3
    Then   the normal exit function gets the code and no hard exit happens
    """
    from teachers_teammate.gui import _long_job  # noqa: PLC0415

    monkeypatch.setattr(_long_job, "_LIVE", set())
    exits: list[int] = []
    hard: list[int] = []

    finish_process(3, exit_fn=exits.append, hard_exit=hard.append)

    assert exits == [3]
    assert hard == []


@pytest.mark.gui
def test_finish_process_hard_exits_while_a_long_job_runs(monkeypatch) -> None:
    """
    Given  a long job that is still running (destroying it would abort the process)
    When   the process is finished with code 0
    Then   the process ends without the normal exit, which would destroy the thread
    """
    from teachers_teammate.gui import _long_job  # noqa: PLC0415

    class _Running:
        def isRunning(self) -> bool:
            return True

    monkeypatch.setattr(_long_job, "_LIVE", {_Running()})
    exits: list[int] = []
    hard: list[int] = []

    finish_process(0, exit_fn=exits.append, hard_exit=hard.append, shutdown_logging=lambda: None)

    assert hard == [0]
    assert exits == []


@pytest.mark.gui
def test_a_long_job_that_finished_does_not_force_a_hard_exit(monkeypatch) -> None:
    """
    Given  a long job that has finished meanwhile
    When   the process is finished
    Then   the normal exit is used
    """
    from teachers_teammate.gui import _long_job  # noqa: PLC0415

    class _Done:
        def isRunning(self) -> bool:
            return False

    monkeypatch.setattr(_long_job, "_LIVE", {_Done()})
    exits: list[int] = []

    finish_process(0, exit_fn=exits.append, hard_exit=lambda _c: exits.append(-1))

    assert exits == [0]


@pytest.mark.gui
def test_the_gui_entry_point_injects_the_add_on_folder_first(monkeypatch) -> None:
    """
    Given  a wheel install, where nothing else put the add-on folder on sys.path
    When   the process is started through the gui entry point
    Then   the add-on folder is injected on the way in, before the window is built, and
           main_gui gets the window factory and the start the root built
    """
    calls: list[str] = []
    handed: dict[str, object] = {}

    def _inject() -> None:
        calls.append("inject")

    def _main_gui(**kwargs: object) -> None:
        handed.update(kwargs)
        calls.append("window")

    monkeypatch.setattr(app_composition, "inject_addon_packages_dir", _inject)
    monkeypatch.setattr(gui_composition, "gui_start", lambda: "the start")
    monkeypatch.setattr(_app_bootstrap, "main_gui", _main_gui)

    # Run the module afresh, after the patches and without leaving it in sys.modules.
    entry = runpy.run_module("teachers_teammate.gui.__main__")
    entry["main"]()

    assert calls == ["inject", "window"]
    assert handed["window_factory"] is entry["build_main_window"]
    assert handed["start"] == "the start"
