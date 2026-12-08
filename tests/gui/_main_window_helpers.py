"""The doubles and the helpers the main window's tests share."""

from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar

import pytest
from PySide6.QtWidgets import QAbstractButton, QApplication, QLabel, QWidget

from teachers_teammate.composition import FileParts, build_app_services
from teachers_teammate.application.ports import SettingsStore
from teachers_teammate.application.documents import QueueEntry, StageState
from teachers_teammate.application.ai_resources import ModelRecommendationService
from teachers_teammate.application.run import RunChecks, RunPreflight
from teachers_teammate.application.settings import SettingsService
from teachers_teammate.domain.requirements import (
    IssueKind,
    MemoryShortfall,
    RequirementIssue,
)
from teachers_teammate.domain.hardware_profile import (
    DetectionReason,
    HardwareDetection,
    HardwareProfile,
)
from teachers_teammate.gui import _dialogs, _handles, _theme
from teachers_teammate.gui import _main_window as main_window_module
from teachers_teammate.gui._panel_values import PanelValues
from teachers_teammate.gui._main_window import MainWindow
from teachers_teammate.gui._run_start import RunStartController
from teachers_teammate.gui._readiness_controller import ReadinessController
from teachers_teammate.gui._settings_file import SettingsFile
from teachers_teammate.gui.composition import build_main_window
from teachers_teammate.texts._types import Answer, Notice, Question, StandardButton
from tests.e2e._drivers import MainWindowDriver
from tests.conftest import make_config

from tests.fakes.memory_settings import MemorySettings, SharedMemorySettings

from ._gui_harness import (
    DummyWorker,
    app_services,
    drain,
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

#: How long a background thread and the notice it queues may take: a loaded runner is slow.
THREAD_WAIT_MS = 10_000


def _answer_questions(monkeypatch, *, yes: bool) -> list[Question]:
    """Answer every question with *yes*; return the questions asked."""
    asked: list[Question] = []

    def ask(_parent: object, question: Question) -> bool:
        asked.append(question)
        return yes

    monkeypatch.setattr(_dialogs, "ask", ask)
    return asked


_REAL_CONFIRM_DATA_FLOW = RunStartController._confirm_data_flow_then


class _SpontaneousClose:
    """A close event as the window's X sends it (``spontaneous()`` is true)."""

    def __init__(self) -> None:
        self.ignored = False
        self.accepted = False

    def spontaneous(self) -> bool:
        return True

    def ignore(self) -> None:
        self.ignored = True

    def accept(self) -> None:
        self.accepted = True


def _running_worker(main_window) -> DummyWorker:
    worker = DummyWorker(None)
    worker.start()
    main_window._run_controller._worker = worker
    return worker


def _menu(window: MainWindow, title: str):
    return next(a.menu() for a in window.menuBar().actions() if a.text() == title)


_REAL_REMEMBER_VERSION = SettingsFile._remember_version  # the autouse fixture replaces it


def _make_first_start_window(qtbot, monkeypatch, tmp_path: Path, detection) -> MainWindow:
    """Create a MainWindow that takes the first-start path (no ocr.toml).

    The assistant opens on top of the window; it is cancelled here, which is the way out
    that leaves today's setup in place.
    """
    from PySide6.QtWidgets import QDialog  # noqa: PLC0415
    from teachers_teammate.gui.setup import SetupAssistant  # noqa: PLC0415

    no_update_check(monkeypatch)
    monkeypatch.setattr(ReadinessController, "start_check", lambda self, **_kw: None)
    monkeypatch.setattr(SetupAssistant, "exec", lambda self: QDialog.DialogCode.Rejected)
    monkeypatch.setattr(SettingsService, "resolve_config_path", lambda self, explicit: None)
    monkeypatch.setattr(
        SettingsService,
        "default_config_path",
        lambda self: tmp_path / "ocr.toml",
    )
    monkeypatch.setattr(
        ModelRecommendationService, "detect_hardware", lambda self, url, **_kw: detection
    )
    win = build_main_window(app_service=real_service(), worker_factory=DummyWorker)
    qtbot.addWidget(win)
    return win


def _queue_a(main_window) -> None:
    """Queue /tmp/a.png without a scan of the folder."""
    main_window.queue.set_queue([queue_entry("/tmp/a.png")])
    MainWindowDriver(main_window).table().selectRow(0)


def _capture_stage_run(main_window, monkeypatch, cfg, stage: str):
    """Trigger a right-click stage run and return the config the worker would get."""
    _queue_a(main_window)
    monkeypatch.setattr(
        MainWindowDriver(main_window).config_panel().values, "to_config", lambda: cfg
    )
    monkeypatch.setattr(
        main_window._services.commands,
        "invalidate_from_stage",
        lambda config, **k: (),
    )
    started: list = []
    monkeypatch.setattr(main_window._run_controller, "start", lambda *a, **k: started.append(a))
    main_window._run_start.start_stage(["/tmp/a.png"], stage)
    wait_until(lambda: bool(started))
    return started[0][0]


_SHORTFALL = MemoryShortfall("qwen3.5:9b", 7.0, 6.0)


def _online_proofreading_config(tmp_path: Path):
    return make_config(
        tmp_path,
        ocr_engine="ppocr",
        correction_enabled=True,
        correction_provider="openai",
    )


class _Confirmations:
    """Stand-in for the data-flow question: records the body, answers with a chosen button.

    ``clicks`` is the label of the button to press; ``"Cancel"`` stands for the platform's
    Cancel button, which carries no label of its own.
    """

    clicks = "Continue"
    remember = False
    texts: ClassVar[list[str]] = []


@pytest.fixture
def confirm_box(monkeypatch):
    """Replace the data-flow question and the settings store; return the recorder."""
    _Confirmations.clicks, _Confirmations.remember, _Confirmations.texts = "Continue", False, []
    SharedMemorySettings.shared = {}
    monkeypatch.setattr(RunStartController, "_confirm_data_flow_then", _REAL_CONFIRM_DATA_FLOW)

    def choose(_parent: object, question: Question) -> Answer:
        _Confirmations.texts.append(question.body)
        if _Confirmations.clicks == "Cancel":
            return Answer(None, _Confirmations.remember)
        return Answer(question.choices[0], _Confirmations.remember)

    monkeypatch.setattr(_dialogs, "choose", choose)
    monkeypatch.setattr(main_window_module, "app_settings", SharedMemorySettings)
    return _Confirmations


def _queue_with_text(window: MainWindow, folder: Path, texts: dict[str, str]) -> list[str]:
    """Queue one row per *texts* key (a file name in *folder*) holding that extracted text.

    Each row gets a real stored document, because every writer reads the texts from the store
    rather than from the row.
    """
    folder.mkdir(parents=True, exist_ok=True)
    cfg = make_config(folder.parent)
    MainWindowDriver(window).config_panel().values.to_config = lambda: cfg  # ty: ignore[invalid-assignment]
    ids = [str(folder / name) for name in texts]
    rows: list[QueueEntry] = []
    for source_id, name, text in zip(ids, texts, texts.values(), strict=True):
        source = Path(source_id)
        # A test may have written the file already; its content is what the work is keyed by.
        if not source.exists():
            source.write_text(f"page of {source.name}", encoding="utf-8")
        if text:
            store_document(cfg, source, raw=text)
        rows.append(
            queue_entry(
                source_id,
                name,
                ocr=StageState.DONE if text else StageState.NONE,
                has_text=bool(text),
            )
        )
    window.queue.set_queue(rows)
    return ids


def _pick_folder(monkeypatch, folder: Path) -> None:
    monkeypatch.setattr(_dialogs, "pick_folder", lambda *_a, **_k: folder)


def _pick_file(monkeypatch, path: Path) -> None:
    monkeypatch.setattr(_dialogs, "save_file", lambda *_a, **_k: path)


def _capture_warnings(monkeypatch) -> list[Notice]:
    return record_notices(monkeypatch)


def _detection() -> HardwareDetection:
    """Return a detection of an 8 GB card, as a finished probe would."""
    return HardwareDetection(
        profile=HardwareProfile.CARD_8GB,
        reason=DetectionReason.GPU_DETECTED,
        gpu_name="Test GPU",
        memory_gb=8.0,
    )


@pytest.fixture
def ready_window(qtbot, monkeypatch, workers) -> MainWindow:
    """A MainWindow whose readiness check is the real one (the shared fixture silences it)."""
    monkeypatch.setattr(MainWindow, "_load_toml_if_present", lambda self: None)
    no_update_check(monkeypatch)

    def _worker(config, files=None, run_service=None) -> DummyWorker:
        workers.append(DummyWorker(config, files, run_service))
        return workers[-1]

    win = build_main_window(app_service=real_service(), worker_factory=_worker)
    qtbot.addWidget(win)
    return win


def _preflight_returns(monkeypatch, result: RunPreflight) -> list[dict]:
    """Make every preflight answer *result*; return the keyword arguments of each call."""
    calls: list[dict] = []

    def answer(self, config, **kwargs):
        calls.append(kwargs)
        return result

    monkeypatch.setattr(RunChecks, "check_run_preflight", answer)
    return calls


_MISSING_KEY = RunPreflight(
    stage="correction",
    stage_issues=(RequirementIssue(IssueKind.KEY_MISSING, provider="mistral_eu"),),
)


def _line(window: MainWindow) -> str:
    return MainWindowDriver(window).readiness_line().label.text()


def _buttons(window: MainWindow) -> list[str]:
    return [b.text() for b in MainWindowDriver(window).readiness_buttons() if not b.isHidden()]


def _settle(qtbot, controller: ReadinessController) -> None:
    """Wait until no check is scheduled or running and every answer was handled."""
    drain(qtbot, until=lambda: not controller._debounce.isActive())


def _window_with_update_setting(qtbot, monkeypatch, value: bool | None) -> tuple[MainWindow, list]:
    """Build a MainWindow whose panel starts with *value* for ``check_for_updates``.

    ``None`` leaves the key out of the settings dict, which is what an ``ocr.toml``
    written before the switch existed looks like.  Returns the window and the list of
    update checks it asked for.
    """
    asked = record_update_checks(monkeypatch)
    monkeypatch.setattr(MainWindow, "_load_toml_if_present", lambda self: None)
    monkeypatch.setattr(ReadinessController, "start_check", lambda self, **_kw: None)
    real = PanelValues.defaults

    def defaults(input_dir):
        values = real(input_dir)
        if value is None:
            values.pop("check_for_updates", None)
        else:
            values["check_for_updates"] = value
        return values

    monkeypatch.setattr(PanelValues, "defaults", defaults)
    win = build_main_window(app_service=real_service(), worker_factory=DummyWorker)
    qtbot.addWidget(win)
    return win, asked


def _answer_with(monkeypatch, *, index: int = 0, cancel: bool = False) -> list[Question]:
    """Answer every question with its *index*-th button, or with Cancel; return what was asked."""
    asked: list[Question] = []

    def choose(_parent: object, question: Question) -> Answer:
        asked.append(question)
        return Answer(None if cancel else question.choices[index], False)

    monkeypatch.setattr(_dialogs, "choose", choose)
    return asked


#: Everything inside the window that the app walkthrough finds by object name.
_WALKTHROUGH_WIDGETS = (
    _handles.RUN_BUTTON,
    _handles.STOP_BUTTON,
    _handles.EXPORT_BUTTON,
    _handles.MAIN_TABS,
    _handles.RESULTS_TABLE,
    _handles.INPUT_FOLDER_BUTTON,
    _handles.INPUT_PATH,
    _handles.OUTPUT_PATH,
    _handles.OUTPUT_FOLDER_BUTTON,
    _handles.CHECK_PAGE,
    _handles.READ_VIEW,
    _handles.FINAL_VIEW,
    _handles.FINAL_VIEW_BUTTON,
    _handles.ITEM_LIST,
    _handles.CHECKED_BUTTON,
)
#: The menu entries it triggers.
_WALKTHROUGH_ACTIONS = (
    _handles.ALL_SETTINGS,
    _handles.SYSTEM_MONITOR,
    _handles.SETUP_ASSISTANT,
    _handles.USER_GUIDE,
    _handles.LICENSES,
    _handles.ABOUT,
)


def _top_level(name: str) -> list[QWidget]:
    """Return the windows of the app, visible or not, that carry the object name *name*."""
    return [widget for widget in QApplication.topLevelWidgets() if widget.objectName() == name]


def _settings_file_window(
    qtbot,
    monkeypatch,
    folder: Path,
    *,
    content: bytes = b"this is not toml",
    settings: SettingsStore | None = None,
) -> MainWindow:
    """Open a MainWindow whose ``ocr.toml`` in *folder* is a file the app cannot read.

    The window reads that file as it opens, so a test never loads a second time: a second load
    would leave a second copy beside the file.
    """
    config_path = folder / "ocr.toml"
    config_path.write_bytes(content)
    monkeypatch.setattr(ReadinessController, "start_check", lambda self, **_kw: None)
    monkeypatch.setattr(
        "teachers_teammate.application.settings.SettingsService.resolve_config_path",
        lambda self, _: config_path,
    )
    win = build_main_window(app_service=build_app_services(files=FileParts(settings=settings)))
    qtbot.addWidget(win)
    return win


def _files_in(folder: Path) -> list[str]:
    """Return the names of the files in *folder*, sorted."""
    return sorted(path.name for path in folder.iterdir())
