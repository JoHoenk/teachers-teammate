"""What a start-up asks for by itself: the release feed once, and nothing else.

Every other GUI test neutralises the start-up — the update check, the readiness check, the
program starts.  These two build the window on a teacher's folder the way the entry point builds
it, with the release feed replaced by a stand-in and every program start, model download and
Ollama search recorded.  What they hold is the rule that nothing starts by itself: no download,
no installer or server started, no search of the network, and only the saved Ollama address is
contacted.
"""

from __future__ import annotations

from pathlib import Path
import socket
import subprocess
from typing import TYPE_CHECKING, Any

import pytest

import teachers_teammate
from teachers_teammate.composition import Overrides, build_app_services
from teachers_teammate.application.ai_resources import OllamaServerService
from teachers_teammate.infrastructure.settings_store import TomlSettingsFile
from teachers_teammate.domain.local_models import LocalModel
from teachers_teammate.domain.ollama_discovery import DiscoveryScope
from teachers_teammate.gui import _settings_file
from teachers_teammate.gui._main_window import MainWindow
from teachers_teammate.gui._qsettings import app_settings
from teachers_teammate.gui.composition import build_main_window
from teachers_teammate.infrastructure.model_files import ModelStore
from tests._qt_events import deliver_queued_events
from tests.gui._gui_harness import drain

if TYPE_CHECKING:
    from collections.abc import Iterable


#: The programs a start-up may start: the queries for a graphics card the model advice asks for.
#: Nothing else is started — no installer, no server, no download.
HARDWARE_QUERIES = frozenset({"nvidia-smi", "rocm-smi", "amd-smi"})

#: The address the settings name: nothing listens there, so the readiness check finds a stopped
#: server instead of asking whatever runs on this computer.
NOWHERE = "http://127.0.0.1:9"
NOWHERE_ADDRESS = ("127.0.0.1", 9)

#: A teacher's saved setup, on a folder with one text file in it.  Every key is one the schema
#: knows, so loading it shows no notice.  Proofreading asks the Ollama server, which the readiness
#: check therefore finds stopped — the state that makes it look for one on this computer.
SETTINGS = {
    "ollama_url": NOWHERE,
    "ocr_engine": "ppocr",
    "language": "English",
    "correction_enabled": True,
    "correction_provider": "ollama",
    "correction_model": "llama3.2:latest",
    "evaluation_enabled": False,
    "anonymization_enabled": False,
    "docx_enabled": True,
    "text_enabled": False,
    "text_anonymized_enabled": False,
}


@pytest.fixture
def folder(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Return the empty folder the app belongs to: its settings, data and cache in one place."""
    root = tmp_path.resolve()
    monkeypatch.setenv("TEACHERS_TEAMMATE_TMPDIR", str(root))
    return root


@pytest.fixture(autouse=True)
def _a_released_build(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make this build a released one: a development version asks nobody for a release."""
    monkeypatch.setattr(teachers_teammate, "__version__", "0.1.0")


@pytest.fixture
def feed() -> list[tuple[str, str]]:
    """Return the asks of the stand-in feed the window's update check reads: one per ask."""
    return []


def _answered(asks: list[tuple[str, str]]) -> Any:
    """Return the newest release the update check reads, counting the asks in *asks*."""
    return lambda: asks.append(("v1.0.0", "https://example.invalid/release")) or asks[-1]


class _NotInstalled:
    """A program that is not installed, as ``subprocess.run`` reads one."""

    def __init__(self, args: object) -> None:
        self.args = args
        self.returncode = 1
        self.stdout = ""
        self.stderr = ""

    def __enter__(self) -> _NotInstalled:
        return self

    def __exit__(self, *_exc: object) -> None:
        return None

    def communicate(self, _input: object = None, timeout: float | None = None) -> tuple[str, str]:
        _ = timeout
        return "", ""

    def poll(self) -> int:
        return self.returncode


@pytest.fixture
def started(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """Record every program a start-up starts, each answering that it is not installed."""
    started: list[list[str]] = []

    def recording_popen(args: list[str], *rest: object, **kwargs: object) -> _NotInstalled:
        started.append(list(args))
        return _NotInstalled(args)

    monkeypatch.setattr(subprocess, "Popen", recording_popen)
    return started


@pytest.fixture
def downloads(monkeypatch: pytest.MonkeyPatch) -> list[list[LocalModel]]:
    """Record every model download a start-up begins, and fail the start that begins one."""
    downloads: list[list[LocalModel]] = []

    def recording_download(
        self: ModelStore, models: Iterable[LocalModel], **_kwargs: object
    ) -> None:
        downloads.append(list(models))
        raise AssertionError("the start-up began a model download")

    monkeypatch.setattr(ModelStore, "download", recording_download)
    return downloads


@pytest.fixture
def searches(monkeypatch: pytest.MonkeyPatch) -> list[DiscoveryScope]:
    """Record how far every Ollama search at start-up looked, without searching anywhere."""
    searched: list[DiscoveryScope] = []

    def recording_search(
        self: OllamaServerService,
        scope: DiscoveryScope = DiscoveryScope.THIS_COMPUTER,
        **_kw: object,
    ) -> list[object]:
        searched.append(scope)
        return []

    monkeypatch.setattr(OllamaServerService, "discover_ollama_servers", recording_search)
    return searched


@pytest.fixture
def asked(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, int]]:
    """Record every address a start-up connects to, in front of the suite's own guard."""
    asked: list[tuple[str, int]] = []
    connect = socket.socket.connect
    create_connection = socket.create_connection

    def note(address: object) -> None:
        if isinstance(address, tuple) and len(address) >= 2:
            asked.append((str(address[0]), int(address[1])))

    def recording_connect(self: socket.socket, address: object) -> None:
        note(address)
        connect(self, address)  # ty: ignore[invalid-argument-type]

    def recording_create_connection(
        address: tuple, *args: object, **kwargs: object
    ) -> socket.socket:
        note(address)
        return create_connection(address, *args, **kwargs)  # ty: ignore[invalid-argument-type]

    monkeypatch.setattr(socket.socket, "connect", recording_connect)
    monkeypatch.setattr(socket, "create_connection", recording_create_connection)
    return asked


def _start(
    folder: Path, feed: list[tuple[str, str]], *, check_for_updates: bool, qtbot: Any
) -> MainWindow:
    """Write the teacher's folder and settings, then build the window the entry point builds."""
    (folder / "in").mkdir()
    (folder / "in" / "page.txt").write_text("a page of an essay\n", encoding="utf-8")
    TomlSettingsFile().save(
        folder / "ocr.toml",
        {
            **SETTINGS,
            "check_for_updates": check_for_updates,
            "input": (folder / "in").as_posix(),
            "output": (folder / "out").as_posix(),
        },
    )
    # This build has run here before: an unseen version offers the Setup Assistant, a modal
    # window over the start-up.
    store = app_settings()
    store.setValue(_settings_file.APP_VERSION_KEY, teachers_teammate.__version__)
    store.sync()
    services = build_app_services(overrides=Overrides(releases=_answered(feed)))
    window = build_main_window(app_service=services)
    qtbot.addWidget(window)
    window.show()
    return window


def _settle(qtbot: Any, searches: list[DiscoveryScope]) -> None:
    """Wait until the readiness check has answered, then for every task it started to end.

    The check starts half a second after the window; finding the saved server stopped, it looks
    for one on this computer, and that search is the last answer a start-up gives.
    """
    qtbot.waitUntil(lambda: bool(searches), timeout=20_000)
    drain(qtbot, timeout=20_000)
    deliver_queued_events()


@pytest.mark.rule("Downloads_Only_On_Request")
@pytest.mark.rule("Ollama_Search_On_Request")
@pytest.mark.gui
@pytest.mark.real_update_check
@pytest.mark.criterion("Check_For_Updates_At_Start_Once_Per_Start")
def test_a_start_up_asks_the_feed_once_and_starts_nothing_else(
    qtbot: Any,
    folder: Path,
    feed: list[tuple[str, str]],
    started: list[list[str]],
    downloads: list[list[LocalModel]],
    searches: list[DiscoveryScope],
    asked: list[tuple[str, int]],
) -> None:
    """
    Given  a teacher's folder with the update check on, and a stand-in release feed
    When   the main window is built the way the entry point builds it
    Then   it asks the feed exactly once, starts nothing but the graphics-card query, and
           contacts no server other than the one the settings name
    """
    _start(folder, feed, check_for_updates=True, qtbot=qtbot)
    _settle(qtbot, searches)

    assert len(feed) == 1
    assert {Path(argv[0]).name for argv in started} <= HARDWARE_QUERIES, started
    assert downloads == []
    # The check found the saved server stopped and looked for one on this computer, never further.
    assert searches == [DiscoveryScope.THIS_COMPUTER]
    assert set(asked) <= {NOWHERE_ADDRESS}, "the start-up contacted more than the saved server"


@pytest.mark.rule("Downloads_Only_On_Request")
@pytest.mark.gui
@pytest.mark.real_update_check
@pytest.mark.criterion("Check_For_Updates_At_Start_Can_Be_Switched_Off")
def test_a_start_up_asks_the_feed_nothing_when_the_teacher_switched_it_off(
    qtbot: Any,
    folder: Path,
    feed: list[tuple[str, str]],
    started: list[list[str]],
    downloads: list[list[LocalModel]],
    searches: list[DiscoveryScope],
    asked: list[tuple[str, int]],
) -> None:
    """
    Given  a teacher's folder with the update check switched off
    When   the main window is built the way the entry point builds it
    Then   the feed is asked nothing, and the rest of the start-up is unchanged
    """
    _start(folder, feed, check_for_updates=False, qtbot=qtbot)
    _settle(qtbot, searches)

    assert feed == []
    assert {Path(argv[0]).name for argv in started} <= HARDWARE_QUERIES, started
    assert downloads == []
    assert searches == [DiscoveryScope.THIS_COMPUTER]
    assert set(asked) <= {NOWHERE_ADDRESS}, "the start-up contacted more than the saved server"
