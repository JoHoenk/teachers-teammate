"""The guards and the walk itself: what every journey of the app runs on.

A journey is one walk of the real main window: it writes its own settings and documents, clicks
what a teacher clicks, and checks what a teacher would see.  This module holds what the journeys
share — the guards that catch a dialog nobody asked for, a slot that raises and a walk that hangs;
the settle, the wait and the screenshots; the shape of the result — and :class:`Walk`, the base a
journey subclasses with its steps (the ``_journey_<name>.py`` modules beside it).

Only what a bundle carries is imported.  A shipped app mounts this file and the journey modules
beside the walkthrough, and the runner makes that folder importable for the digests its build
recorded (``teachers_teammate.frozen_modes.run_script``): nothing of ``tests`` is imported here,
and no folder is added to ``sys.path`` (``tests/harness/test_walkthrough_imports.py``).
"""

from __future__ import annotations

try:  # Bazel and a checkout hold the driver as a module of this package
    from tests.e2e._drivers import DriverError, MainWindowDriver, wait_for
    from tests.e2e._stand_in import ProofreadingSetup
except (
    ModuleNotFoundError
):  # a bundle mounts the driver beside the script, and no folder joins sys.path
    from _drivers import DriverError, MainWindowDriver, wait_for  # ty: ignore[unresolved-import]
    from _stand_in import ProofreadingSetup  # ty: ignore[unresolved-import]

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
import dataclasses
import faulthandler
import json
import logging
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import traceback
import urllib.request
from typing import Any, cast
from docx import Document
from PySide6.QtCore import (
    QCoreApplication,
    QEvent,
    QObject,
    Qt,
    QtMsgType,
    QTimer,
    qInstallMessageHandler,
    qVersion,
)
from PySide6.QtGui import (
    QAction,
    QCloseEvent,
    QContextMenuEvent,
    QKeyEvent,
    QPixmap,
    QTextCursor,
    QTextDocumentFragment,
)
from PySide6.QtWidgets import (
    QAbstractButton,
    QApplication,
    QDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QMenu,
    QPushButton,
    QTableWidget,
    QTabWidget,
    QTextEdit,
    QWidget,
)
from teachers_teammate.application.documents import CheckDocument, ItemKind, StageState
from teachers_teammate.application.run import RunService
from teachers_teammate.composition import AppServices, build_app_services
from teachers_teammate.config import Config
from teachers_teammate.domain.data_location import DataFlow, DataFlowStage
from teachers_teammate.infrastructure.settings_store import TomlSettingsFile
from teachers_teammate.domain.output_files import DOCX_SUFFIX, output_path
from teachers_teammate.domain.run_events import (
    FileDone,
    FileStarted,
    QueueReading,
    RunFinished,
    StepSource,
    StepStarted,
)
from teachers_teammate.domain.run_summary import FileStatus, RunStatus, RunSummary
from teachers_teammate.gui import _handles
from teachers_teammate.gui._app_bootstrap import app_icon, create_app
from teachers_teammate.gui.composition import build_main_window
from teachers_teammate.gui._background import background_activity, wait_for_background_tasks
from teachers_teammate.gui._dialogs import SHOW, Asked, answering
from teachers_teammate.gui._main_window import MainWindow
from teachers_teammate.gui._queue_model import QueueModel
from teachers_teammate.gui._results_table import ResultsTable
from teachers_teammate.gui._long_job import long_jobs_running
from teachers_teammate.gui._worker import OCRWorker
from teachers_teammate.gui.settings import SettingsPage, SettingsWindow
from teachers_teammate.infrastructure.preview_image_store import PreviewImageStore
from teachers_teammate.infrastructure.result_cache import ResultFolders
from teachers_teammate.infrastructure.storage_root import artifacts_root, resolve_data_folder
from teachers_teammate.infrastructure.state_repository import StateRepository
from teachers_teammate import __version__
from teachers_teammate.texts import dialogs as dlg
from teachers_teammate.texts import main_window as win
from teachers_teammate.texts._types import Answer, StandardButton

# ── what the walk waits for ──────────────────────────────────────────────────
#: A step that opens a window or waits for a redraw.
UI_S = 10.0
#: One run over the three documents.
RUN_S = 180.0
#: The whole walk; the watchdog ends the process at this point, so a deadlock cannot run into
#: the CI job's own limit.  Well under the Bazel target's timeout, so the result is written first.
WALK_S = 600.0
#: The upgrade walk: it starts on the data of an earlier version and runs it through the reader
#: once more.
UPGRADE_WALK_S = 900.0
#: How long the walk waits for the app's background tasks after a window closed.  A hardware probe
#: is a subprocess with a 5 s limit of its own, and a cold machine is slower than that.
BACKGROUND_MS = 30_000
#: How many Qt warnings the result keeps.
QT_MESSAGES_KEPT = 200
#: How often the modal guard looks for a window the step did not open.
MODAL_POLL_MS = 200
#: ``EDIT_COMMIT_DELAY_MS``: the Check tab stores 400 ms after the last key.
EDIT_COMMIT_S = 0.4

#: Where the proofreading stand-in reports the requests it answered
#: (``tests.fakes.fake_ollama.FakeOllama``); the walk reads it over HTTP, in a bundle too.
RECEIVED_PATH = "/_received"


#: The folder below ``root`` the journey's documents sit in, and where its results go.
INPUT_FOLDER = "Eingang mit Leerzeichen"
OUTPUT_FOLDER = "Ausgabe"


class _Failed(DriverError):
    """One condition of a step did not hold; the message says which."""


def saved_config(root: Path) -> Config:
    """Return the configuration the settings file names, built as the window builds it."""
    values = dict(TomlSettingsFile().load(root / "ocr.toml").values)
    input_text = str(values.get("input", ""))
    input_dir = Path(input_text) if input_text else Path(".")
    output_text = str(values.get("output", ""))
    return Config.from_settings(
        values,
        input_dir=input_dir,
        output_dir=Path(output_text) if output_text else input_dir,
        recursive=True,
    )


#: The settings keys that hold a folder: the app writes them back in the form it uses, so a file
#: written by other means may differ in its separators alone.
PATH_SETTINGS = ("input", "output")


def _same_setting(key: str, before: Any, after: Any) -> bool:
    """Whether the app wrote *before* back as *after*; a folder compares as a path."""
    if key in PATH_SETTINGS:
        return Path(str(before)) == Path(str(after))
    return before == after


def _state_store(config: Config) -> StateRepository:
    """Return the store of *config*'s document results, as the app keeps them."""
    cache = ResultFolders(documents=StateRepository, pages=PreviewImageStore).for_output(
        config.output_dir, debug=config.debug
    )
    return cast(StateRepository, cache.documents)


def docx_text(path: Path) -> str:
    """Return every line of *path*, paragraphs and table cells alike.

    The layout is a setting (one table per document, or plain paragraphs), so a check reads all
    of it instead of assuming one.
    """

    def of(container: Any) -> list[str]:
        lines = [paragraph.text for paragraph in container.paragraphs]
        for table in container.tables:
            for row in table.rows:
                for cell in row.cells:
                    lines.extend(of(cell))
        return lines

    return "\n".join(of(Document(str(path))))


def write_text_settings(
    root: Path,
    proofreading: ProofreadingSetup | None,
    *,
    language: str,
    models: Sequence[str] = (),
    extra: Sequence[str] = (),
) -> Path:
    """Write the settings of a journey over text files, and return the file's path.

    No page is read, so the reader is off: the run needs no reader model and spends no time on
    one.  The proofreading asks the stand-in at *proofreading*, which is on this computer unless
    the journey's model carries a cloud tag; without one nothing listens at the address, and the
    requirements check says so.  *models* are further model keys, *extra* further settings.
    """
    path = root / "ocr.toml"
    url = proofreading.url if proofreading is not None else "http://127.0.0.1:9"
    lines = [
        "check_for_updates = false",
        f'ollama_url = "{url}"',
        "recognition_enabled = false",
        'ocr_engine = "ppocr"',
        f'language = "{language}"',
    ]
    if proofreading is not None:
        lines += [f'correction_model = "{proofreading.model}"', *models]
    lines += [
        f"correction_enabled = {str(proofreading is not None).lower()}",
        "evaluation_enabled = false",
        "anonymization_enabled = false",
        *extra,
        "docx_enabled = true",
        "text_enabled = false",
        "text_anonymized_enabled = false",
        f'output = "{(root / OUTPUT_FOLDER).as_posix()}"',
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def received(url: str) -> list[dict[str, str]]:
    """Return what the stand-in server at *url* was asked, in the order it answered.

    Over HTTP on purpose: the walk compares what the app showed with what it sent, and a bundle
    has no way into the test process but the server's own route.
    """
    with urllib.request.urlopen(f"{url}{RECEIVED_PATH}", timeout=UI_S) as answer:
        body = json.load(answer)
    return [dict(one) for one in body.get("received") or ()]


def _tagged(text: str) -> bool:
    """Whether *text* holds a tag (``<b>``, ``</b>``, ``<br>``), not just a ``<`` sign.

    ``Qt.mightBeRichText`` is not always there: PySide6 attaches the QtGui half of the ``Qt``
    namespace only after something has used it.
    """
    start = text.find("<")
    while start != -1:
        end = text.find(">", start)
        if end == -1:
            return False
        first = text[start + 1 : start + 2]
        if first.isalpha() or first in ("/", "!"):
            return True
        start = text.find("<", start + 1)
    return False


def plain_words(text: str) -> str:
    """Return *text* without Qt's markup: a label bolds a phrase and the walk keeps the words."""
    if _tagged(text):
        text = QTextDocumentFragment.fromHtml(text).toPlainText()
    return " ".join(text.split())


def _squeezed(text: str) -> str:
    """Return *text* in lower case with every run of white space as one space."""
    return " ".join(text.casefold().split())


def _reads(text: str, words: str) -> bool:
    """Whether *text* holds *words*, give or take a character or two (case and spacing aside).

    The reader's runtime picks its kernels by CPU, so the same page can read a letter differently
    on two machines; what is checked is that the page was read, not that it was read to the letter.
    The slack is one edit per eight characters, at least one.  What the walk typed itself or took
    from a text file is not read by anything and is compared exactly, not with this.
    """
    needle, hay = _squeezed(words), _squeezed(text)
    if needle in hay:
        return True
    slack = max(1, len(needle) // 8)
    # Sellers' variant of the edit distance: a match may start anywhere in *hay*.
    previous = list(range(len(needle) + 1))
    for character in hay:
        current = [0]
        for index, expected in enumerate(needle, start=1):
            current.append(
                min(
                    previous[index] + 1,
                    current[index - 1] + 1,
                    previous[index - 1] + (expected != character),
                )
            )
        if current[-1] <= slack:
            return True
        previous = current
    return False


# ── the guards ───────────────────────────────────────────────────────────────


@dataclasses.dataclass(frozen=True)
class _Expected:
    """One box or picker a step says the GUI will ask, and what the teacher answers."""

    call: str
    title: str = ""
    start: Path | None = None
    mention: tuple[str, ...] = ()
    choice: str = ""
    reply: Path | None = None
    #: Whether the teacher ticks the box the question carries, as "Don't ask again" is.
    checked: bool = False
    #: Whether the system's own box or picker is shown instead of this one being answered.
    show: bool = False

    def matches(self, asked: Asked) -> bool:
        """Whether *asked* is this one: the same call, title, proposal and names."""
        if asked.call != self.call:
            return False
        item = asked.item
        if self.title and getattr(item, "title", "") != self.title:
            return False
        if self.start is not None and Path(str(getattr(item, "start", ""))) != self.start:
            return False
        body = str(getattr(item, "body", ""))
        return all(name in body for name in self.mention)


class Answers:
    """The teacher's answers: what each step expects, and everything that was asked.

    A call a step did not expect is recorded and fails that step, and so is an expectation the
    GUI never made.  Until then an unexpected question is declined and an unexpected picker
    cancelled, so the walk goes on to the assertion that would have failed anyway.
    """

    def __init__(self, step: Callable[[], str]) -> None:
        self._step = step
        #: One entry per call, in the order the GUI made them.
        self.record: list[dict[str, Any]] = []
        #: The calls no step expected, as they are said in the result.
        self.unexpected: list[str] = []
        self._expected: list[_Expected] = []
        #: What the GUI may ask at any time, such as a notice that waits for detection.
        self._allowed: list[_Expected] = []

    def expect(
        self,
        call: str,
        *,
        title: str = "",
        start: Path | None = None,
        mention: Sequence[str] = (),
        choice: str = "",
        reply: Path | None = None,
        checked: bool = False,
        show: bool = False,
    ) -> None:
        """Say that the current step will be asked *call*, and how the teacher answers.

        With *show* the answerer gives the call back to the GUI, which shows the system's own
        box or picker: the step then closes that window itself, and the app's answer is what the
        real one returns.
        """
        self._expected.append(
            _Expected(call, title, start, tuple(mention), choice, reply, checked, show)
        )

    def allow(self, call: str, *, title: str = "") -> None:
        """Say the GUI may ask *call* once, in any step, and that no step fails when it never does.

        A first start's notice about the models waits for hardware detection, which finishes
        whenever the machine finishes it — during the step that opened the window, or a later
        one.  A step's own :meth:`expect` is matched first, so an allowance never takes its answer.
        """
        self._allowed.append(_Expected(call, title))

    def __call__(self, asked: Asked) -> Any:
        """Answer *asked* the way the step said, or record it as unexpected."""
        for known in (self._expected, self._allowed):
            for index, expected in enumerate(known):
                if expected.matches(asked):
                    del known[index]
                    self._record(asked, expected=True)
                    return self._answer(asked, expected)
        self._record(asked, expected=False)
        self.unexpected.append(self._describe(asked))
        return None

    def take_unexpected(self) -> list[str]:
        """Return the calls no step expected since the last time it was asked."""
        recorded, self.unexpected = self.unexpected, []
        return recorded

    def unasked(self) -> list[str]:
        """Return what a step announced the GUI would ask and the GUI did not."""
        return [f"{expected.call}: {expected.title or '-'}" for expected in self._expected]

    def clear(self) -> None:
        """Forget what was announced: the step it belonged to is over."""
        self._expected.clear()

    def _record(self, asked: Asked, *, expected: bool) -> None:
        """Add *asked* to the record, with the step that was running."""
        self.record.append(
            {
                "step": self._step(),
                "call": asked.call,
                "title": str(getattr(asked.item, "title", "")),
                "expected": expected,
            }
        )

    @staticmethod
    def _describe(asked: Asked) -> str:
        """Return *asked* as one line for the result's ``failed`` list."""
        title = str(getattr(asked.item, "title", ""))
        return f"an unexpected {asked.call} ({title})"

    @staticmethod
    def _answer(asked: Asked, expected: _Expected) -> Any:
        """Return what the teacher does with *asked*, as the step announced it."""
        if expected.show:
            return SHOW
        if asked.call == "notify":
            return None
        if asked.call == "choose":
            choices = getattr(asked.item, "choices", ())
            chosen = next(
                (one for one in choices if expected.choice in (one.id, one.standard, one.label)),
                None,
            )
            if chosen is None:
                raise _Failed(
                    f"the question has no button {expected.choice!r}: "
                    f"{[one.id or one.standard or one.label for one in choices]}"
                )
            return Answer(chosen, checked=expected.checked)
        if asked.call == "pick_files":
            return [] if expected.reply is None else [expected.reply]
        return expected.reply


class Modals:
    """A window the step did not open: recorded, then closed, so the walk cannot hang in it.

    A line carries what the window says, its title and the sentences it lists: a bundle that
    lost a model file opens a window saying so, and the result must name it.
    """

    def __init__(self) -> None:
        #: One line per window that was closed this way, for the result.
        self.record: list[str] = []
        #: The windows the current step's check has not seen yet.
        self.unexpected: list[str] = []
        #: How many windows the current step opens itself.
        self.expected = 0
        self._closed: list[QWidget] = []

    def caught(self, window: QWidget) -> None:
        """Record *window* the first time it is caught; a second look at it says nothing."""
        if any(window is one for one in self._closed):
            return
        self._closed.append(window)
        line = window.objectName() or type(window).__name__
        title = window.windowTitle()
        said = [text for text in (title, *self._said(window, title)) if text]
        if said:
            line = f"{line}: {' / '.join(said)}"
        self.record.append(line)
        self.unexpected.append(line)

    @staticmethod
    def _said(window: QWidget, title: str) -> list[str]:
        """Return what *window* tells a teacher: its labels' sentences, without the title again."""
        lines = []
        for label in window.findChildren(QLabel):
            if not label.isVisibleTo(window):
                continue
            text = plain_words(label.text())
            if text and text not in (title, f"{title}:"):
                lines.append(text)
        return lines

    def take_unexpected(self) -> list[str]:
        """Return the windows closed since the last time it was asked."""
        recorded, self.unexpected = self.unexpected, []
        return recorded


class Warnings(logging.Handler):
    """Collects what the app logs at WARNING and above, with its level, as a diagnostic.

    A warning is reported, not a failure; an error line is a failure in the upgrade walk, which
    has no log file: a script run starts no logging (``frozen_modes.run_script`` dispatches before
    ``start_logging``), so what the app logs reaches the result through this handler only.
    """

    def __init__(self, into: list[str]) -> None:
        super().__init__(level=logging.WARNING)
        self._into = into

    def emit(self, record: logging.LogRecord) -> None:
        """Add *record* to the result's ``warnings``: its level, its logger and its message."""
        try:
            line = f"{record.levelname} {record.name}: {record.getMessage()}"
            if record.exc_info:
                line = f"{line}\n{self.format(record)}"
            self._into.append(line)
        except Exception:  # noqa: BLE001  # a logging handler never breaks the walk
            self._into.append(f"{record.levelname} {record.name}: <unprintable record>")


@dataclasses.dataclass(frozen=True)
class _StopPoint:
    """Where a run is to be stopped: which event, how often Stop is clicked, and what else runs."""

    when: Callable[[Any], bool]
    clicks: int
    #: What to run while the worker waits here, which is where a step asks the system what the
    #: running app holds (the ``keep-awake`` step).
    while_held: Callable[[], None] | None = None


class Recorder(QObject):
    """The worker the window starts, listened to before the window listens.

    It is the window's ``worker_factory``: it builds the real
    :class:`~teachers_teammate.gui._worker.OCRWorker`, connects its own slots first (so they run
    before the window's, which then sees a consistent table) and hands it over.  Steps 8a and 8b
    ride on the same seam: a *stop point* is a blocking connection, so the worker waits while the
    GUI thread clicks Stop, and no timing decides the outcome.
    """

    def __init__(self, *, on_stop: Callable[[], None]) -> None:
        super().__init__()
        self._on_stop = on_stop
        #: The steps each file went through, keyed by source id, in the order they started.
        self.stages: dict[str, list[str]] = {}
        #: The source ids of the files the run started, in order.
        self.started: list[str] = []
        #: What the run ended with, one per file.
        self.outcomes: list[Any] = []
        #: The whole run's summary; ``None`` until it ended.
        self.summary: RunSummary | None = None
        self.worker: OCRWorker | None = None
        self._stop_point: _StopPoint | None = None

    def begin(self) -> None:
        """Forget the last run's events, so a step reads only its own."""
        self.stages.clear()
        self.started.clear()
        self.outcomes.clear()
        self.summary = None
        self._stop_point = None
        self.worker = None

    def arm_stop_point(
        self,
        *,
        when: Callable[[Any], bool],
        clicks: int,
        while_held: Callable[[], None] | None = None,
    ) -> None:
        """Click Stop *clicks* times when the run says an event *when* accepts.

        *while_held* runs first, on the GUI thread, while the worker waits here: a step reads what
        only holds while the run goes.
        """
        self._stop_point = _StopPoint(when, clicks, while_held)

    def build(self, config: Config, files: Sequence[Path], *, run_service: RunService) -> Any:
        """Build the real worker and listen to it first; the window's factory is this method."""
        worker = OCRWorker(config, files, run_service=run_service)
        worker.progress.connect(self._on_event)
        self.worker = worker
        if self._stop_point is not None:
            worker.progress.connect(self._stop_here, Qt.ConnectionType.BlockingQueuedConnection)
        return worker

    def _on_event(self, event: Any) -> None:
        """Keep what a step of the walk reads back: the files, the steps, and how they ended."""
        if isinstance(event, QueueReading):
            self.started.append(str(event.file.resolve()))
        elif isinstance(event, FileStarted):
            self.started.append(str(event.file.resolve()))
        elif (
            isinstance(event, StepStarted)
            and event.source is StepSource.RUN
            and event.file is not None
        ):
            self.stages.setdefault(str(event.file.resolve()), []).append(str(event.step))
        elif isinstance(event, FileDone):
            self.outcomes.append(event.outcome)
        elif isinstance(event, RunFinished):
            self.summary = event.summary

    def _stop_here(self, event: Any) -> None:
        """The worker waits here while the GUI clicks Stop, so the stop has a fixed place."""
        point = self._stop_point
        if point is None or not point.when(event):
            return
        self._stop_point = None
        worker = self.worker
        if worker is not None:
            try:
                worker.progress.disconnect(self._stop_here)
            except RuntimeError, TypeError:
                pass  # already gone with the worker
        if point.while_held is not None:
            point.while_held()
        for _ in range(point.clicks):
            self._on_stop()


class Watchdog:
    """Writes the result so far and ends the process when the walk stops making progress.

    ``main`` arms it before the app services are built, because building them can hang too: a
    deadlock must end with a file and an exit code, never with the CI job's own limit.
    """

    def __init__(self, out: Path | None, seconds: float = WALK_S) -> None:
        self._out = out
        self._walk: Walk | None = None
        self._started = False
        self._timer = threading.Timer(seconds, self._fire)
        self._timer.daemon = True

    def start(self) -> None:
        """Arm the timer; ``main`` arms it, and the walk arms it again when it runs alone."""
        if not self._started:
            self._started = True
            self._timer.start()

    def stop(self) -> None:
        """Disarm it and wait for a fire that is already running; unarmed is nothing to do."""
        if not self._started:
            return
        self._timer.cancel()
        self._timer.join()

    def follow(self, walk: Walk) -> None:
        """Take the current step and the result from *walk*."""
        self._walk = walk

    def _fire(self) -> None:
        walk = self._walk
        result = walk.result() if walk is not None else empty_result()
        step = walk.current if walk is not None else "before the first step"
        result["ok"] = False
        result["failed"] = [*result["failed"], f"timed out in step {step}"]
        result["hang"] = hang_report(walk)
        if self._out is not None:
            write_result(self._out, result)
        os._exit(1)


def hang_report(walk: Walk | None) -> dict[str, Any]:
    """Return what the process was doing when the watchdog fired.

    Every thread's stack, then the app's own counters: a walk that stops making progress says where
    it stands, not only which step it was in.  Nothing here may raise, or the result is never
    written.
    """
    report: dict[str, Any] = {}
    try:
        with tempfile.TemporaryFile("w+", encoding="utf-8") as sink:
            faulthandler.dump_traceback(file=sink, all_threads=True)
            sink.seek(0)
            report["stacks"] = sink.read()
    except Exception as exc:  # noqa: BLE001 - a report that cannot be made is said, not raised
        report["stacks"] = f"unavailable: {type(exc).__name__}: {exc}"
    if walk is not None:
        try:
            report.update(walk.snapshot())
        except Exception as exc:  # noqa: BLE001
            report["snapshot"] = f"unavailable: {type(exc).__name__}: {exc}"
    return report


# ── the walk ────────────────────────────────────────────────────────────────


#: What a journey may need of the machine it runs on: the reader models of ``tests/conftest.py``, a
#: server that proofreads, a model that finds names, and a
#: system whose own secret store can be written (the keys journey's last step).
NEEDS = ("reader_models", "proofreading", "name_model", "secret_store")


@dataclasses.dataclass(frozen=True)
class Journey:
    """One walk of the app: what it sets up, the steps it runs, and what it needs.

    A journey is the unit a walk belongs to, and ``--journey`` names it.  ``settings`` writes the
    app's settings file for the folder the walk runs in — the teacher's configuration and the
    server it proofreads with, or ``None`` where the journey brings its own, as the upgrade does;
    ``inputs`` draws the documents its steps queue; ``steps`` are the ``(name, method)`` pairs the
    walk runs, the method named on the walk itself; ``criteria`` maps a step to the criteria of
    ``docs/requirements`` it verifies; and ``needs`` is what the machine must have (see
    :data:`NEEDS`), which is what decides where a journey runs.
    """

    name: str
    settings: Callable[[Path, ProofreadingSetup | None], None] | None
    inputs: Callable[[Path], None]
    steps: tuple[tuple[str, str], ...]
    criteria: dict[str, list[str]]
    needs: frozenset[str]


def empty_result() -> dict[str, Any]:
    """A result with no step in it yet: the file's shape, and ``"ok": false``."""
    return {
        "ok": False,
        "journey": "",
        "platform": "",
        "screen": "",
        "versions": {},
        "failed": [],
        "steps": [],
        "dialogs": [],
        "modals": [],
        "exceptions": [],
        "warnings": [],
        "qt_messages": [],
        "readings": {},
        "hang": {},
        "screenshots": [],
    }


def write_result(path: Path, result: dict[str, Any]) -> None:
    """Write *result* to *path* as JSON, creating the folder if it is new."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


class Walk:
    """One walk through the app: the window, the steps and what they found.

    ``root`` is the isolated folder the settings, the documents and the results live in;
    ``screenshots`` a folder for one picture per window state (left empty under Bazel);
    ``out`` where the watchdog writes the result if the walk hangs (``None``: it only exits);
    ``watchdog`` the one ``main`` armed before the app services, or ``None`` for one of its own;
    ``proofreading`` the server the run proofreads with, or ``None`` for a walk without one.

    The steps are the journey's: a subclass names them in :meth:`_steps_to_run`.
    """

    #: The journey this walk is: its name, its setup, its steps and what it needs.
    JOURNEY: Journey

    #: The whole walk's limit: the watchdog ends the process at this point.
    TIMEOUT_S = WALK_S

    def __init__(
        self,
        *,
        root: Path,
        service: AppServices,
        screenshots: Path | None = None,
        out: Path | None = None,
        watchdog: Watchdog | None = None,
        proofreading: ProofreadingSetup | None = None,
    ) -> None:
        self._root = root
        self._service = service
        self._screenshots = screenshots
        self._proofreading = proofreading
        self._watchdog = watchdog if watchdog is not None else Watchdog(out, self.TIMEOUT_S)
        self._current = "before the first step"
        self._app: QApplication | None = None
        self._window: MainWindow | None = None
        #: The driver of ``_window``, made when a step first needs it.
        self._driver: MainWindowDriver | None = None
        self._recorder = Recorder(on_stop=self._click_stop)
        self._answers = Answers(step=lambda: self._current)
        self._modals = Modals()
        self._exceptions: list[str] = []
        #: How many of ``_exceptions`` a guard has already reported.
        self._reported = 0
        self._warnings: list[str] = []
        #: What Qt itself said at warning level and above.
        self._qt_messages: list[str] = []
        #: What the reader made of the pages, by Word file: the walk compares it with a slack.
        #: Also what a step had to read off the machine, like Windows' long-path switch.
        self._readings: dict[str, str] = {}
        self._pictures: list[str] = []
        self._failed: list[str] = []
        self._steps: list[dict[str, Any]] = []
        #: The upgrade walk: the settings the earlier version left, the keys of them it changes
        #: itself, and what the store held for each document before the run.
        self._old_settings: dict[str, Any] = {}
        self._changed_settings: set[str] = set()
        self._stored_before: dict[str, CheckDocument] = {}
        #: Which documents had a stored review when the walk found them.
        self._had_review: dict[str, bool] = {}
        self.platform = ""
        self.screen = ""
        self.versions: dict[str, str] = {}

    # ── running it ────────────────────────────────────────────────────────

    @property
    def current(self) -> str:
        """The step the walk is in, which the watchdog names when it fires."""
        return self._current

    def snapshot(self) -> dict[str, Any]:
        """Return what is running now, for the watchdog's report."""
        worker = self._recorder.worker
        return {
            "step": self._current,
            "worker_running": bool(worker is not None and worker.isRunning()),
            "run_summary_seen": self._recorder.summary is not None,
            "long_jobs_running": long_jobs_running(),
            "background_tasks": background_activity(),
            "python_threads": sorted(thread.name for thread in threading.enumerate()),
        }

    def run(self) -> dict[str, Any]:
        """Walk every step and return the result; the first failure ends the walk."""
        self._watchdog.follow(self)
        self._watchdog.start()
        try:
            return self._walk()
        finally:
            self._watchdog.stop()

    def _walk(self) -> dict[str, Any]:
        """The steps, with the watchdog armed around them."""
        try:
            # Before the guards: the modal poll's timer needs it.  The icon is the app's own.
            self._app = create_app(icon_factory=app_icon)
        except Exception as exc:  # noqa: BLE001 - the result says what happened
            self._failed.append(f"no QApplication: {type(exc).__name__}: {exc}")
            return self.result()
        with self._guards():
            try:
                for name, method in self._steps_to_run():
                    if not self._run_step(name, getattr(self, method)):
                        break
            finally:
                try:
                    self._shut_down()
                except Exception as exc:  # noqa: BLE001 - the result is written all the same
                    self._failed.append(f"shut down: {type(exc).__name__}: {exc}")
        return self.result()

    def _steps_to_run(self) -> tuple[tuple[str, str], ...]:
        """Return the steps this walk runs, which its journey names."""
        return self.JOURNEY.steps

    def _write_inputs(self) -> None:
        """Draw the journey's documents into its own input folder."""
        self.JOURNEY.inputs(self._inputs())

    def result(self) -> dict[str, Any]:
        """Return what the walk found, in the shape the CI job uploads."""
        return {
            **empty_result(),
            "ok": not self._failed,
            "journey": self.JOURNEY.name,
            "platform": self.platform,
            "screen": self.screen,
            "versions": dict(self.versions),
            "failed": list(self._failed),
            "steps": list(self._steps),
            "dialogs": list(self._answers.record),
            "modals": list(self._modals.record),
            "exceptions": list(self._exceptions),
            "warnings": list(self._warnings),
            "qt_messages": list(self._qt_messages),
            "readings": dict(self._readings),
            "screenshots": list(self._pictures),
        }

    def _run_step(self, name: str, step: Callable[[], None]) -> bool:
        """Run one step; record what it did and whether it passed."""
        self._current = name
        started = time.monotonic()
        detail = ""
        passed = True
        try:
            step()
            self._check_guards()
        except DriverError as exc:
            passed = False
            detail = str(exc)
        except Exception as exc:  # noqa: BLE001 - a bug in a step is a failed step, not a lost result
            passed = False
            detail = f"{type(exc).__name__}: {exc}"
        if not passed:
            self._failed.append(f"{name}: {detail}")
        self._steps.append(
            {
                "name": name,
                "ok": passed,
                "seconds": round(time.monotonic() - started, 1),
                "detail": detail,
            }
        )
        self._answers.clear()
        return passed

    @contextmanager
    def _guards(self) -> Iterator[None]:
        """Install the guards for the whole walk and put every one of them back."""
        previous_hook = sys.excepthook
        handler = Warnings(self._warnings)
        logging.getLogger().addHandler(handler)
        previous_qt = qInstallMessageHandler(self._on_qt_message)
        timer = QTimer()
        timer.setInterval(MODAL_POLL_MS)
        timer.timeout.connect(self._poll_modals)
        sys.excepthook = self._on_exception
        try:
            with answering(self._answers):
                timer.start()
                try:
                    yield
                finally:
                    timer.stop()
        finally:
            sys.excepthook = previous_hook
            qInstallMessageHandler(previous_qt)
            logging.getLogger().removeHandler(handler)

    def _on_qt_message(self, kind: QtMsgType, _context: Any, message: str) -> None:
        """Keep what Qt itself complains about (a plugin, a font, a surface); it is reported only.

        Qt calls this from any thread, and a handler that raises would be a slot's exception, so
        nothing here may.
        """
        try:
            if kind not in (QtMsgType.QtDebugMsg, QtMsgType.QtInfoMsg):
                if len(self._qt_messages) < QT_MESSAGES_KEPT:
                    self._qt_messages.append(f"{kind.name}: {message}")
            if sys.stderr is not None:  # a windowed build on Windows has none
                print(message, file=sys.stderr)  # noqa: T201
        except Exception:  # noqa: BLE001
            pass

    def _on_exception(self, kind: type[BaseException], exc: BaseException, tb: Any) -> None:
        """A slot raised: PySide6 hands it here and carries on, so the walk records it."""
        self._exceptions.append(f"{kind.__name__}: {exc}")
        self._exceptions.extend(
            line.strip() for line in traceback.format_exception(kind, exc, tb)[-3:]
        )

    def _poll_modals(self) -> None:
        """Close a window or popup the step did not open, and record it."""
        if self._modals.expected:
            return
        modal = QApplication.activeModalWidget()
        if modal is not None:
            self._close_unexpected(modal)
            return
        popup = QApplication.activePopupWidget()
        if popup is not None:
            self._close_unexpected(popup)

    def _close_unexpected(self, window: QWidget) -> None:
        """Record *window* and close it, so the walk goes on to its own assertion."""
        self._modals.caught(window)
        if isinstance(window, QDialog):
            window.reject()
        window.close()

    def _unexpected(self) -> list[str]:
        """Take what no step expected: a call, a window opened, an exception in a slot."""
        new_exceptions = self._exceptions[self._reported :]
        self._reported = len(self._exceptions)
        return [
            *self._answers.take_unexpected(),
            *(f"a window opened: {name}" for name in self._modals.take_unexpected()),
            *(f"an exception in a slot: {line}" for line in new_exceptions),
        ]

    def _check_guards(self) -> None:
        """Fail the step on what no step expected: a call, a window, a slot's exception."""
        found = [
            *self._unexpected(),
            *(f"never asked: {line}" for line in self._answers.unasked()),
        ]
        if found:
            raise _Failed("; ".join(found))

    def _shut_down(self) -> None:
        """Close the window and wait for the app's threads, whatever the walk ended with."""
        worker = self._recorder.worker
        if worker is not None and worker.isRunning():
            worker.request_stop(now=True)
            self._settle(lambda: not worker.isRunning(), "the run to stop", RUN_S)
        window = self._window
        if window is not None:
            window.close()
            self._settle(lambda: not window.isVisible(), "the window to close", UI_S)
        wait_for_background_tasks(BACKGROUND_MS)

    # ── what every step uses ──────────────────────────────────────────────

    @property
    def _app_or_fail(self) -> QApplication:
        """Return the application object; a step before the first one has none."""
        app = self._app
        if app is None:
            raise _Failed("no QApplication was built")
        return app

    @property
    def _ui(self) -> MainWindowDriver:
        """Return the driver of the window this walk shows now."""
        window = self._window
        if window is None:
            raise _Failed("no window was built")
        if self._driver is None or self._driver.window is not window:
            self._driver = MainWindowDriver(window, on_pick=self._pick)
        return self._driver

    def _pick(self, title: str, folder: Path) -> None:
        """Say that the folder picker the next step opens is answered with *folder*."""
        self._answers.expect("pick_folder", title=title, reply=folder)

    def _settle(self, condition: Callable[[], bool], what: str, deadline_s: float) -> None:
        """Pump the event loop until *condition* holds; raise :class:`_Failed` when it does not."""
        wait_for(condition, what, deadline_s, notes=self._unexpected)

    def _child(self, kind: type[QObject], name: str) -> Any:
        """Return the widget named *name* under the window, or fail the step naming it."""
        return self._ui.child(kind, name)

    def _button(self, name: str) -> QAbstractButton:
        """Return the button named *name*."""
        return self._ui.button(name)

    def _action(self, name: str) -> QAction:
        """Return the menu entry named *name*."""
        return self._ui.action(name)

    def _tabs(self) -> QTabWidget:
        """Return the window's tabs."""
        return self._ui.tabs()

    def _check_tab(self) -> int:
        """Return the index of the Check tab, found by its page and not by its place."""
        return self._ui.check_tab()

    def _table(self) -> ResultsTable:
        """Return the queue's table."""
        return self._ui.table()

    def _queue(self) -> QueueModel:
        """Return the queue behind the table."""
        return self._ui.queue()

    def _column(self, header: str) -> int:
        """Return the queue's column whose heading is *header*."""
        table = self._table()
        for column in range(table.columnCount()):
            item = table.horizontalHeaderItem(column)
            if item is not None and item.text() == header:
                return column
        raise _Failed(f"the queue has no column {header!r}")

    def _field(self, name: str) -> QLineEdit:
        """Return the text field named *name*."""
        return self._ui.field(name)

    def _source(self, name: str) -> str:
        """Return the source id of the queued document called *name*."""
        return self._ui.source(name)

    def _names(self, paths: Sequence[str]) -> list[str]:
        """Return the file names of *paths*, in their order."""
        return [Path(path).name for path in paths]

    def _config(self) -> Config:
        """Return the configuration the saved settings file names."""
        return saved_config(self._root)

    def _flow(self) -> DataFlow:
        """Return where the documents of the current settings would go."""
        return self._service.data_flow.describe_data_flow(self._config())

    def _received(self) -> list[dict[str, str]]:
        """Return the requests the proofreading stand-in answered so far."""
        setup = self._proofreading
        if setup is None:
            raise _Failed("this walk proofreads against no server, so nothing was received")
        return received(setup.url)

    def _proofread_all(self, what: str) -> list[dict[str, str]]:
        """Run every row, wait for the run, and return the requests the run made."""
        before = len(self._received())
        self._recorder.begin()
        self._run_all()
        summary = self._wait_run(what)
        if summary.status is not RunStatus.DONE:
            raise _Failed(f"{what} ended {summary.status}: {summary.error or summary.failed}")
        return self._received()[before:]

    @staticmethod
    def _said(sent: Sequence[dict[str, str]]) -> str:
        """Return what the requests of a step began with, for a failure to name them."""
        return " | ".join(one.get("user", "")[:60].replace("\n", " ") for one in sent[-3:])

    def _of(self, within: QWidget, kind: type[QObject], name: str) -> Any:
        """Return the widget named *name* under *within*, or fail the step naming it."""
        found = within.findChild(kind, name)
        if found is None:
            raise _Failed(f"the {type(within).__name__} has no {name}")
        return found

    def _inputs(self) -> Path:
        """Return the folder the documents are read from."""
        return self._root / INPUT_FOLDER

    def _output(self) -> Path:
        """Return the folder a run writes its results into."""
        return self._root / OUTPUT_FOLDER

    def _output_tree(self) -> list[tuple[str, int]]:
        """Return what that folder holds, the store included: each file's path in it and its size."""
        folder = self._output()
        if not folder.is_dir():
            return []
        return sorted(
            (path.relative_to(folder).as_posix(), path.stat().st_size)
            for path in folder.rglob("*")
            if path.is_file()
        )

    def _run_docx(self, name: str) -> Path:
        """Return where a run would write the Word file of the document called *name*."""
        source = self._inputs() / name
        return output_path(source, self._inputs(), self._output(), DOCX_SUFFIX)

    def _choose_folder(self, button: str, field: str, folder: Path, *, title: str = "") -> None:
        """Choose *folder* with the picker behind *button*, and wait for *field* to show it."""
        self._ui.choose_folder(button, field, folder, title=title)

    def _screenshot(self, name: str) -> None:
        """Save a picture of the window (or, inside a modal, of the modal)."""
        self._save_picture(self._window.grab() if self._window is not None else None, name)

    def _save_picture(self, picture: QPixmap | None, name: str) -> None:
        """Write *picture* as ``<name>.png`` into the screenshots folder."""
        if self._screenshots is None or picture is None:
            return
        self._screenshots.mkdir(parents=True, exist_ok=True)
        path = self._screenshots / f"{name}.png"
        if picture.save(str(path)):
            self._pictures.append(path.name)

    def _open_window(self) -> None:
        """Build the real window on the walk's services, show it, and record the machine."""
        self._window = build_main_window(
            app_service=self._service, worker_factory=self._recorder.build
        )
        self._window.show()
        self._settle(lambda: self._window.isVisible(), "the window to be shown", UI_S)
        screen = self._app_or_fail.primaryScreen()
        self.platform = self._app_or_fail.platformName()
        self.screen = "" if screen is None else f"{screen.size().width()}x{screen.size().height()}"
        self.versions = {"app": __version__, "qt": qVersion()}

    def _reopen_window(self) -> None:
        """Close the window, then build a new one on the same folder, as a restart does.

        The services are built again, as the app's next start would: what the window shows comes
        from what was stored, not from what the closed one held in memory.
        """
        window = self._window
        if window is None:  # pragma: no cover - every step that restarts has shown one
            raise _Failed("no window was shown before it was to be reopened")
        window.close()
        self._settle(lambda: not window.isVisible(), "the window to close", UI_S)
        if not wait_for_background_tasks(BACKGROUND_MS):
            raise _Failed("a background task is still running after the window closed")
        if long_jobs_running():
            raise _Failed("a worker is still running after the window closed")
        if not (self._root / "gui-settings.ini").is_file():
            raise _Failed("the window wrote no gui-settings.ini under the root")
        self._service = build_app_services()
        self._recorder = Recorder(on_stop=self._click_stop)
        self._open_window()

    def _choose_inputs(self, names: Sequence[str]) -> None:
        """Write the journey's documents, choose their folder, and check the rows it made."""
        self._write_inputs()
        self._choose_folder(
            _handles.INPUT_FOLDER_BUTTON,
            _handles.INPUT_PATH,
            self._inputs(),
            title=dlg.select_input_folder().title,
        )
        self._settle(
            lambda: len(self._queue().queued_source_ids()) == len(names),
            f"the {len(names)} rows",
            UI_S,
        )
        held = self._names(self._queue().queued_source_ids())
        if sorted(held) != sorted(names):
            raise _Failed(f"the queue holds {held}")

    def _run_all(self) -> None:
        """Tick every row and click Run, as a teacher who wants the whole queue does."""
        self._table().selectAll()
        self._click_run()

    def _run_idle(self) -> bool:
        """Whether the window is ready for the next run: Run enabled and no worker running.

        The summary reaches the recorder and the window as two queued events, so a wait that
        stopped at the summary could click Run, or start a stage, before the window had finished
        the last run.
        """
        worker = self._recorder.worker
        try:
            running = worker is not None and worker.isRunning()
        except RuntimeError:  # the worker is gone: nothing runs
            running = False
        return not running and self._button(_handles.RUN_BUTTON).isEnabled()

    def _wait_run(self, what: str) -> RunSummary:
        """Wait for the run to end and the window to take it in; return the run's summary."""
        self._settle(lambda: self._recorder.summary is not None, f"{what} to end", RUN_S)
        self._settle(self._run_idle, f"the window to be ready again after {what}", UI_S)
        summary = self._recorder.summary
        if summary is None:  # pragma: no cover - the wait above raises first
            raise _Failed(f"{what} ended without a summary")
        return summary

    def _click_run(self) -> None:
        """Click Run, as a teacher does; a disabled button would do nothing and hang the walk."""
        self._ui.click_run()

    def _click_stop(self) -> None:
        """Click Stop once."""
        self._ui.click_stop()

    def _close_as_the_x(self) -> None:
        """Close the window the way its X does: posted to the window, so the event is spontaneous.

        Closing it from code is a close the app does not ask about — which is the point of the
        question — so the walk sends the event the window manager sends.
        """
        handle = self._window.windowHandle()
        if handle is None:
            raise _Failed("the window has no handle to close")
        QApplication.postEvent(handle, QCloseEvent())

    def _in_modal(
        self, trigger: Callable[[], object], inside: Callable[[Any], None], *, popup: bool = False
    ) -> None:
        """Run *inside* on the window (or, with *popup*, the menu) *trigger* opens, then close it.

        The callback runs inside ``exec()``; PySide6 would swallow what it raises, so the
        exception is carried out and raised after *trigger* returned.  The guard is told the
        window is expected before *trigger* runs, not when the callback does: its timer may be due
        the moment the window opens.
        """
        problems: list[BaseException] = []
        opened: list[bool] = []

        def handle() -> None:
            opened.append(True)
            modal = QApplication.activePopupWidget() if popup else QApplication.activeModalWidget()
            if modal is None:
                problems.append(_Failed("no window opened"))
                return
            try:
                if not popup and not isinstance(modal, QDialog):  # pragma: no cover - app type
                    problems.append(_Failed(f"not a dialog but {type(modal).__name__}"))
                    return
                inside(modal)
            except BaseException as exc:  # noqa: BLE001 - carried out of the slot
                problems.append(exc)
            finally:
                if modal.isVisible():
                    modal.close()

        starter = QTimer()
        starter.setSingleShot(True)
        starter.timeout.connect(handle)
        starter.start(0)
        self._modals.expected += 1
        try:
            trigger()
        finally:
            self._modals.expected -= 1
            starter.stop()  # a trigger that opened nothing must not leave *handle* for later
        if problems:
            raise problems[0]
        if not opened:
            raise _Failed("no window opened")

    def _in_dialog(
        self,
        trigger: Callable[[], object],
        inside: Callable[[Any], None],
        *,
        kind: type[QWidget],
        what: str,
        name: str = "",
    ) -> None:
        """Run *inside* on the window of type *kind* that *trigger* leads to, then close it.

        With *name* only the window carrying that object name counts, for a trigger whose window
        opens over another one of the same type.

        A window may be followed by a wait window of its own — a report that is computed in the
        background opens one — so *kind* is looked for while the loop runs, and *trigger* runs
        from a timer, so the caller keeps the loop it pumps.  Both windows count as expected
        while this lasts, so the guard neither closes nor reports them.
        """
        problems: list[BaseException] = []
        opened: list[bool] = []
        poll = QTimer()

        def look() -> None:
            """Open the window once it is there, and carry what *inside* raised out of the loop."""
            if opened:
                return
            found = next(
                (
                    one
                    for one in QApplication.topLevelWidgets()
                    if isinstance(one, kind)
                    and one.isVisible()
                    and (not name or one.objectName() == name)
                ),
                None,
            )
            if found is None:
                return
            opened.append(True)
            try:
                inside(found)
            except BaseException as exc:  # noqa: BLE001 - carried out of the slot
                problems.append(exc)
            finally:
                found.close()

        def start() -> None:
            """Run *trigger* from the loop, and carry what it raised out, ending the wait."""
            try:
                trigger()
            except BaseException as exc:  # noqa: BLE001 - carried out of the slot
                problems.append(exc)
                opened.append(True)

        poll.setInterval(MODAL_POLL_MS)
        poll.timeout.connect(look)
        self._modals.expected += 1
        poll.start()
        QTimer.singleShot(0, start)
        try:
            self._settle(lambda: bool(opened), f"{what} to open", UI_S)
        finally:
            poll.stop()
            self._modals.expected -= 1
        if problems:
            raise problems[0]

    def _in_settings(self, page: SettingsPage, inside: Callable[[SettingsWindow], None]) -> None:
        """Open the Settings window on *page*, run *inside* on it, and press OK."""

        def view(modal: Any) -> None:
            if not isinstance(modal, SettingsWindow):
                raise _Failed(f"All settings opened a {type(modal).__name__}")
            modal.show_page(page)
            inside(modal)
            modal.accept()

        self._in_modal(self._action(_handles.ALL_SETTINGS).trigger, view)

    def _row_menu(self, sources: Sequence[str], entry: str, *, select: bool = True) -> None:
        """Right-click the row of the first of *sources* and choose *entry* from its menu.

        With *select* those rows are selected first, which is how a teacher picks two documents
        for one action; without it the table keeps the selection it holds, which is how the menu
        of a whole re-run is opened.
        """
        table = self._table()
        if select:
            table.select_sources(sources)
        wanted = sources[0]
        row = next(
            (
                index
                for index in range(table.rowCount())
                if table.source_id_for_row(index) == wanted
            ),
            None,
        )
        if row is None:
            raise _Failed(f"the queue has no row for {Path(wanted).name}")
        viewport = table.viewport()
        position = table.visualRect(table.model().index(row, 0)).center()
        event = QContextMenuEvent(
            QContextMenuEvent.Reason.Mouse, position, viewport.mapToGlobal(position)
        )

        def choose(menu: Any) -> None:
            if not isinstance(menu, QMenu):
                raise _Failed(f"the right-click opened a {type(menu).__name__}, not a menu")
            found = next((one for one in menu.actions() if one.text() == entry), None)
            if found is None:
                raise _Failed(
                    f"the queue's menu has no {entry!r}: {[one.text() for one in menu.actions()]}"
                )
            menu.setActiveAction(found)
            QApplication.sendEvent(
                menu,
                QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Return, Qt.KeyboardModifier.NoModifier),
            )

        self._in_modal(lambda: QApplication.sendEvent(viewport, event), choose, popup=True)

    def _rerun_recognition(self, only: str | None = None) -> None:
        """Choose "Re-run Text Recognition" in the queue's right-click menu.

        With *only* that document's row is selected, otherwise every row.
        """
        table = self._table()
        if only is None:
            table.selectAll()
        self._row_menu(
            [only if only is not None else table.source_id_for_row(0)],
            win.MENU_RERUN_RECOGNITION,
            select=only is not None,
        )

    def _shown(self, name: str) -> QWidget | None:
        """Return the *shown* window named *name*; an earlier walk's window is not one."""
        return self._ui.visible(name)

    def _assert_docx(self, path: Path, words: Sequence[str], *, read: bool = False) -> None:
        """Fail the step unless the Word file at *path* holds every one of *words*.

        *read* says the words were on a page the reader had to read: they are compared with the
        reader's slack (:func:`_reads`) and what it made of them goes into the result.
        """
        if not path.is_file():
            raise _Failed(f"no Word file at {path}")
        found = docx_text(path)
        if read:
            self._readings[path.name] = found
            missing = [word for word in words if not _reads(found, word)]
        else:
            missing = [word for word in words if word not in found]
        if missing:
            raise _Failed(f"{path.name} does not hold {', '.join(missing)}: {found[:200]!r}")

    def _show_names(self) -> None:
        """Untick *Hide names*, as a teacher does before changing a text.

        Hiding is on wherever name detection is, and hidden texts take no typing.
        """
        box = self._button(_handles.HIDE_NAMES_BOX)
        if box.isChecked():
            box.click()

    def _typed_view(self) -> QTextEdit:
        """Return the text the teacher types into, and fail the step while it is read-only.

        Once a text is proofread the read view is the student's text and stays as it is: the
        teacher types in the corrected one.
        """
        self._show_names()
        name = _handles.FINAL_VIEW if self._proofreading is not None else _handles.READ_VIEW
        view = self._child(QTextEdit, name)
        if self._proofreading is not None:
            # A proofread document opens on its marked text: the teacher switches first.
            self._button(_handles.FINAL_VIEW_BUTTON).click()
            self._settle(view.isVisible, "the corrected text to be in front", UI_S)
        if view.isReadOnly():
            raise _Failed(f"{name} is read-only, so nothing can be typed into it")
        return view

    def _stored(self, source_id: str) -> Any:
        """Return what the store holds about *source_id*, or fail the step naming it."""
        document = self._service.documents.check_document(self._config(), Path(source_id))
        if document is None:
            raise _Failed(f"the store has no document for {Path(source_id).name}")
        return document

    def _checked_text(self, source_id: str) -> str:
        """Return the stored text the walk's typed word goes into: the corrected one if proofread."""
        document = self._stored(source_id)
        return document.corrected if self._proofreading is not None else document.transcription

    def _run_words(self, *words: str) -> tuple[str, ...]:
        """Return *words*, the pieces of one document's text, as a run's Word file holds them.

        With a proofreading the model's word stands in place of the document's last word.
        """
        if self._proofreading is None:
            return words
        *kept, last = words
        head = " ".join(last.split()[:-1])
        return (*kept, *([head] if head else []), self._proofreading.word)

    def _items(self) -> QListWidget:
        """Return the list of the proofreading's items."""
        return self._ui.items()
