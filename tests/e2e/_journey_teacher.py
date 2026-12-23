"""The teacher journey: the documents a teacher brings and the steps of a session with them.

Three documents — an image, a two-page scan and a text file — the settings file a walk runs with,
and the steps over them: choosing the folder, a run, the Check tab, a correction, a Word and a text
export, a cached second run, both Stop clicks, a broken file that fails alone, closing and
reopening, every settings window, and shutdown.
``STEPS``, ``PROOFREADING_STEPS`` and ``PLATFORM_STEPS`` say what runs where, and
:class:`TeacherWalk` is the walk over them.

A walk with a proofreading reads what that run left: the items of the Check tab, a ticked item, the
model's word in the Word file, and a review the app has to drop because it no longer fits its text.
A bundle never has one: the stand-in server is test code
(:class:`~tests.fakes.fake_ollama.ProofreadingAnswers`).
"""

from __future__ import annotations

try:  # Bazel and a checkout hold the driver as a module of this package
    from tests.e2e._drivers import DriverError, MainWindowDriver, wait_for
except (
    ModuleNotFoundError
):  # a bundle mounts the driver beside the script, and no folder joins sys.path
    from _drivers import DriverError, MainWindowDriver, wait_for  # ty: ignore[unresolved-import]

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
import ctypes
import dataclasses
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from PIL import Image, ImageDraw, ImageFont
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
    QFileDialog,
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
from teachers_teammate import __version__
from teachers_teammate.application.documents import CheckDocument, ItemKind, StageState
from teachers_teammate.composition import AppServices, build_app_services
from teachers_teammate.domain.providers import OLLAMA_PROVIDER
from teachers_teammate.domain.output_files import DOCX_SUFFIX, TEXT_SUFFIX, output_path
from teachers_teammate.domain.proofreading.option_marks import Verdict
from teachers_teammate.domain.proofreading.review import CorrectionReview
from teachers_teammate.domain.run_events import (
    FileDone,
    FileStarted,
    QueueReading,
    RunFinished,
    StepSource,
    StepStarted,
)
from teachers_teammate.domain.run_summary import FileStatus, RunStatus, RunSummary
from teachers_teammate.domain.stages import ProgressStage
from teachers_teammate.gui import _handles
from teachers_teammate.gui._background import background_activity, wait_for_background_tasks
from teachers_teammate.gui.check import ScanView
from teachers_teammate.gui._export_menu import ExportKind
from teachers_teammate.gui._long_job import long_jobs_running
from teachers_teammate.gui._image_view import ZoomableImageView
from teachers_teammate.gui._chart_widget import ChartWidget
from teachers_teammate.gui.composition import build_main_window
from teachers_teammate.gui.settings import SettingsPage, SettingsWindow
from teachers_teammate.application.engines._schemas import Category
from teachers_teammate.infrastructure.power import KEEP_AWAKE_REASON, default_keep_awake
from teachers_teammate.infrastructure.gpu_detector import read_system_usage
from teachers_teammate.infrastructure.storage_root import compare_root, resolve_data_folder
from teachers_teammate.infrastructure.wsl import running_in_wsl
from teachers_teammate.texts import compare as compare_text
from teachers_teammate.texts import dialogs as dlg
from teachers_teammate.texts import main_window as win
from teachers_teammate.texts import run as run_text
from teachers_teammate.texts._types import Answer, ChoiceRole, StandardButton

try:  # Bazel and a checkout hold this folder's modules as the package tests.e2e
    from tests.e2e._stand_in import ProofreadingSetup
    from tests.e2e._walk import (
        BACKGROUND_MS,
        EDIT_COMMIT_S,
        INPUT_FOLDER,
        MODAL_POLL_MS,
        OUTPUT_FOLDER,
        Journey,
        RUN_S,
        Recorder,
        UI_S,
        Walk,
        _Failed,
        _reads,
        _state_store,
        docx_text,
    )
except ModuleNotFoundError:  # a bundle mounts them beside the script, and no folder joins sys.path
    from _stand_in import ProofreadingSetup  # ty: ignore[unresolved-import]
    from _walk import (  # ty: ignore[unresolved-import]
        BACKGROUND_MS,
        EDIT_COMMIT_S,
        INPUT_FOLDER,
        MODAL_POLL_MS,
        OUTPUT_FOLDER,
        Journey,
        RUN_S,
        Recorder,
        UI_S,
        Walk,
        _Failed,
        _reads,
        _state_store,
        docx_text,
    )


# ── the inputs ───────────────────────────────────────────────────────────────
#: The folder's name carries a space, and two of the three names carry a non-ASCII character:
#: a path the app mishandles shows here.  The words drawn on the pages are ASCII, and what the
#: reader made of them is compared with a slack of a few characters (``_reads``): which CPU
#: instructions the reader's runtime picks can differ from one machine to the next.  What the walk
#: types and the text file hold are compared exactly.
EXPORT_FOLDER = "Export"
PNG_NAME = "Tafel Übung.png"
PDF_NAME = "Brief an Eltern.pdf"
TXT_NAME = "Notizen.txt"
PNG_WORDS = "Hello World"
PDF_PAGES = ("First Page", "Second Page")
TXT_TEXT = "Notizen für Montag"
#: What the walk types into the transcription in the Check tab.
TYPED = " Walkthrough"
TYPED_WORD = TYPED.strip()
#: The file in the walk's folder naming the corrections it ends with, ``{document: typed word}``:
#: what ``--after-upgrade`` has to find again.
LEFT_CORRECTIONS = "walk-corrections.json"
#: Where the export of the Windows step writes, and the file it holds open while it does.
LOCKED_FOLDER = "Gesperrt"
#: Where the export of the checked document writes: a folder of its own, so what it wrote is
#: everything that folder holds.
CHECKED_FOLDER = "Geprüft"
#: Where the text export writes: a folder of its own, so what it wrote is everything it holds.
TEXT_FOLDER = "Texte"
#: A folder of its own with a PDF no reader can open beside a text file that runs: the run has to
#: fail the one and finish the other.  The text file's name is none of the walk's, so its Word file
#: replaces none of theirs in the results folder.
BROKEN_FOLDER = "Kaputt"
BROKEN_NAME = "Zerrissen.pdf"
BROKEN_BYTES = b"%PDF-1.4\nnot a document\n"
BESIDE_NAME = "Zweiter Zettel.txt"
BESIDE_TEXT = "Noch ein Zettel"
#: A results folder as long as a long path needs: over 260 characters, where Windows needs its
#: long-path support.  One name stays short enough for any file system's limit on a name.
LONG_PATH = 300
LONG_PATH_NAME = "Ein langer Ordnername der Ausgabe"
#: How often the native picker step looks for the system's picker, at ``MODAL_POLL_MS`` a look,
#: before it stops looking: a picker that never appears must not leave a timer behind.
PICKER_TRIES = 50


def _cocoa_runs_a_modal_window() -> bool:
    """Whether macOS is running a window modally, as it does the system's picker."""
    objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
    for lookup in (objc.objc_getClass, objc.sel_registerName):
        lookup.restype = ctypes.c_void_p
        lookup.argtypes = [ctypes.c_char_p]
    # ``objc_msgSend`` has to be called with the prototype of the method it is sent to.
    prototype = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)
    send = prototype(("objc_msgSend", objc))
    application = send(
        objc.objc_getClass(b"NSApplication"), objc.sel_registerName(b"sharedApplication")
    )
    return bool(send(application, objc.sel_registerName(b"modalWindow")))


STEPS: tuple[tuple[str, str], ...] = (
    ("start", "_step_start"),
    ("choose-folder", "_step_choose_folder"),
    ("preview-preprocessing", "_step_preview_preprocessing"),
    ("run", "_step_run"),
    ("open", "_step_open"),
    ("correct", "_step_correct"),
    ("export", "_step_export"),
    ("text-export", "_step_text_export"),
    ("run-again", "_step_run_again"),
    ("stop-after-file", "_step_stop_after_file"),
    ("stop-now", "_step_stop_now"),
    ("close-during-run", "_step_close_during_run"),
    ("finish", "_step_finish"),
    ("failed-file", "_step_failed_file"),
    ("leave-correction", "_step_leave_correction"),
    ("restart", "_step_restart"),
    ("monitor-times", "_step_monitor_times"),
    ("other-windows", "_step_other_windows"),
    ("shut-down", "_step_shut_down"),
)

#: The steps only a walk with a proofreading runs, each right after the step it names.
PROOFREADING_STEPS: tuple[tuple[str, str, str], ...] = (
    ("proofreading-items", "open", "_step_proofreading_items"),
    ("scan-shade", "proofreading-items", "_step_scan_shade"),
    ("cards", "scan-shade", "_step_cards"),
    ("proofreading-checked", "correct", "_step_proofreading_checked"),
    ("compare-models", "proofreading-checked", "_step_compare_models"),
    ("checked-export", "compare-models", "_step_checked_export"),
    ("review-dropped", "restart", "_step_review_dropped"),
)


#: The steps that need a system of their own: ``(name, after, method, platforms)``.  Each runs
#: right after the first step of *after* that this walk runs, and only where ``sys.platform`` is
#: one of *platforms*, so a bundle walk picks them up without CI wiring of its own.
PLATFORM_STEPS: tuple[tuple[str, tuple[str, ...], str, tuple[str, ...]], ...] = (
    ("export-held-open", ("export",), "_step_export_held_open", ("win32",)),
    # Right after the first run, before the teacher works on anything: the results folder holds
    # the stored results, so a folder of its own is one the run fills from the start.
    # Linux has no 260-character limit and its folder is only long; the run into it is the same
    # work, which is how a Bazel walk exercises this step rather than a bundle build.
    ("long-output-path", ("run",), "_step_long_output_path", ("linux", "win32")),
    ("case-spelling", ("restart",), "_step_case_spelling", ("darwin", "win32")),
    # The picker a bundle opens is the system's own dialog, and only these two systems have one:
    # the Linux bundle ships the desktop-portal theme alone, and its build machine runs no portal.
    ("native-picker", ("choose-folder",), "_step_native_picker", ("darwin", "win32")),
    # While the run holds the machine awake: what the system's own tool lists, and what the window
    # says about it.  A machine with no tool (a container, WSL) walks the step as skipped.
    (
        "keep-awake",
        ("run",),
        "_step_keep_awake",
        ("linux", "darwin", "win32"),
    ),
)


def _insert_after(
    steps: list[tuple[str, str]], after: Sequence[str], step: tuple[str, str]
) -> None:
    """Insert *step* into *steps* after the first of *after* that *steps* holds."""
    anchor = next(name for name in after if any(step_name == name for step_name, _m in steps))
    steps.insert(next(i for i, (name, _m) in enumerate(steps) if name == anchor) + 1, step)


def walk_steps(*, proofreading: bool, platform: str = sys.platform) -> tuple[tuple[str, str], ...]:
    """Return the steps a walk runs here: its own, the platform's, and the proofreading ones."""
    steps = list(STEPS)
    for name, after, method, platforms in PLATFORM_STEPS:
        if platform in platforms:
            _insert_after(steps, after, (name, method))
    if not proofreading:
        return tuple(steps)
    for name, after, method in PROOFREADING_STEPS:
        _insert_after(steps, (after,), (name, method))
    return tuple(steps)


#: The steps of the walk over the data an earlier version left (``--after-upgrade``): ``(name,


#: The criteria of ``docs/requirements`` each step of this journey verifies, by step name.
CRITERIA: dict[str, list[str]] = {
    "choose-folder": ["Selective_Queue_Execution_Folder_Lists_Its_Files"],
    "preview-preprocessing": [
        "Preview_Preprocessing_Shows_Before_And_After",
        "Preview_Preprocessing_Automatic_Leaves_A_Clean_Scan",
        "Preview_Preprocessing_Writes_Nothing",
    ],
    "run": [
        "Batch_OCR_Processing_Mixed_Folder_Runs_The_Ticked_Steps",
        "TXT_Ingestion_Without_OCR_Text_File_Is_Taken_As_It_Is",
    ],
    "open": ["Keep_Worked_On_Corrections_My_Work_Is_Stored_Apart"],
    "correct": ["Manual_Text_Editing_Typing_Is_Saved_By_Itself"],
    "export": ["DOCX_Report_Export_Export_Writes_Current_Texts"],
    "text-export": ["Text_File_Export_Export_Writes_The_Current_Text"],
    "run-again": ["Config_Aware_Cache_Reuse_Unchanged_Run_Asks_Nothing_Again"],
    "stop-after-file": ["Stop_A_Run_First_Click_Finishes_The_File"],
    "stop-now": ["Stop_A_Run_Not_An_Error"],
    "close-during-run": ["Stop_A_Run_Closing_Asks_First"],
    "finish": ["Stop_A_Run_Not_An_Error"],
    "failed-file": ["Batch_OCR_Processing_Failed_File_Does_Not_End_The_Run"],
    "leave-correction": ["Manual_Text_Editing_Typing_Is_Saved_By_Itself"],
    "restart": ["Keep_Worked_On_Corrections_My_Work_Is_Stored_Apart"],
    "monitor-times": [
        "System_Resource_Monitoring_Time_Per_File",
        "System_Resource_Monitoring_Live_Use",
    ],
    "proofreading-items": ["AI_Proofreading_Correction_Corrects_Explains_And_Lists_Unclear"],
    "scan-shade": ["Show_Where_A_Sentence_Was_Read_Follows_The_Cursor"],
    "cards": [
        "Correction_Take_Out_And_Put_Back_One_Card_Per_Change",
        "Correction_Take_Out_And_Put_Back_Take_Out_And_Put_Back",
        "Correction_Take_Out_And_Put_Back_Undo_Takes_One_Action",
    ],
    "proofreading-checked": ["Mark_Document_Checked_Mark_Shows_In_The_List"],
    "checked-export": ["Mark_Document_Checked_Select_Checked_Then_Export"],
    "compare-models": [
        "Compare_Proofreading_Models_Lists_Each_Wording",
        "Compare_Proofreading_Models_Verdict_Counts_For_The_Wording",
    ],
    "export-held-open": ["DOCX_Report_Export_Held_Open_File_Is_Named"],
    "keep-awake": ["Keep_The_Computer_Awake_No_Sleep_During_A_Run"],
}


def write_settings(root: Path, *, proofreading: ProofreadingSetup | None = None) -> Path:
    """Write the settings the walk runs with, and return the file's path.

    ``input`` is left out on purpose: step 2 chooses the folder the teacher's way.  Preprocessing
    stays at its default (automatic), so the walk takes the same path through the page models as
    a teacher would.  Nothing here may be a key the schema drops or corrects — a notice at load
    is a box, and step 1 fails on it.

    With *proofreading* the run proofreads against that server.  Its address is on this computer,
    so no run asks whether the documents may leave it.
    """
    path = root / "ocr.toml"
    lines = [
        "check_for_updates = false",
        # Nothing listens here without a proofreading: the requirements check finds a stopped
        # server and says so instead of contacting whatever runs on this computer.
        f'ollama_url = "{proofreading.url if proofreading is not None else "http://127.0.0.1:9"}"',
        'ocr_engine = "ppocr"',
        'language = "English"',
    ]
    if proofreading is not None:
        lines.append(f'correction_model = "{proofreading.model}"')
    lines += [
        f"correction_enabled = {str(proofreading is not None).lower()}",
        "evaluation_enabled = false",
        "anonymization_enabled = false",
        "docx_enabled = true",
        # A text file would be refused in an input folder, which is where the walk's
        # output folder would end up if it were the same one.
        "text_enabled = false",
        "text_anonymized_enabled = false",
        f'output = "{(root / OUTPUT_FOLDER).as_posix()}"',
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def write_inputs(folder: Path) -> None:
    """Draw the three documents the walk reads: an image, a two-page scan, a text file."""
    folder.mkdir(parents=True, exist_ok=True)
    _page(PNG_WORDS).save(str(folder / PNG_NAME), "PNG")
    pages = [_page(words) for words in PDF_PAGES]
    pages[0].save(str(folder / PDF_NAME), "PDF", save_all=True, append_images=pages[1:])
    (folder / TXT_NAME).write_text(TXT_TEXT, encoding="utf-8")


def _settings(root: Path, server: ProofreadingSetup | None) -> None:
    """Write the settings the teacher journey runs with."""
    write_settings(root, proofreading=server)


#: The teacher's journey: three documents of the app's own, read by the real reader, and every
#: step a teacher takes on them.
TEACHER = Journey(
    name="teacher",
    settings=_settings,
    inputs=write_inputs,
    steps=STEPS,
    criteria=CRITERIA,
    needs=frozenset({"reader_models", "proofreading"}),
)


def _page(words: str) -> Image.Image:
    """Return one white page with *words* written on it, as the reader tests draw theirs."""
    image = Image.new("RGB", (600, 200), color=(255, 255, 255))
    ImageDraw.Draw(image).text(
        (40, 80), words, fill=(0, 0, 0), font=ImageFont.load_default(size=48)
    )
    return image


def _shifted(review: CorrectionReview) -> CorrectionReview:
    """Return *review* with every offset moved by one, as a review carried over wrongly is."""
    return dataclasses.replace(
        review,
        edits=tuple(
            dataclasses.replace(
                note,
                parts=tuple(
                    dataclasses.replace(
                        part, raw_start=part.raw_start - 1, raw_end=part.raw_end - 1
                    )
                    for part in note.parts
                ),
            )
            for note in review.edits
        ),
        unclear=tuple(
            dataclasses.replace(note, raw_start=note.raw_start - 1, raw_end=note.raw_end - 1)
            for note in review.unclear
        ),
    )


def _model_rows(table: QTableWidget) -> dict[str, tuple[int, str]]:
    """Return the compare window's model rows: each model's row number and the state it says."""
    state = table.columnCount() - 1
    rows: dict[str, tuple[int, str]] = {}
    for row in range(table.rowCount()):
        name, said = table.item(row, 0), table.item(row, state)
        if name is not None:
            rows[name.text()] = (row, said.text() if said is not None else "")
    return rows


# ── what only one system has ─────────────────────────────────────────────────


@contextmanager
def _held_open(path: Path) -> Iterator[None]:
    """Hold *path* open so that nothing else may write it.

    A word processor keeps the document it has open to itself, so a second writer gets a
    permission error; this asks for no sharing at all, which is stricter than the read sharing
    Word allows and is what the step needs.  Windows only: elsewhere a second writer is allowed,
    which is why the step that uses this runs there and nowhere else.
    """
    import ctypes  # noqa: PLC0415  # Windows only: no such call elsewhere
    from ctypes import wintypes  # noqa: PLC0415

    # ``use_last_error`` keeps the error of this call apart: one the interpreter raises later
    # would otherwise be what ``WinError()`` reports.
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    create_file = kernel32.CreateFileW
    create_file.restype = wintypes.HANDLE
    create_file.argtypes = (
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    )
    handle = create_file(
        str(path),
        0x80000000 | 0x40000000,  # GENERIC_READ | GENERIC_WRITE: what a word processor asks
        0,  # no sharing at all
        None,
        2,  # CREATE_ALWAYS: the file is the walk's, whether it exists or not
        0x80,  # FILE_ATTRIBUTE_NORMAL
        None,
    )
    if handle == wintypes.HANDLE(-1).value or handle is None:
        raise _Failed(
            f"could not hold {path.name} open: {ctypes.WinError(ctypes.get_last_error())}"
        )
    try:
        yield
    finally:
        kernel32.CloseHandle(handle)


def _long_paths_enabled() -> bool:
    """Whether this Windows has long paths switched on, which a deeper folder needs.

    The app adds no long-path prefix of its own, so a path over 260 characters reaches the file
    systems below it only where the machine's own switch is on — and a default Windows has it
    off.  The step records what it found, so the result says what a passing walk rests on.
    """
    try:
        import winreg  # noqa: PLC0415  # Windows only: no such module elsewhere
    except ImportError:  # not Windows, where the step that asks does not run
        return False

    try:
        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\FileSystem"
        ) as key:
            return bool(winreg.QueryValueEx(key, "LongPathsEnabled")[0])
    except OSError:  # no such value: Windows' own default, which is off
        return False


def _deep_folder(base: Path) -> Path:
    """Return a folder below *base* whose path is longer than :data:`LONG_PATH` characters."""
    folder = base
    while len(str(folder)) <= LONG_PATH:
        folder = folder / LONG_PATH_NAME
    return folder


#: What each system answers with when it is asked what keeps it from going to sleep.  A machine
#: without the tool cannot be asked, and the step says so instead.
KEEP_AWAKE_TOOLS: dict[str, tuple[str, ...]] = {
    "win32": ("powercfg", "/requests"),
    "darwin": ("pmset", "-g", "assertions"),
    "linux": ("systemd-inhibit", "--list"),
}

#: The folder ``systemd`` creates while it is the machine's init system; a container has none.
SYSTEMD_RUN = Path("/run/systemd/system")

#: The name the Linux lock carries as its owner (``--who`` of ``infrastructure/power.py``): a
#: short column, which ``systemd-inhibit --list`` keeps whole where it shortens the reason.
KEEP_AWAKE_OWNER = "Teacher's Teammate"


def _system(platform: str = sys.platform) -> str:
    """Return the row of :data:`KEEP_AWAKE_TOOLS` *platform* is under."""
    return "linux" if platform.startswith("linux") else platform


def keep_awake_tool(
    platform: str = sys.platform,
    *,
    which: Callable[[str], str | None] = shutil.which,
    in_wsl: Callable[[], bool] = running_in_wsl,
    systemd: Path = SYSTEMD_RUN,
) -> tuple[str, ...] | None:
    """Return how to ask this machine what keeps it awake, or ``None`` where nothing can.

    A container carries the tools without the system behind them: no ``systemd`` answers
    ``systemd-inhibit`` there, so nothing would be listed even if the app held the lock.  The
    same goes for WSL, whose sleep the Windows side decides.
    """
    if default_keep_awake(platform=platform, which=which, in_wsl=in_wsl) is None:
        return None
    if platform.startswith("linux") and not systemd.is_dir():
        return None
    return KEEP_AWAKE_TOOLS[_system(platform)]


def _command_of(pid: str) -> str:
    """Return the command line of the process *pid* (empty when it has ended)."""
    done = subprocess.run(
        ["ps", "-o", "command=", "-p", pid], capture_output=True, text=True, check=False
    )
    return done.stdout.strip()


#: A line of ``pmset -g assertions`` that names the process holding an idle-sleep assertion.
_CAFFEINATE_LINE = re.compile(r"pid\s+(\d+)\(caffeinate\):.*PreventUserIdleSystemSleep")


def listed(
    said: str,
    platform: str = sys.platform,
    *,
    command_of: Callable[[str], str] = _command_of,
    own_pid: int | None = None,
) -> bool:
    """Whether *said*, what the system's tool printed, lists this app holding the computer awake."""
    system = _system(platform)
    if system == "win32":
        # ``powercfg /requests`` has a section per request type; the app's is a SYSTEM one.
        if "SYSTEM:" not in said:
            return False
        section = said.split("SYSTEM:", 1)[1].split("AWAYMODE:", 1)[0]
        app = Path(sys.executable).stem.lower()
        return KEEP_AWAKE_REASON in section or app in section.lower()
    if system == "darwin":
        # The summary at the top names the assertion whoever holds it; the lines by process say
        # who does, and the helper that holds it for this app is told this app's pid (``-w``).
        mine = f"-w {own_pid if own_pid is not None else os.getpid()}"
        return any(mine in command_of(found.group(1)) for found in _CAFFEINATE_LINE.finditer(said))
    return KEEP_AWAKE_OWNER in said


def _utf8(path: Path) -> str:
    """Return the text of *path*, failing the step unless it is UTF-8 throughout."""
    try:
        return path.read_bytes().decode("utf-8")
    except UnicodeDecodeError as exc:
        raise _Failed(f"{path.name} is not UTF-8: {exc}") from exc


def _lines(text: str) -> list[str]:
    """Return the lines of *text* without the empty ones it ends with."""
    lines = text.splitlines()
    while lines and not lines[-1].strip():
        lines.pop()
    return lines


def _holders(said: str) -> str:
    """Return the lines of *said* that name a process, and this process's id."""
    lines = [line.strip() for line in said.splitlines() if "pid " in line]
    return f"own pid {os.getpid()}; " + " | ".join(lines)[:1500]


class TeacherWalk(Walk):
    """A teacher's session: the documents, the run, and what it left in the window."""

    JOURNEY = TEACHER

    def _steps_to_run(self) -> tuple[tuple[str, str], ...]:
        """Return the steps a teacher's walk runs: its own, the platform's, the proofreading's."""
        return walk_steps(proofreading=self._proofreading is not None)

    def _assert_proofread(self) -> None:
        """Check what a proofreading run left: every document sent, the model's word stored."""
        setup = self._proofreading
        if setup is None:
            return
        for source_id in self._queue().queued_source_ids():
            stages = self._recorder.stages.get(source_id, [])
            if ProgressStage.CORRECTION not in stages:
                raise _Failed(f"{Path(source_id).name} was not proofread: {stages}")
        stored = self._stored(self._source(PNG_NAME)).corrected_plain
        if setup.word not in stored:
            raise _Failed(f"the stored text of {PNG_NAME} has no {setup.word!r}: {stored[:200]!r}")

    def _stored_transcription(self, source_id: str) -> bool:
        """Whether the store has the walk's typed word in the text the teacher typed into."""
        return TYPED_WORD in self._checked_text(source_id)

    def _transcription_worked_on(self, source_id: str) -> bool:
        """Whether the store says the teacher worked on *source_id*'s text."""
        worked = self._service.documents.worked_on_documents(
            self._config(), [Path(source_id)], run_proofreads=self._proofreading is not None
        )
        names = worked.worked_on if self._proofreading is not None else worked.transcribed
        return Path(source_id) in names

    # ── the steps ─────────────────────────────────────────────────────────

    def _step_start(self) -> None:
        """Build the real window and show it; nothing is checked yet, nothing is queued."""
        self._window = build_main_window(
            app_service=self._service, worker_factory=self._recorder.build
        )
        self._window.show()
        self._settle(lambda: self._window.isVisible(), "the window to be shown", UI_S)
        if self._tabs().isTabEnabled(self._check_tab()):
            raise _Failed("the Check tab is enabled before a document was read")
        if self._button(_handles.EXPORT_BUTTON).isEnabled():
            raise _Failed("Export is enabled before there is a result")
        # Under Bazel the assets folder is not next to the code; a bundle carries it.
        if getattr(sys, "frozen", False) and QApplication.windowIcon().isNull():
            raise _Failed("the app has no window icon: the bundle lacks its assets")
        screen = QApplication.primaryScreen()
        self.platform = QApplication.platformName()
        self.screen = "" if screen is None else f"{screen.size().width()}x{screen.size().height()}"
        self.versions = {"app": __version__, "qt": qVersion()}

    def _step_choose_folder(self) -> None:
        """Write the documents, then choose their folder the way a teacher does."""
        self._write_inputs()
        self._choose_folder(
            _handles.INPUT_FOLDER_BUTTON,
            _handles.INPUT_PATH,
            self._inputs(),
            title=dlg.select_input_folder().title,
        )
        self._settle(lambda: len(self._queue().queued_source_ids()) == 3, "the three rows", UI_S)
        names = self._names(self._queue().queued_source_ids())
        if sorted(names) != sorted((PNG_NAME, PDF_NAME, TXT_NAME)):
            raise _Failed(f"the queue holds {names}")
        for source_id in self._queue().queued_source_ids():
            row = self._queue().row_for(source_id)
            if row is None or row.ocr is not StageState.NONE:
                raise _Failed(f"{Path(source_id).name} already has a reading")

    def _step_preview_preprocessing(self) -> None:
        """Look at the image preparation's preview, the way a teacher deciding on it does.

        The two pictures are compared as pictures: a clean scan has no step to be prepared with,
        so what comes out of the automatic preparation has to be what went in.  The output folder
        — the store in it included — is read before and after: a preview writes into neither.
        """
        output = self._output_tree()
        shown: list[tuple[QPixmap, QPixmap]] = []

        def view(settings: SettingsWindow) -> None:
            def look(preview: QDialog) -> None:
                pictures = (
                    self._of(
                        preview, ZoomableImageView, _handles.PREVIEW_BEFORE_VIEW
                    ).shown_pixmap(),
                    self._of(
                        preview, ZoomableImageView, _handles.PREVIEW_AFTER_VIEW
                    ).shown_pixmap(),
                )
                if any(picture.isNull() for picture in pictures):
                    raise _Failed("one side of the preview holds no picture")
                shown.append(pictures)

            self._in_dialog(
                lambda: self._of(settings, QPushButton, _handles.SCAN_PREVIEW_BUTTON).click(),
                look,
                kind=QDialog,
                what="the preview",
                name=_handles.PREVIEW_WINDOW,
            )

        self._in_settings(SettingsPage.SCAN_QUALITY, view)
        if not shown:
            raise _Failed("the preview was never looked at")
        original, prepared = shown[0]
        if original.toImage() != prepared.toImage():
            raise _Failed("the automatic preparation changed a clean scan")
        if self._output_tree() != output:
            raise _Failed(f"the preview wrote {self._output_tree()}")
        self._screenshot("preview-preprocessing")

    def _step_run(self) -> None:
        """Run the whole queue and check what each document got."""
        table = self._table()
        table.selectAll()
        self._recorder.begin()
        self._click_run()
        summary = self._wait_run("the run")
        if summary.status is not RunStatus.DONE:
            raise _Failed(
                f"the run ended {summary.status}: {summary.error or list(summary.failed)}"
            )
        if sorted(summary.succeeded) != sorted((PNG_NAME, PDF_NAME, TXT_NAME)):
            raise _Failed(f"succeeded is {list(summary.succeeded)}")
        if summary.failed or summary.skipped:
            raise _Failed(f"failed {list(summary.failed)}, skipped {list(summary.skipped)}")
        image, pdf, text = (
            self._source(PNG_NAME),
            self._source(PDF_NAME),
            self._source(TXT_NAME),
        )
        for source_id in (image, pdf):
            if ProgressStage.OCR not in self._recorder.stages.get(source_id, []):
                raise _Failed(f"{Path(source_id).name} was not read")
        if ProgressStage.OCR in self._recorder.stages.get(text, []):
            raise _Failed(f"the text file was read: {self._recorder.stages[text]}")
        for source_id in self._queue().queued_source_ids():
            if not self._queue().has_text(source_id):
                raise _Failed(f"{Path(source_id).name} has no text after the run")
        self._assert_docx(self._run_docx(PNG_NAME), self._run_words(PNG_WORDS), read=True)
        self._assert_docx(self._run_docx(PDF_NAME), self._run_words(*PDF_PAGES), read=True)
        self._assert_docx(self._run_docx(TXT_NAME), self._run_words(TXT_TEXT))
        self._assert_proofread()
        self._settle(
            lambda: self._button(_handles.EXPORT_BUTTON).isEnabled(), "Export to be enabled", UI_S
        )
        if not self._tabs().isTabEnabled(self._check_tab()):
            raise _Failed("the Check tab stays disabled after a run")
        self._screenshot("run")

    def _step_keep_awake(self) -> None:
        """Run again, and ask the system while the run is held that the computer may not sleep.

        The answers are the ones a teacher's IT would read: ``powercfg /requests`` on Windows,
        ``pmset -g assertions`` on macOS, ``systemd-inhibit --list`` on Linux.  The window has to
        say the same thing, and both are read while the worker waits at a stop point, so the
        request is certainly there when it is looked for — and the window still shows its note,
        which it hides once the run is over.
        """
        tool = keep_awake_tool()
        if tool is None:
            self._readings["keep-awake"] = f"skipped: nothing asks {sys.platform} for this"
            return
        said: list[str] = []
        held: list[bool] = []
        notes: list[tuple[str, bool]] = []

        def ask() -> None:
            note = self._child(QLabel, _handles.AWAKE_NOTE)
            notes.append((note.text(), not note.isHidden()))
            done = subprocess.run(
                tool,
                capture_output=True,
                text=True,
                timeout=RUN_S,
                check=False,
                env={**os.environ, "COLUMNS": "400"},
            )
            if done.returncode != 0:
                raise _Failed(f"{' '.join(tool)} ended {done.returncode}: {done.stderr.strip()}")
            said.append(done.stdout)
            # Read now: the helper that holds the request ends with the run.
            held.append(listed(done.stdout))

        self._table().selectAll()
        self._recorder.begin()
        self._recorder.arm_stop_point(
            when=lambda event: isinstance(event, FileStarted), clicks=0, while_held=ask
        )
        self._click_run()
        summary = self._wait_run("the run the system is asked about")
        if summary.status is not RunStatus.DONE:
            raise _Failed(
                f"the run ended {summary.status}: {summary.error or list(summary.failed)}"
            )
        if not said:
            raise _Failed("the run never reached the stop point, so the system was not asked")
        if notes[0] == (run_text.AWAKE_REFUSED, True) and sys.platform.startswith("linux"):
            # A runner without a logind session refuses the lock; the window says so, as it must.
            self._readings["keep-awake"] = "skipped: the system refused the lock"
            return
        if notes[0] != (run_text.AWAKE_HELD, True):
            raise _Failed(f"the window says {notes[0]!r}, not that the computer is kept awake")
        if not held[0]:
            raise _Failed(f"{' '.join(tool)} does not list the app: {_holders(said[0])!r}")
        self._readings["keep-awake"] = f"{' '.join(tool)}: {said[0].strip()[:200]}"

    def _step_open(self) -> None:
        """Open the image in the Check tab and read what is shown against the store."""
        image = self._source(PNG_NAME)
        self._ui.open_document(image)
        document = self._service.documents.check_document(self._config(), Path(image))
        if document is None:
            raise _Failed("the store has no document for the image")
        view = self._child(QTextEdit, _handles.READ_VIEW)
        self._settle(
            lambda: view.toPlainText().rstrip("\n") == document.raw_plain.rstrip("\n"),
            "the transcription in the Check tab",
            UI_S,
        )
        if not _reads(view.toPlainText(), PNG_WORDS):
            raise _Failed(f"the Check tab does not show {PNG_WORDS!r}")
        if self._table().selected_source_ids() != [image]:
            raise _Failed(f"the selection is {self._table().selected_source_ids()}")
        self._screenshot("check")
        self._show_names()

    def _step_correct(self) -> None:
        """Type into the transcription and wait for the store to carry it."""
        image = self._source(PNG_NAME)
        view = self._typed_view()
        cursor = view.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        view.setTextCursor(cursor)
        started = time.monotonic()
        for character in TYPED:
            QApplication.sendEvent(
                view,
                QKeyEvent(QEvent.Type.KeyPress, 0, Qt.KeyboardModifier.NoModifier, character),
            )
        self._settle(
            lambda: (
                time.monotonic() - started >= EDIT_COMMIT_S and self._stored_transcription(image)
            ),
            "the typed text in the store",
            UI_S,
        )
        self._settle(
            lambda: self._transcription_worked_on(image),
            "the store to know the transcription was worked on",
            UI_S,
        )

    def _step_proofreading_items(self) -> None:
        """Read the Check tab's list: one item per thing the model changed, with its reason."""
        setup = self._proofreading
        if setup is None:  # pragma: no cover - the step only runs with one
            raise _Failed("the walk runs no proofreading")
        image = self._source(PNG_NAME)
        document = self._stored(image)
        finished = self._child(QTextEdit, _handles.FINAL_VIEW)
        self._settle(
            lambda: finished.toPlainText().rstrip("\n") == document.corrected_plain.rstrip("\n"),
            "the corrected text in the Check tab",
            UI_S,
        )
        if setup.word not in finished.toPlainText():
            raise _Failed(f"the Check tab does not show {setup.word!r}")
        explained = [item for item in document.items if item.kind is ItemKind.CORRECTION]
        if len(explained) != 1:
            raise _Failed(
                f"the store has {len(explained)} explained corrections for {PNG_NAME}: "
                f"{[(item.kind.value, item.key) for item in document.items]}"
            )
        item = explained[0]
        if (item.category, item.explanation) != (setup.category, setup.explanation):
            raise _Failed(f"the item says {item.category}/{item.explanation!r}")
        listed = self._items()
        self._settle(
            lambda: listed.count() == len(document.items),
            f"the {len(document.items)} items of {PNG_NAME} in the list",
            UI_S,
        )

    def _cursor_at(self, view: QTextEdit, offset: int) -> None:
        """Put *view*'s cursor at the plain *offset*; the page follows it, and so does the scan."""
        cursor = view.textCursor()
        cursor.setPosition(offset)
        view.setTextCursor(cursor)

    def _scan_pages(self) -> tuple[int, ...]:
        """Return the pages the scan shades for the sentence the cursor stands in."""
        scan = self._child(ScanView, _handles.SCAN_VIEW)
        return scan.marked_pages

    def _show_scan(self) -> None:
        """Show the scan beside the texts: a narrow window folds it away, and the shade needs it."""
        scan = self._child(ScanView, _handles.SCAN_VIEW)
        if not scan.isVisible():
            self._button(_handles.CHECK_SHOW_SCAN_BUTTON).click()
            self._settle(scan.isVisible, "the scan to be shown beside the texts", UI_S)

    def _step_scan_shade(self) -> None:
        """Walk the cursor through the scan's three texts: the shade follows it, page by page.

        The scan of two pages is opened, and the cursor stands in the first page's line and then in
        the second's: each text of the Check tab shades the page its cursor is in, not the other.
        The step ends on the image, which the steps after it work on.
        """
        pdf = self._source(PDF_NAME)
        image = self._source(PNG_NAME)
        self._ui.open_document(pdf)
        document = self._stored(pdf)
        read = self._child(QTextEdit, _handles.READ_VIEW)
        self._settle(
            lambda: read.toPlainText().rstrip("\n") == document.raw_plain.rstrip("\n"),
            "the transcription of the scan in the Check tab",
            UI_S,
        )
        self._show_scan()
        lines = {box.page: (box.start + box.end) // 2 for box in document.scan_boxes}
        if sorted(lines) != [0, 1]:
            raise _Failed(f"the reading of {PDF_NAME} placed {len(document.scan_boxes)} lines")
        # The shade follows the cursor of the text in front, so each text is put in front first.
        self._button(_handles.READ_VIEW_BUTTON).click()
        self._settle(read.isVisible, "what was read to be in front", UI_S)
        for page in (0, 1):
            self._cursor_at(read, lines[page])
            self._settle(
                lambda page=page: self._scan_pages() == (page,),
                f"the scan to shade page {page + 1} where the cursor stands",
                UI_S,
            )
        for button, name in (
            (_handles.MARKED_VIEW_BUTTON, _handles.MARKED_VIEW),
            (_handles.FINAL_VIEW_BUTTON, _handles.FINAL_VIEW),
        ):
            self._button(button).click()
            view = self._child(QTextEdit, name)
            self._settle(view.isVisible, f"the {name} to be in front", UI_S)
            # The first page's line stands before the model's change, so it is at the same place in
            # every text; the end of the text is on the last page.
            for page, offset in ((0, lines[0]), (1, len(view.toPlainText().rstrip("\n")) - 1)):
                self._cursor_at(view, offset)
                self._settle(
                    lambda page=page: self._scan_pages() == (page,),
                    f"the scan to follow the cursor to page {page + 1} in the {name}",
                    UI_S,
                )
        self._screenshot("scan-shade")
        self._ui.open_document(image)
        self._settle(
            lambda: self._child(QTextEdit, _handles.FINAL_VIEW).isVisible(),
            f"the corrected text of {PNG_NAME} in the Check tab",
            UI_S,
        )

    def _step_cards(self) -> None:
        """Take the correction's card out of the text, put it back, and undo one card's action.

        One card per change: the card of the model's correction names the words it changed.  *Take
        out* puts the student's words back and leaves a card of the taken-out correction behind;
        *Put back* returns it; and the page's undo action, which Ctrl+Z fires, takes one card's
        action back in one step.  The action is triggered, not the key: a shortcut needs Qt's test
        module, which a bundle does not carry.
        """
        setup = self._proofreading
        if setup is None:  # pragma: no cover - the step only runs with one
            raise _Failed("the walk runs no proofreading")
        image = self._source(PNG_NAME)
        document = self._stored(image)
        correction = next(
            (item for item in document.items if item.kind is ItemKind.CORRECTION), None
        )
        if correction is None:
            raise _Failed(
                f"the store has no explained correction for {PNG_NAME}: "
                f"{[item.kind.value for item in document.items]}"
            )
        if setup.word not in document.corrected_plain:
            raise _Failed(
                f"{PNG_NAME} does not hold {setup.word!r}: {document.corrected_plain[:200]!r}"
            )
        listed = self._items()
        self._settle(
            lambda: listed.count() == len(document.items),
            f"the {len(document.items)} items of {PNG_NAME} in the list",
            UI_S,
        )
        listed.setCurrentRow(document.items.index(correction))
        card = self._child(QLabel, _handles.CARD_WORDS)
        self._settle(
            lambda: setup.word in card.text(),
            f"the card of {PNG_NAME} to name {setup.word!r}",
            UI_S,
        )
        self._button(_handles.CARD_TAKE_OUT).click()
        self._settle(
            lambda: setup.word not in self._stored(image).corrected_plain,
            "the model's word to leave the text",
            UI_S,
        )
        taken = self._stored(image)
        if ItemKind.TAKEN_OUT not in {item.kind for item in taken.items}:
            raise _Failed(
                f"the taken-out correction has no card: {[item.kind.value for item in taken.items]}"
            )
        self._settle(
            lambda: self._button(_handles.CARD_PUT_BACK).isVisible(),
            "the card's Put back",
            UI_S,
        )
        self._button(_handles.CARD_PUT_BACK).click()
        self._settle(
            lambda: setup.word in self._stored(image).corrected_plain,
            "the correction to be back in the text",
            UI_S,
        )
        self._settle(
            lambda: self._button(_handles.CARD_TAKE_OUT).isVisible(),
            "the card's Take out",
            UI_S,
        )
        self._button(_handles.CARD_TAKE_OUT).click()
        self._settle(
            lambda: setup.word not in self._stored(image).corrected_plain,
            "the model's word out of the text again",
            UI_S,
        )
        self._action(_handles.CHECK_UNDO_ACTION).trigger()
        self._settle(
            lambda: setup.word in self._stored(image).corrected_plain,
            "the undo to put one card's action back",
            UI_S,
        )
        self._screenshot("cards")

    def _step_proofreading_checked(self) -> None:
        """Look at the first item and tick the corrections as checked; the store must say both."""
        image = self._source(PNG_NAME)
        document = self._stored(image)
        if not document.items:
            raise _Failed(f"the store has no item for {PNG_NAME}")
        key = document.items[0].key
        listed = self._items()
        self._settle(
            lambda: listed.count() == len(document.items),
            f"the {len(document.items)} items of {PNG_NAME} in the list",
            UI_S,
        )
        listed.setCurrentRow(0)
        self._settle(
            lambda: key in self._stored(image).work.looked_at,
            f"the store to know item {key} was looked at",
            UI_S,
        )
        self._button(_handles.CHECKED_BUTTON).click()
        self._settle(
            lambda: self._stored(image).work.corrections_checked,
            "the store to know the corrections were checked",
            UI_S,
        )

    def _step_review_dropped(self) -> None:
        """Spoil a stored review, open the document again, and watch the app drop the review.

        A review whose offsets no longer point at the words it quotes must never be shown: the
        explanations would sit on other words than the ones the model changed.  The app drops it
        and says so in the log, and the changes stay as corrections without an explanation.
        """
        pdf = self._source(PDF_NAME)
        config = self._config()
        store = _state_store(config)
        state = store.load(Path(pdf))
        review = None if state is None else CorrectionReview.from_dict(state.answer_review)
        if state is None or review is None or not review.edits:
            raise _Failed(f"the store holds no review for {PDF_NAME}")
        if any(not note.parts for note in review.edits):
            raise _Failed(f"the review of {PDF_NAME} quotes no words to move")
        # The app says so once per document, on the first read: the mark comes before it.
        before = len(self._warnings)
        store.save(
            Path(pdf),
            dataclasses.replace(state, answer_review=_shifted(review).to_dict()),
        )
        if self._stored(pdf).review is not None:
            raise _Failed("the app kept a review that no longer fits its text")
        self._ui.open_document(pdf)
        self._settle(
            lambda: self._items().count() == len(self._stored(pdf).items),
            f"the items of {PDF_NAME} in the list",
            UI_S,
        )
        kinds = {item.kind for item in self._stored(pdf).items}
        if kinds != {ItemKind.UNEXPLAINED}:
            raise _Failed(f"the changes of {PDF_NAME} are {sorted(kind.value for kind in kinds)}")
        said = [line for line in self._warnings[before:] if "Dropped the review" in line]
        if not any(PDF_NAME in line for line in said):
            raise _Failed(f"no warning about the dropped review of {PDF_NAME}: {said}")
        self._screenshot("dropped-review")

    def _step_compare_models(self) -> None:
        """Compare the walk's model with a second one on the open document, judge, keep, go back.

        The window opens with the model list forgotten, so it has to fetch it.  The document's own
        proofreading is the first model's answer, so only the second one is asked.  Its answer goes into the cache, the teacher's verdict into the data root, and
        keeping a model writes the settings file.  The walk keeps its own model again at the end,
        so the steps after this one proofread as before.
        """
        setup = self._proofreading
        if setup is None:  # pragma: no cover - the step only runs with one
            raise _Failed("the walk runs no proofreading")
        image = Path(self._source(PNG_NAME))
        # The app forgets a model list after a while; the window has to ask for it again, as it
        # does for a teacher who opens it long after the run listed the models.
        self._service.models.invalidate_model_cache(OLLAMA_PROVIDER, setup.url)
        opener = self._button(_handles.CHECK_COMPARE_BUTTON)
        self._settle(opener.isVisible, "Compare models… over the proofread document", UI_S)
        opener.click()
        self._settle(
            lambda: self._shown(_handles.COMPARE_WINDOW) is not None, "the compare window", UI_S
        )
        window = self._shown(_handles.COMPARE_WINDOW)
        if window is None:  # pragma: no cover - the wait above raises first
            raise _Failed("the compare window is not shown")
        models = self._compare_table(window, _handles.COMPARE_MODELS_LIST)
        self._settle(
            lambda: {setup.model, setup.compare_model} <= set(_model_rows(models)),
            f"{setup.model} and {setup.compare_model} in the compare window",
            UI_S,
        )
        rows = _model_rows(models)
        if rows[setup.model][1] != compare_text.YOUR_PROOFREADING:
            raise _Failed(f"{setup.model} is not the document's own proofreading: {rows}")
        if rows[setup.compare_model][1] != compare_text.NOT_RUN:
            raise _Failed(f"{setup.compare_model} says it answered already: {rows}")

        answer = self._compare_answer_file(image, setup.compare_model)
        models.item(rows[setup.compare_model][0], 0).setCheckState(Qt.CheckState.Checked)
        self._compare_button(window, _handles.COMPARE_RUN_BUTTON).click()
        self._settle(
            lambda: (
                answer.is_file()
                and self._compare_button(window, _handles.COMPARE_RUN_BUTTON).isEnabled()
            ),
            f"the answer of {setup.compare_model}",
            RUN_S,
        )
        stored = json.loads(answer.read_text(encoding="utf-8"))
        if stored.get("model") != setup.compare_model or setup.compare_word not in stored["text"]:
            raise _Failed(f"the stored answer is {stored.get('model')}: {stored['text']!r}")
        state = _model_rows(models)[setup.compare_model][1]
        if state != compare_text.done_in(stored["seconds"]):
            raise _Failed(f"the row of {setup.compare_model} says {state!r}")

        changes = self._compare_table(window, _handles.COMPARE_CHANGES_TABLE)
        self._settle(
            lambda: changes.rowCount() == 1 and changes.columnCount() == 4,
            "one place where the two models disagree",
            UI_S,
        )
        cells = [changes.item(0, column).text() for column in (1, 2)]
        if not (
            any(setup.word in cell for cell in cells)
            and any(setup.compare_word in cell for cell in cells)
        ):
            raise _Failed(f"the Changes tab shows {cells}")

        source = self._service.comparison.source(self._config(), image)
        if source is None:
            raise _Failed(f"the comparison has no text for {PNG_NAME}")
        changes.setCurrentCell(0, 0)
        self._settle(
            lambda: len(window.findChildren(QPushButton, _handles.COMPARE_MARK_RIGHT)) == 2,
            "a verdict for each of the two wordings",
            UI_S,
        )
        window.findChildren(QPushButton, _handles.COMPARE_MARK_RIGHT)[0].click()
        marks = resolve_data_folder("compare_marks") / f"{source.text_sha}.json"
        self._settle(
            lambda: (
                marks.is_file()
                and [mark.verdict for mark in self._service.comparison.marks(source)]
                == [Verdict.RIGHT]
            ),
            "the teacher's verdict in the data root",
            UI_S,
        )
        self._save_picture(window.grab(), "compare")

        for model in (setup.compare_model, setup.model):
            models.setCurrentCell(_model_rows(models)[model][0], 0)
            self._answers.expect(
                "choose", title=dlg.use_compared_model(model).title, choice=dlg.USE_MODEL
            )
            self._compare_button(window, _handles.COMPARE_USE_BUTTON).click()
            self._settle(
                lambda model=model: self._config().proofreading.model == model,
                f"the settings to proofread with {model}",
                UI_S,
            )
        window.close()
        self._settle(
            lambda: self._shown(_handles.COMPARE_WINDOW) is None,
            "the compare window to close",
            UI_S,
        )

    def _compare_table(self, window: QWidget, name: str) -> QTableWidget:
        """Return the table named *name* in the compare window, or the table inside that widget."""
        found = window.findChild(QWidget, name)
        if found is not None and not isinstance(found, QTableWidget):
            found = found.findChild(QTableWidget)
        if not isinstance(found, QTableWidget):
            raise _Failed(f"the compare window has no table {name}")
        return found

    @staticmethod
    def _compare_button(window: QWidget, name: str) -> QAbstractButton:
        """Return the button named *name* in the compare window."""
        found = window.findChild(QAbstractButton, name)
        if found is None:
            raise _Failed(f"the compare window has no {name}")
        return found

    def _compare_answer_file(self, image: Path, model: str) -> Path:
        """Return where the first answer of *model* about *image* is stored in the cache."""
        config = self._config()
        source = self._service.comparison.source(config, image)
        if source is None:
            raise _Failed(f"the comparison has no text for {PNG_NAME}")
        candidate = next(
            (
                one
                for one in self._service.compare_candidates.candidates(config, source)
                if one.model == model
            ),
            None,
        )
        if candidate is None:
            raise _Failed(f"the comparison does not list {model}")
        return compare_root() / source.text_sha / f"{candidate.key}.json"

    def _step_checked_export(self) -> None:
        """Select every checked document and export it: the Word file writes that one only.

        The whole queue is selected first, so the change the entry makes is what the step shows:
        one step leaves the checked document selected, and Export writes it alone.
        """
        self._tabs().setCurrentIndex(0)
        image = self._source(PNG_NAME)
        if not self._stored(image).work.corrections_checked:
            raise _Failed(f"{PNG_NAME} is not marked as checked")
        table = self._table()
        table.selectAll()
        self._row_menu([image], win.SELECT_CHECKED, select=False)
        self._settle(
            lambda: table.selected_source_ids() == [image],
            "Select checked to leave the checked document selected",
            UI_S,
        )
        folder = self._root / EXPORT_FOLDER / CHECKED_FOLDER
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / (Path(PNG_NAME).stem + DOCX_SUFFIX)
        last_run = table.get_output_dir() or self._output()
        proposal = last_run / (Path(PNG_NAME).stem + DOCX_SUFFIX)
        self._answers.expect(
            "save_file",
            title=dlg.save_export(
                ExportKind.DOCX.label, ExportKind.DOCX.file_filter, str(proposal)
            ).title,
            start=proposal,
            reply=target,
        )
        self._export_action(ExportKind.DOCX).trigger()
        self._settle(
            lambda: target.is_file(), "the exported Word file of the checked document", UI_S
        )
        written = sorted(path.name for path in folder.iterdir())
        if written != [target.name]:
            raise _Failed(f"the export wrote {written}")
        if TYPED_WORD not in docx_text(target):
            raise _Failed(f"the exported {target.name} does not hold {TYPED_WORD!r}")
        self._screenshot("checked-export")
        # The steps after this one work on the Check tab, where the document is open.
        self._tabs().setCurrentIndex(self._check_tab())

    def _export_action(self, kind: ExportKind) -> QAction:
        """Return the *kind* entry of the Export button's menu, or fail the step naming it."""
        menu = self._button(_handles.EXPORT_BUTTON).menu()
        if menu is None:
            raise _Failed("the Export button has no menu")
        action = next((entry for entry in menu.actions() if entry.text() == kind.label), None)
        if action is None:
            raise _Failed(f"the Export menu has no {kind.label!r} entry")
        return action

    def _step_export(self) -> None:
        """Export the open document as a Word file, the way a teacher saves one."""
        self._tabs().setCurrentIndex(0)
        image = self._source(PNG_NAME)
        self._table().select_source(image)
        target = self._root / EXPORT_FOLDER / (Path(PNG_NAME).stem + DOCX_SUFFIX)
        target.parent.mkdir(parents=True, exist_ok=True)
        # The app proposes the folder of the last run, which a step before this one may have
        # left somewhere other than the results folder.
        last_run = self._table().get_output_dir() or self._output()
        proposal = last_run / (Path(PNG_NAME).stem + DOCX_SUFFIX)
        self._answers.expect(
            "save_file",
            title=dlg.save_export(
                ExportKind.DOCX.label, ExportKind.DOCX.file_filter, str(proposal)
            ).title,
            start=proposal,
            reply=target,
        )
        self._export_action(ExportKind.DOCX).trigger()
        self._settle(lambda: target.is_file(), "the exported Word file", UI_S)
        self._assert_docx(target, (TYPED_WORD,))
        run_file = self._run_docx(PNG_NAME)
        if TYPED_WORD in docx_text(run_file):
            raise _Failed(f"the export changed the run's own {run_file.name}")
        self._screenshot("export")

    def _step_text_export(self) -> None:
        """Export the whole queue as text files: one per document, in UTF-8, with its transcription.

        Each file holds what the store holds as read (with the teacher's typing, where the text is
        not proofread), and the text file comes back as it was.  The files are decoded strictly,
        so a writer that follows the system's code page instead of UTF-8 fails here, on Windows
        first.  Lines are compared, not line endings.
        """
        self._tabs().setCurrentIndex(0)
        self._table().selectAll()
        folder = self._root / EXPORT_FOLDER / TEXT_FOLDER
        folder.mkdir(parents=True, exist_ok=True)
        files = {
            name: folder / (Path(name).stem + TEXT_SUFFIX)
            for name in (PNG_NAME, PDF_NAME, TXT_NAME)
        }
        self._answers.expect(
            "pick_folder",
            title=dlg.save_export_to_folder(ExportKind.TEXT.label).title,
            reply=folder,
        )
        self._export_action(ExportKind.TEXT).trigger()
        # The status bar names the last file once the export is over, not while it writes.
        self._settle(
            lambda: (
                all(path.is_file() for path in files.values()) and str(folder) in self._ui.status()
            ),
            "the three text files and the status line naming their folder",
            UI_S,
        )
        written = sorted(path.name for path in folder.iterdir())
        if written != sorted(path.name for path in files.values()):
            raise _Failed(f"the text export wrote {written}")
        for name, path in files.items():
            text = _utf8(path)
            stored = self._stored(self._source(name)).raw_plain
            if _lines(text) != _lines(stored):
                raise _Failed(f"{path.name} holds {text[:200]!r}, the store {stored[:200]!r}")
        if _lines(_utf8(files[TXT_NAME])) != [TXT_TEXT]:
            raise _Failed(f"{files[TXT_NAME].name} is not the text file as it was")
        if self._proofreading is None and TYPED_WORD not in _utf8(files[PNG_NAME]):
            raise _Failed(f"{files[PNG_NAME].name} does not hold the typed {TYPED_WORD!r}")

    def _step_export_held_open(self) -> None:
        """Export a whole queue over a file Word holds open: one notice, and the rest written.

        A word processor keeps the document it has open to itself, so the app cannot replace it.
        What a teacher gets is one notice naming that file; the other documents are written, the
        run does not end, and the file that could not be replaced is left as it was.
        """
        self._tabs().setCurrentIndex(0)
        table = self._table()
        table.selectAll()
        folder = self._root / EXPORT_FOLDER / LOCKED_FOLDER
        folder.mkdir(parents=True, exist_ok=True)
        locked = folder / (Path(PNG_NAME).stem + DOCX_SUFFIX)
        others = [folder / (Path(name).stem + DOCX_SUFFIX) for name in (PDF_NAME, TXT_NAME)]
        self._answers.expect(
            "pick_folder",
            title=dlg.save_export_to_folder(ExportKind.DOCX.label).title,
            reply=folder,
        )
        # The file is there already — Word has it open — so the teacher is asked to replace it.
        self._answers.expect(
            "choose",
            title=dlg.replace_existing_files(1, locked.name).title,
            mention=(locked.name,),
            choice=StandardButton.YES,
        )
        self._answers.expect("notify", mention=(PNG_NAME,))
        with _held_open(locked):
            self._export_action(ExportKind.DOCX).trigger()
            self._settle(
                lambda: all(path.is_file() for path in others),
                f"the Word files of {', '.join(path.name for path in others)}",
                UI_S,
            )
            if len(docx_text(others[0])) == 0:
                raise _Failed(f"the exported {others[0].name} is empty")
        if locked.stat().st_size:
            raise _Failed(f"the export wrote {locked.name} although Word had it open")
        self._screenshot("export-held-open")

    def _step_long_output_path(self) -> None:
        """Run into a results folder whose path is over 260 characters: the Word file still lands.

        A results folder holds the stored results, so this folder is a new one and the run fills
        it from the start — which is why the step comes before the teacher works on anything.

        Windows is where the limit is, and where the machine's own switch decides whether a path
        this long reaches the file system at all: the app adds no prefix of its own, so the step
        records what the switch says and fails here rather than report a run the machine made
        possible.  Linux has no such limit and the folder is only long, which is why the step runs
        there too: the same work catches a mistake in the step itself.
        """
        if sys.platform == "win32":
            enabled = _long_paths_enabled()
            self._readings["windows_long_paths"] = "on" if enabled else "off"
            if not enabled:
                raise _Failed(
                    "this Windows has long paths off (LongPathsEnabled under "
                    r"SYSTEM\CurrentControlSet\Control\FileSystem), so a folder this deep "
                    "cannot say whether the app handles one"
                )
        folder = _deep_folder(self._output())
        self._choose_folder(
            _handles.OUTPUT_FOLDER_BUTTON,
            _handles.OUTPUT_PATH,
            folder,
            title=dlg.select_output_folder().title,
        )
        try:
            image = self._source(PNG_NAME)
            self._table().select_source(image)
            self._recorder.begin()
            self._click_run()
            summary = self._wait_run("the run into the long folder")
            if summary.status is not RunStatus.DONE or self._names(summary.succeeded) != [PNG_NAME]:
                raise _Failed(f"the run ended {summary.status}: {list(summary.succeeded)}")
            written = output_path(self._inputs() / PNG_NAME, self._inputs(), folder, DOCX_SUFFIX)
            self._assert_docx(written, self._run_words(PNG_WORDS), read=True)
            self._screenshot("long-output-path")
        finally:
            # Whatever happened, the steps after this one run into the folder they expect.
            self._choose_folder(
                _handles.OUTPUT_FOLDER_BUTTON,
                _handles.OUTPUT_PATH,
                self._output(),
                title=dlg.select_output_folder().title,
            )

    def _step_run_again(self) -> None:
        """Run again: every result is stored, so nothing is read a second time."""
        self._tabs().setCurrentIndex(0)
        self._table().selectAll()
        self._recorder.begin()
        self._click_run()
        summary = self._wait_run("the second run")
        if summary.status is not RunStatus.DONE or len(summary.succeeded) != 3:
            raise _Failed(f"the second run ended {summary.status}: {list(summary.succeeded)}")
        if self._recorder.stages:
            raise _Failed(f"a step ran again: {self._recorder.stages}")
        self._assert_docx(self._run_docx(PNG_NAME), (TYPED_WORD,))

    def _step_stop_after_file(self) -> None:
        """Re-read everything, press Stop once, and check the run stopped after one file.

        Three documents are read first, to find their task text, before any is proofread; Stop
        pressed while that pass reads the second ends the run once it is read: nothing is
        proofread, and the third is never read.
        """
        order = self._queue().queued_source_ids()
        if len(order) != 3:
            raise _Failed(f"the queue holds {len(order)} rows")
        self._answers.expect(
            "choose",
            title=dlg.read_again([]).title,
            mention=(PNG_NAME,),
            choice=dlg.READ_AGAIN,
        )
        self._recorder.begin()
        self._recorder.arm_stop_point(
            when=lambda event, second=order[1]: (
                isinstance(event, QueueReading) and str(event.file.resolve()) == second
            ),
            clicks=1,
        )
        self._rerun_recognition()
        summary = self._wait_run("the stopped run")
        if summary.status is not RunStatus.STOPPED:
            raise _Failed(f"the run ended {summary.status}")
        if summary.succeeded or summary.failed or summary.stopped:
            raise _Failed(
                f"succeeded {list(summary.succeeded)}, failed {list(summary.failed)}, "
                f"stopped {list(summary.stopped)}"
            )
        if self._names(summary.not_started) != self._names(order):
            raise _Failed(f"not_started is {list(summary.not_started)}")
        read = self._queue().row_for(order[1])
        if read is None or read.ocr is StageState.NONE:
            raise _Failed(f"{Path(order[1]).name} lost the reading it was on when Stop came")
        row = self._queue().row_for(order[2])
        if row is None or row.ocr is not StageState.NONE:
            raise _Failed(
                f"{Path(order[2]).name} was read although the run stopped before it "
                f"(its row says {row.ocr if row is not None else 'no row'})"
            )

    def _step_stop_now(self) -> None:
        """Stop a run at once, and check that the file it cut short left nothing behind."""
        pdf = self._source(PDF_NAME)
        self._recorder.begin()
        self._recorder.arm_stop_point(
            when=lambda event: (
                isinstance(event, StepStarted)
                and event.file is not None
                and str(event.file.resolve()) == pdf
                and event.step is ProgressStage.PREPROCESSING
            ),
            clicks=2,
        )
        self._rerun_recognition(pdf)
        summary = self._wait_run("the second stopped run")
        if summary.error or summary.failed:
            raise _Failed(f"the run failed: {summary.error or list(summary.failed)}")
        if self._names(summary.stopped) != [PDF_NAME]:
            raise _Failed(f"stopped is {list(summary.stopped)} (expected ['{PDF_NAME}'])")
        stopped = [event for event in self._recorder.outcomes if event.status is FileStatus.STOPPED]
        if len(stopped) != 1:
            raise _Failed(f"the run recorded {len(stopped)} stopped files")
        row = self._queue().row_for(pdf)
        if row is None or row.ocr is not StageState.NONE:
            raise _Failed(f"{PDF_NAME} has a reading although the stop came first")
        document = self._service.documents.check_document(self._config(), Path(pdf))
        if document is not None and document.transcription.strip():
            raise _Failed(f"the stopped file left {document.transcription[:80]!r} stored")

    def _step_close_during_run(self) -> None:
        """Press the window's X while a run goes: the app asks, and Keep running keeps both.

        The close is the one the window manager sends, which is the only close the app asks about.
        The answer that keeps the run going leaves the window and the run as they were, and the run
        ends as it would have without the click.
        """
        self._tabs().setCurrentIndex(0)
        self._table().selectAll()
        self._recorder.begin()
        self._click_run()
        self._settle(lambda: bool(self._recorder.stages), "the run to be going", RUN_S)
        question = dlg.close_during_run()
        keep = next(one for one in question.choices if one.role is ChoiceRole.REJECT)
        asked = len(self._answers.record)
        self._answers.expect("choose", title=question.title, choice=keep.label)
        self._close_as_the_x()
        self._settle(
            lambda: len(self._answers.record) > asked,
            "the question about closing during a run",
            UI_S,
        )
        if not self._window.isVisible():
            raise _Failed("the window closed although the teacher kept the run going")
        summary = self._wait_run("the run the kept window left going")
        if summary.status is not RunStatus.DONE or len(summary.succeeded) != 3:
            raise _Failed(f"the run ended {summary.status}: {list(summary.succeeded)}")

    def _step_finish(self) -> None:
        """Run the whole queue once more, so the walk ends on a complete result."""
        table = self._table()
        table.selectAll()
        self._recorder.begin()
        self._click_run()
        summary = self._wait_run("the run to finish with")
        if summary.status is not RunStatus.DONE or len(summary.succeeded) != 3:
            raise _Failed(f"the run ended {summary.status}: {list(summary.succeeded)}")
        for source_id in self._queue().queued_source_ids():
            if not self._queue().has_text(source_id):
                raise _Failed(f"{Path(source_id).name} has no text after the run")
        self._screenshot("documents")

    def _step_failed_file(self) -> None:
        """Run a broken PDF beside a text file: the PDF fails, the run goes on, and nothing asks.

        A failed file gets its row and the line at the end of the run, never a box, so a dialog
        fails this step through the walk's guards.  The documents' own folder is chosen again at
        the end, whatever happened.
        """
        folder = self._root / BROKEN_FOLDER
        folder.mkdir(parents=True, exist_ok=True)
        (folder / BROKEN_NAME).write_bytes(BROKEN_BYTES)
        (folder / BESIDE_NAME).write_text(BESIDE_TEXT, encoding="utf-8")
        self._choose_folder(
            _handles.INPUT_FOLDER_BUTTON,
            _handles.INPUT_PATH,
            folder,
            title=dlg.select_input_folder().title,
        )
        try:
            self._settle(
                lambda: len(self._queue().queued_source_ids()) == 2, "the folder's two rows", UI_S
            )
            self._table().selectAll()
            self._recorder.begin()
            self._click_run()
            summary = self._wait_run("the run with a broken file")
            if self._names(summary.failed) != [BROKEN_NAME] or self._names(summary.succeeded) != [
                BESIDE_NAME
            ]:
                raise _Failed(
                    f"the run ended {summary.status}: failed {list(summary.failed)}, "
                    f"succeeded {list(summary.succeeded)}"
                )
            self._settle(
                lambda: self._ui.progress().format() == run_text.run_failed_count(1),
                "the line at the end of the run to count the failed file",
                UI_S,
            )
            if not self._queue().has_text(self._source(BESIDE_NAME)):
                raise _Failed(f"{BESIDE_NAME} has no text after the run")
            self._screenshot("failed-file")
        finally:
            self._choose_folder(
                _handles.INPUT_FOLDER_BUTTON,
                _handles.INPUT_PATH,
                self._inputs(),
                title=dlg.select_input_folder().title,
            )
            self._settle(
                lambda: len(self._queue().queued_source_ids()) == 3, "the three rows again", UI_S
            )

    def _step_leave_correction(self) -> None:
        """Correct a text once more and write down which: the walk's folder keeps that work.

        The runs that read everything again dropped the first correction, so an upgrade over this
        folder would have none of the teacher's work to keep.
        """
        image = self._source(PNG_NAME)
        if self._stored_transcription(image):
            raise _Failed(f"{PNG_NAME} still holds the first correction after reading it again")
        self._ui.open_document(image)
        view = self._child(QTextEdit, _handles.READ_VIEW)
        shown = self._stored(image).raw_plain.rstrip("\n")
        self._settle(
            lambda: view.toPlainText().rstrip("\n") == shown,
            "the transcription in the Check tab",
            UI_S,
        )
        self._step_correct()
        (self._root / LEFT_CORRECTIONS).write_text(
            json.dumps({PNG_NAME: TYPED_WORD}), encoding="utf-8"
        )

    def _step_restart(self) -> None:
        """Close the window, open a new one on the same folder, and check what it shows."""
        self._reopen_window()
        self._settle(
            lambda: Path(self._field(_handles.INPUT_PATH).text()) == self._inputs(),
            "the documents folder to be shown again",
            UI_S,
        )
        self._settle(
            lambda: Path(self._field(_handles.OUTPUT_PATH).text()) == self._output(),
            "the results folder to be shown again",
            UI_S,
        )
        self._settle(
            lambda: len(self._queue().queued_source_ids()) == 3, "the restored queue", UI_S
        )
        for source_id in self._queue().queued_source_ids():
            if not self._queue().has_text(source_id):
                raise _Failed(f"{Path(source_id).name} lost its text over the restart")
        if not self._stored_transcription(self._source(PNG_NAME)):
            raise _Failed(f"{PNG_NAME} lost its correction over the restart")
        if not self._button(_handles.EXPORT_BUTTON).isEnabled():
            raise _Failed("Export stays disabled after the restart")
        same = [
            (row.name, row.ocr, row.has_text)
            for row in self._service.documents.queue_entries(
                self._config(), [Path(one) for one in self._queue().queued_source_ids()]
            )
        ]
        shown = [
            (
                self._queue().row_for(one).name,
                self._queue().row_for(one).ocr,
                self._queue().has_text(one),
            )
            for one in self._queue().queued_source_ids()
        ]
        if same != shown:
            raise _Failed(f"the saved settings name other documents: {same} against {shown}")

    def _step_case_spelling(self) -> None:
        """Reach the same documents through another spelling of their folder: one cache entry each.

        A file system that ignores case hands out one file however its folder is spelled; the app
        must see one document too, or a second run would read every page again and keep a second
        answer beside the first.  Only such a file system makes this worth walking, which is why
        the step runs on macOS and Windows.
        """
        original = self._inputs()
        other = self._root / INPUT_FOLDER.upper()
        store = _state_store(self._config())
        for name in (PNG_NAME, PDF_NAME, TXT_NAME):
            if store.state_path_for_input(other / name) != store.state_path_for_input(
                original / name
            ):
                raise _Failed(f"the two spellings of the folder give two cache entries for {name}")
        self._choose_folder(
            _handles.INPUT_FOLDER_BUTTON,
            _handles.INPUT_PATH,
            other,
            title=dlg.select_input_folder().title,
        )
        try:
            table = self._table()
            self._settle(
                lambda: len(self._queue().queued_source_ids()) == 3,
                "the queue of the other spelling",
                UI_S,
            )
            for source_id in self._queue().queued_source_ids():
                if not self._queue().has_text(source_id):
                    raise _Failed(
                        f"{Path(source_id).name} lost its text through the other spelling"
                    )
            table.selectAll()
            self._recorder.begin()
            self._click_run()
            summary = self._wait_run("the run through the other spelling")
            if summary.status is not RunStatus.DONE or len(summary.succeeded) != 3:
                raise _Failed(f"the run ended {summary.status}: {list(summary.succeeded)}")
            if self._recorder.stages:
                raise _Failed(f"a step ran again: {self._recorder.stages}")
        finally:
            # Whatever happened, the steps after this one read the folder they expect.
            self._choose_folder(
                _handles.INPUT_FOLDER_BUTTON,
                _handles.INPUT_PATH,
                original,
                title=dlg.select_input_folder().title,
            )

    def _step_native_picker(self) -> None:
        """Choose the input folder again, with the system's own picker, and cancel it.

        The walk asks for the real picker instead of answering it (``SHOW`` in
        ``gui/_dialogs.py``) and takes it away from a timer while the app waits in it, which is how
        a script closes a window the system shows.  What the step proves is that the app opens that
        picker rather than one of Qt's own — ``DontUseNativeDialog`` is off and Qt shows nothing of its
        own — and that cancelling it leaves the folder as it was.
        """
        field = self._field(_handles.INPUT_PATH)
        before = field.text()
        seen: dict[str, str] = {}
        looks = [0]

        def picker() -> QFileDialog | None:
            """Return the picker the app is showing, the visible one first."""
            found = [one for one in QApplication.topLevelWidgets() if isinstance(one, QFileDialog)]
            visible = [one for one in found if one.isVisible()]
            return (visible or found or [None])[-1]

        def close() -> None:
            """Close the picker, recording which one it is; look again while it is not up."""
            looks[0] += 1
            found = picker()
            # Qt handles pending events before it opens the macOS panel: a dialog closed by then
            # leaves the panel to open with nothing to close it.
            opening = sys.platform == "darwin" and not _cocoa_runs_a_modal_window()
            self._readings["native-picker"] = f"look {looks[0]}{', not open' if opening else ''}"
            if found is None or opening:
                if looks[0] < PICKER_TRIES:
                    QTimer.singleShot(MODAL_POLL_MS, close)
                return
            # Qt hides its own copy of a picker the system shows (WA_DontShowOnScreen), so a Qt
            # fallback is told from the system's picker even though both leave the option off.
            native = not found.testOption(
                QFileDialog.Option.DontUseNativeDialog
            ) and found.testAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
            seen["native"] = "yes" if native else "no"
            seen["title"] = found.windowTitle()
            found.reject()

        self._answers.expect("pick_folder", title=dlg.select_input_folder().title, show=True)
        # The guard closes what a step did not open: this window is the step's own.
        self._modals.expected += 1
        QTimer.singleShot(MODAL_POLL_MS, close)
        try:
            self._button(_handles.INPUT_FOLDER_BUTTON).click()
        finally:
            self._modals.expected -= 1
        if seen.get("native") != "yes":
            raise _Failed(
                f"the input folder picker is not the system's own: {seen or 'no picker opened'}"
            )
        if field.text() != before:
            raise _Failed(f"cancelling the picker made the input folder {field.text()!r}")

    def _step_other_windows(self) -> None:
        """Open every other window and close it again; the settings must be unchanged."""
        settings = self._root / "ocr.toml"
        before = settings.read_bytes()

        def in_settings(modal: QDialog) -> None:
            if not isinstance(modal, SettingsWindow):
                raise _Failed(f"All settings opened a {type(modal).__name__}")
            for page in SettingsPage:
                modal.show_page(page)
                if modal.page(page) is None:
                    raise _Failed(f"the Settings window built no {page} page")
            self._save_picture(modal.grab(), "settings")

        self._in_modal(self._action(_handles.ALL_SETTINGS).trigger, in_settings)
        for action_name, window_name in (
            (_handles.SYSTEM_MONITOR, _handles.MONITOR_WINDOW),
            (_handles.COMPARE_MODELS, _handles.COMPARE_WINDOW),
        ):
            self._action(action_name).trigger()
            self._settle(
                lambda name=window_name: self._shown(name) is not None,
                f"the window {window_name}",
                UI_S,
            )
            window = self._shown(window_name)
            if window is not None:
                window.close()
                self._settle(
                    lambda name=window_name: self._shown(name) is None,
                    f"{window_name} to close",
                    UI_S,
                )
        for action_name in (
            _handles.USER_GUIDE,
            _handles.LICENSES,
            _handles.ABOUT,
            _handles.SETUP_ASSISTANT,
        ):
            self._in_modal(self._action(action_name).trigger, lambda _modal: None)
        if settings.read_bytes() != before:
            raise _Failed("opening the other windows changed the settings file")

    def _step_monitor_times(self) -> None:
        """Run again and read the System Monitor: a bar with its time per document, and gauges.

        The window the first runs collected their chart in is gone — the restart step built a new
        one — so this step runs the queue itself, which is what fills the chart again.  The gauges
        are read while the window is shown, which is when the app polls them.
        """
        self._tabs().setCurrentIndex(0)
        self._table().selectAll()
        self._recorder.begin()
        self._click_run()
        summary = self._wait_run("the run the monitor lists")
        if summary.status is not RunStatus.DONE or len(summary.succeeded) != 3:
            raise _Failed(f"the run ended {summary.status}: {list(summary.succeeded)}")
        self._action(_handles.SYSTEM_MONITOR).trigger()
        self._settle(
            lambda: self._shown(_handles.MONITOR_WINDOW) is not None,
            f"the window {_handles.MONITOR_WINDOW}",
            UI_S,
        )
        window = self._shown(_handles.MONITOR_WINDOW)
        if window is None:  # pragma: no cover - the wait above would have failed
            raise _Failed("the system monitor is not shown")
        try:
            chart = self._of(window, ChartWidget, _handles.MONITOR_CHART)
            self._settle(lambda: bool(chart.data()[0]), "the chart's bars", UI_S)
            names, reading, proofreading = chart.data()
            listed = sorted(Path(name).name for name in names)
            if listed != sorted((PNG_NAME, PDF_NAME, TXT_NAME)):
                raise _Failed(f"the monitor lists {names}")
            if not len(names) == len(reading) == len(proofreading):
                raise _Failed(f"the monitor has {len(names)} bars and {reading}, {proofreading}")
            if any(one < 0 for one in (*reading, *proofreading)):
                raise _Failed(f"the monitor shows a time below zero: {reading}, {proofreading}")
            self._read_gauges(window)
            window.close()
            self._settle(
                lambda: self._shown(_handles.MONITOR_WINDOW) is None,
                f"the window {_handles.MONITOR_WINDOW} to close",
                UI_S,
            )
        finally:
            if self._shown(_handles.MONITOR_WINDOW) is not None:
                window.close()

    def _read_gauges(self, window: QWidget) -> None:
        """Read the processor's and the memory's live load off the monitor, if it has any."""
        cpu = window.findChild(QLabel, _handles.MONITOR_CPU_VALUE)
        ram = window.findChild(QLabel, _handles.MONITOR_RAM_VALUE)
        usage = read_system_usage()
        if cpu is None or ram is None or usage is None:
            self._readings["monitor"] = "skipped: this computer gives no live system stats"
            return
        # What the gauges print, from the app's own words: a load is a whole percentage, and a
        # memory reading names the memory this computer has, which does not change between polls.
        loads = {win.percent(value) for value in range(101)}
        self._settle(lambda: cpu.text() in loads, "the processor's reading", UI_S)
        if cpu.text() not in loads:
            raise _Failed(f"the processor's load reads {cpu.text()!r}")
        total = win.memory_use(0.0, usage.ram_total_gb).partition("/")[2]
        if not ram.text().endswith(total):
            raise _Failed(f"the memory reading {ram.text()!r} names no memory this computer has")
        self._readings["monitor"] = f"processor {cpu.text()}, memory {ram.text()}"

    def _step_shut_down(self) -> None:
        """Close the window and check that nothing of the app is left running."""
        self._window.close()
        self._settle(lambda: not self._window.isVisible(), "the window to close", UI_S)
        if not wait_for_background_tasks(BACKGROUND_MS):
            raise _Failed("a background task is still running after the window closed")
        if long_jobs_running():
            raise _Failed("a worker is still running after the window closed")
        self._check_guards()
