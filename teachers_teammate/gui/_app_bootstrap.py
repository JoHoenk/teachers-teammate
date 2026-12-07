"""Shared QApplication bootstrap for the GUI, and the start of the window.

:func:`create_app` needs the application name/icon, the Linux desktop-file hint and the qdarkstyle
theme before it builds a widget; :func:`main_gui` is the Qt start that
``python -m teachers_teammate.gui``, ``teachers-teammate-gui`` and the frozen bundle run.

What belongs to the process rather than to a window — the log, the Qt log, the net for a bug that
reached no handler, the opt-in diagnostics — is what only a composition root can start, so
:class:`GuiStart` carries those calls in and :mod:`teachers_teammate.gui.composition` builds it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import logging
import os
from pathlib import Path
import sys
from typing import TYPE_CHECKING, cast

from PySide6.QtCore import QCoreApplication, Qt, QTimer
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication, QSplashScreen

from ..texts import app as app_text
from . import _theme
from ._image_utils import load_icon, load_pixmap

if TYPE_CHECKING:
    from ._main_window import MainWindow


def _nothing() -> None:
    """Do nothing: the start of a process that has nothing to start."""


def _no_phase(line: str) -> None:
    """Do nothing with *line*: a start without the opt-in diagnostics."""


@dataclass(frozen=True)
class GuiStart:
    """What starting the window asks of the process: the calls only a composition root makes.

    A window starts the same way however the app was started: the calls it does not own come in
    here, so nothing below the composition root reaches for the log or the add-on folder itself.
    """

    start_logging: Callable[[], object] = _nothing
    """Where the warnings and a bug that reached no handler go, with the net for the latter."""
    install_qt_log: Callable[[], None] = _nothing
    """Qt's own messages into the log, before the first ``QApplication``."""
    install_notices: Callable[[], None] = _nothing
    """The window's net for a bug that reached no handler, and the folder of the log it offers."""
    phase: Callable[[str], None] = _no_phase
    """Records that the start reached *line*, for the opt-in diagnostics."""
    beat: Callable[[], None] | None = None
    """The GUI thread's heartbeat, timed while the window runs; ``None`` without diagnostics."""


def create_app(
    *,
    icon_factory: Callable[[], QIcon | None] | None = None,
    apply_theme: bool = True,
    install_qt_log: Callable[[], None] = _nothing,
) -> QApplication:
    """Return the singleton :class:`QApplication`, configured with name/icon/theme.

    Reuses an existing instance when present so multiple windows share one app.
    ``icon_factory`` is invoked *after* the QApplication exists — building a
    :class:`QIcon`/``QPixmap`` before that aborts with "Must construct a
    QGuiApplication before a QPixmap".  *install_qt_log* puts Qt's own messages into the log, and
    runs before the QApplication so the messages of its own start are caught.
    """
    install_qt_log()
    existing = QApplication.instance()
    # ``instance()`` is typed as the base class; the app is a QApplication by construction.
    app = cast("QApplication", existing) if existing is not None else QApplication(sys.argv)
    app.setApplicationName("teachers-teammate")
    app.setApplicationDisplayName(app_text.NAME)
    if sys.platform.startswith("linux") and hasattr(app, "setDesktopFileName"):
        app.setDesktopFileName("teachers-teammate")
    if icon_factory is not None:
        icon = icon_factory()
        if icon is not None:
            app.setWindowIcon(icon)
    if sys.platform == "win32":
        # The native Windows style gives every QWizard its Aero look, with a back arrow in the
        # title bar; Fusion has only the modern one.
        app.setStyle("Fusion")
    if apply_theme:
        _theme.apply_theme(app)
    return app


def app_icon() -> QIcon | None:
    """Return the best available icon for the current platform."""
    assets = Path(__file__).parent.parent / "assets"
    if sys.platform == "win32":
        candidates = [
            assets / "teachers_teammate.ico",
            assets / "teachers_teammate_icon.png",
            assets / "teachers_teammate.png",
        ]
    elif sys.platform == "darwin":
        candidates = [
            assets / "teachers_teammate.icns",
            assets / "teachers_teammate_icon.png",
            assets / "teachers_teammate.png",
        ]
    else:
        candidates = [
            assets / "teachers_teammate_icon.png",
            assets / "teachers_teammate.png",
            assets / "teachers_teammate.ico",
        ]
    for path in candidates:
        if path.exists():
            icon = load_icon(path)
            if not icon.isNull():
                return icon
    return None


def finish_process(
    code: int,
    *,
    exit_fn: Callable[[int], object] | None = None,
    hard_exit: Callable[[int], object] | None = None,
    shutdown_logging: Callable[[], object] = logging.shutdown,
) -> None:
    """End the process with *code* after the event loop returned.

    A worker that was still running when its window closed (it could not be stopped within the
    grace period, for example an online service that cannot be interrupted) cannot be destroyed:
    that aborts the process with a crash dialog.  Then the process ends without cleaning up,
    after the logs were flushed.  Otherwise it is the normal ``sys.exit``.
    """
    from ._long_job import long_jobs_running  # noqa: PLC0415  # keeps start-up light

    if long_jobs_running():
        shutdown_logging()
        for stream in (sys.stdout, sys.stderr):
            try:
                if stream is not None:
                    stream.flush()
            except OSError, ValueError:
                pass  # a stream that cannot be flushed has nowhere left to report it
        (hard_exit or os._exit)(code)
        return
    (exit_fn or sys.exit)(code)


def _splash_to_show(early: QSplashScreen | None) -> QSplashScreen | None:
    """Return the splash to keep up: *early*, or a new one made from the app's image now."""
    if early is not None:
        return early
    image = Path(__file__).parent.parent / "assets" / "teachers_teammate.png"
    if not image.exists():
        return None
    pix = load_pixmap(image)
    if pix.isNull():
        return None
    # Scale down if the image is very large while preserving aspect ratio.
    if pix.width() > 600 or pix.height() > 600:
        pix = pix.scaled(
            600,
            600,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
    splash = QSplashScreen(pix)
    splash.show()
    QCoreApplication.processEvents()  # the splash must be on screen before the next phase
    return splash


def main_gui(
    *,
    window_factory: Callable[[], MainWindow],
    start: GuiStart,
    early_splash: QSplashScreen | None = None,
) -> None:
    """Launch the Teacher's Teammate GUI.

    Args:
        window_factory: Builds the window; the composition root hands in the one of its process.
        early_splash:   A :class:`QSplashScreen` that was shown before the heavy GUI imports
                        so it is already visible during startup.  When provided the internal
                        splash-creation logic is skipped and the caller's splash is reused.
        start:          The calls into the process; ``GuiStart()`` makes none.
    """
    # Suppress Qt's D-Bus tray warning when org.kde.StatusNotifierWatcher is absent.
    os.environ.setdefault("QT_LOGGING_RULES", "qt.qpa.tray*=false")
    # Where a warning or an unexpected error goes: the log file, and stderr when there is one.
    # A bug that reached no handler also gets the one notice the window shows for it.
    start.start_logging()
    # Theme is applied after the splash is shown (below) so startup feels fast.
    # app_icon is passed as a factory: it builds a QPixmap, which must not run
    # before the QApplication exists.
    app = create_app(icon_factory=app_icon, apply_theme=False, install_qt_log=start.install_qt_log)
    start.install_notices()  # a bug may be shown from here on
    start.phase("QApplication created")
    if start.beat is not None:
        # The GUI thread's heartbeat: the watching thread reports when it stays silent.
        heartbeat = QTimer(app)
        heartbeat.timeout.connect(start.beat)
        heartbeat.start(50)

    _splash = _splash_to_show(early_splash)
    _theme.apply_theme(app)
    start.phase("theme applied")

    try:
        window = window_factory()
        start.phase("main window built")
        window.show()
        start.phase("main window shown")
        QTimer.singleShot(0, lambda: start.phase("first turn of the event loop"))
    except BaseException:
        # Never leave the splash up behind an error dialog or a failed start.
        if _splash is not None:
            _splash.close()
        raise

    if _splash is not None:
        _splash.finish(window)

    finish_process(app.exec())
