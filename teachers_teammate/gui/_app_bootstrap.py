"""Shared QApplication bootstrap for the GUI, and the start of the window.

:func:`create_app` needs the application name/icon, the Linux desktop-file hint and the qdarkstyle
theme before it builds a widget; :func:`main_gui` is what ``python -m teachers_teammate.gui``,
``teachers-teammate-gui`` and the frozen bundle run.

Qt's own messages go into the log file rather than to a stderr the window lacks.

The opt-in diagnostics and the Qt log are started through
:mod:`teachers_teammate.composition`.
"""

from __future__ import annotations

from collections.abc import Callable
import logging
import os
from pathlib import Path
import sys
from typing import TYPE_CHECKING, cast

from PySide6.QtCore import QCoreApplication, Qt, QTimer
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication, QSplashScreen

from .. import __version__ as _APP_VERSION
from ..composition import (
    diagnostics_phase,
    inject_addon_packages_dir,
    install_qt_log,
    start_diagnostics,
    start_logging,
)
from ..texts import app as app_text
from . import _theme
from ._errors import install_notices, show_unexpected_anywhere
from ._image_utils import load_icon, load_pixmap

if TYPE_CHECKING:
    from ._main_window import MainWindow


def create_app(
    *,
    icon_factory: Callable[[], QIcon | None] | None = None,
    apply_theme: bool = True,
) -> QApplication:
    """Return the singleton :class:`QApplication`, configured with name/icon/theme.

    Reuses an existing instance when present so multiple windows share one app.
    ``icon_factory`` is invoked *after* the QApplication exists — building a
    :class:`QIcon`/``QPixmap`` before that aborts with "Must construct a
    QGuiApplication before a QPixmap".
    """
    install_qt_log()  # before the QApplication, so the messages of its own start are caught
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


def _default_window_factory() -> MainWindow:
    """Build the window with the process's services, for ``teachers-teammate-gui``."""
    from .composition import build_main_window  # noqa: PLC0415  # imports this module

    return build_main_window()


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
    window_factory: Callable[[], MainWindow] | None = None,
    early_splash: QSplashScreen | None = None,
) -> None:
    """Launch the Teacher's Teammate GUI.

    Args:
        window_factory: Override the default window factory (used in tests).
        early_splash:   A :class:`QSplashScreen` that was shown before the heavy GUI imports
                        so it is already visible during startup.  When provided the internal
                        splash-creation logic is skipped and the caller's splash is reused.
    """
    # Opt-in (--diagnose): where the start and any freeze of the window spend their time.
    diagnostics = start_diagnostics(_APP_VERSION)
    if diagnostics is not None:
        diagnostics.phase("main_gui entered (imports and the early splash are done)")
        diagnostics.start_watching()
    # Idempotent: frozen_entry.py and __main__.py did it already; a wheel install's entry point
    # did not, and a language model downloaded in a session would be lost after a restart.
    inject_addon_packages_dir()
    diagnostics_phase("add-on packages folder on sys.path")
    # Suppress Qt's D-Bus tray warning when org.kde.StatusNotifierWatcher is absent.
    os.environ.setdefault("QT_LOGGING_RULES", "qt.qpa.tray*=false")
    # Where a warning or an unexpected error goes: the log file, and stderr when there is one.
    # A bug that reached no handler also gets the one notice the window shows for it.
    start_logging(on_unexpected=show_unexpected_anywhere)
    # Theme is applied after the splash is shown (below) so startup feels fast.
    # app_icon is passed as a factory: it builds a QPixmap, which must not run
    # before the QApplication exists.
    app = create_app(icon_factory=app_icon, apply_theme=False)
    install_notices()  # a bug may be shown from here on
    diagnostics_phase("QApplication created")
    if diagnostics is not None:
        # The GUI thread's heartbeat: the watching thread reports when it stays silent.
        heartbeat = QTimer(app)
        heartbeat.timeout.connect(diagnostics.beat)
        heartbeat.start(50)

    _splash = _splash_to_show(early_splash)
    _theme.apply_theme(app)
    diagnostics_phase("theme applied")

    factory = window_factory or _default_window_factory
    try:
        window = factory()
        diagnostics_phase("main window built")
        window.show()
        diagnostics_phase("main window shown")
        QTimer.singleShot(0, lambda: diagnostics_phase("first turn of the event loop"))
    except BaseException:
        # Never leave the splash up behind an error dialog or a failed start.
        if _splash is not None:
            _splash.close()
        raise

    if _splash is not None:
        _splash.finish(window)

    finish_process(app.exec())
