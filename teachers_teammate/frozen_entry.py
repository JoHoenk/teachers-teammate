"""The entry point of the installed app: PyInstaller freezes this module.

A source run starts the GUI with ``python -m teachers_teammate.gui``. Everything a bundle is
started for besides a normal start dispatches here, before the GUI is imported: the smoke test,
the walkthrough script, and the uninstaller's key removal.

It builds concrete classes, so it is a composition exception (AGENTS.md).
"""

from __future__ import annotations

from pathlib import Path
import sys

#: These are not a start of the app: they run beside it, so the clean-up a start does is left to
#: the next normal start.
_HELPER_MODES = (
    "--_smoke_test",
    "--_run_script",
    "--_forget_keys",
    "--_set_update_check",
)


def _clean_retired_folders(argv: list[str]) -> None:
    """Delete the folders an earlier version installed add-on packages into."""
    if any(mode in argv for mode in _HELPER_MODES):
        return
    from teachers_teammate.infrastructure.storage_root import (  # noqa: PLC0415
        remove_retired_addon_folders,
    )

    remove_retired_addon_folders()


def _splash_image() -> Path:
    """Return the splash image of a frozen bundle, or of this source tree."""
    if getattr(sys, "frozen", False):
        return (
            Path(getattr(sys, "_MEIPASS", "."))
            / "teachers_teammate"
            / "assets"
            / ("teachers_teammate.png")
        )
    return Path(__file__).resolve().parent / "assets" / "teachers_teammate.png"


def _start_gui() -> int:
    """Show the splash while the GUI's heavy imports load, then start the GUI."""
    splash = None
    try:
        from PySide6.QtCore import Qt  # noqa: PLC0415
        from PySide6.QtGui import QPixmap  # noqa: PLC0415
        from PySide6.QtWidgets import QApplication, QSplashScreen  # noqa: PLC0415

        from teachers_teammate.infrastructure import qt_log  # noqa: PLC0415

        qt_log.install()  # before the QApplication: a platform plugin that fails says so here
        app = QApplication.instance() or QApplication(sys.argv)
        image = _splash_image()
        if image.exists():
            pixmap = QPixmap(str(image))
            if not pixmap.isNull():
                if pixmap.width() > 600 or pixmap.height() > 600:
                    pixmap = pixmap.scaled(
                        600,
                        600,
                        Qt.AspectRatioMode.KeepAspectRatio,
                        Qt.TransformationMode.SmoothTransformation,
                    )
                # No always-on-top hint: a startup error dialog must never hide behind it.
                splash = QSplashScreen(pixmap)
                splash.show()
                app.processEvents()
    except Exception:  # noqa: BLE001  # a bundle without Qt: the GUI import below reports it
        splash = None

    from teachers_teammate.infrastructure.logging_setup import start_logging  # noqa: PLC0415

    start_logging()  # before the heavy imports: a bundle's import error has no console to reach

    try:
        from teachers_teammate.gui import main_gui  # noqa: PLC0415
        from teachers_teammate.gui.composition import (  # noqa: PLC0415
            build_main_window,
            gui_start,
        )

        start = gui_start()
    except BaseException:
        # A failed import must not leave the splash covering the error dialog.
        if splash is not None:
            splash.close()
        raise

    main_gui(window_factory=build_main_window, early_splash=splash, start=start)
    return 0


def main() -> int:
    """Dispatch the mode ``sys.argv`` names, and start the GUI when it names none."""
    argv = sys.argv

    _clean_retired_folders(argv)

    # Each mode imports its own part of ``frozen_modes`` here: that module reads GUI modules at
    # import time, and a normal start must reach the splash first.
    if "--_smoke_test" in argv:
        from teachers_teammate.frozen_modes import run_smoke_test  # noqa: PLC0415

        return run_smoke_test(Path(argv[argv.index("--_smoke_test") + 1]))

    if "--_run_script" in argv:
        rest = argv[argv.index("--_run_script") + 1 :]
        if len(rest) < 2:
            return 2

        from teachers_teammate.frozen_modes import run_script  # noqa: PLC0415

        return run_script(Path(rest[0]), Path(rest[1]), rest[2:])

    if "--_forget_keys" in argv:
        from teachers_teammate.frozen_modes import forget_keys  # noqa: PLC0415

        return forget_keys()

    if "--_set_update_check" in argv:
        from teachers_teammate.frozen_modes import set_update_check  # noqa: PLC0415

        return set_update_check(*argv[argv.index("--_set_update_check") + 1 :][:2])

    return _start_gui()


if __name__ == "__main__":
    raise SystemExit(main())
