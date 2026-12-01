"""GUI composition helpers for assembling main-window dependencies."""

from __future__ import annotations

from collections.abc import Callable

from ..application.composition import AppServices, build_app_services
from ..infrastructure.ollama_host import warm_up_own_host_names
from ._main_window import MainWindow
from ._worker import OCRWorker


def build_main_window(
    *,
    app_service: AppServices | None = None,
    worker_factory: Callable[..., OCRWorker] | None = None,
) -> MainWindow:
    """Create the main window with the services given, or the ones this process builds."""
    # Before a widget asks where a step runs: the lookup of this computer's own names can be slow
    # on a misconfigured network, and it runs in the background.
    warm_up_own_host_names()
    return MainWindow(
        app_service=app_service or build_app_services(),
        worker_factory=worker_factory,
    )
