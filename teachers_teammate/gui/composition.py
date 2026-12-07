"""GUI composition helpers for assembling main-window dependencies."""

from __future__ import annotations

from collections.abc import Callable
import functools

from .. import __version__
from ..composition import (
    AppServices,
    build_app_services,
    diagnostics_phase,
    install_qt_log,
    log_folder,
    set_log_detail,
    start_diagnostics,
    start_logging,
)
from ..infrastructure.ollama_host import warm_up_own_host_names
from ._ai_services import AiServices
from ._app_bootstrap import GuiStart
from ._errors import install_notices, show_unexpected_anywhere
from ._main_window import MainWindow
from ._run_controller import WorkerLike
from ._window_services import PageServices, WindowServices


def ai_services(app_service: AppServices) -> AiServices:
    """Return the AI-service group the GUI is handed, over *app_service*."""
    return AiServices(
        providers=app_service.providers,
        models=app_service.models,
        offers=app_service.offers,
        keys=app_service.keys,
        data_flow=app_service.data_flow,
        recommendations=app_service.recommendations,
        speeds=app_service.speeds,
    )


def page_services(app_service: AppServices) -> PageServices:
    """Return what the Settings window and the Setup Assistant are handed."""
    return PageServices(
        ai=ai_services(app_service),
        reader=app_service.reader,
        anonymization=app_service.anonymization,
        addons=app_service.addons,
        ollama=app_service.ollama,
        setup=app_service.setup,
        stored=app_service.stored,
        activity=app_service.run,
    )


def window_services(app_service: AppServices) -> WindowServices:
    """Return what the main window and its controllers ask, grouped as they ask it."""
    return WindowServices(
        ai=ai_services(app_service),
        pages=page_services(app_service),
        run=app_service.run,
        run_checks=app_service.run_checks,
        documents=app_service.documents,
        commands=app_service.commands,
        export=app_service.export,
        comparison=app_service.comparison,
        compare_candidates=app_service.compare_candidates,
        page_preview=app_service.page_preview,
        releases=app_service.releases,
        sending_answers=app_service.sending_answers,
        settings=app_service.settings,
        log_folder=log_folder,
        # The window's setting for the log loses to a detail the start was asked for.
        log_detail=functools.partial(set_log_detail, from_setting=True),
    )


def gui_start() -> GuiStart:
    """Return what starting this process's window asks: the log, the Qt log and the error net.

    The diagnostics are the opt-in ``--diagnose``: with it, the window records what its start
    spends its time on and beats a heartbeat the watching thread checks.
    """
    diagnostics = start_diagnostics(__version__)
    if diagnostics is not None:
        diagnostics.phase("main_gui entered (imports and the early splash are done)")
        diagnostics.start_watching()
    return GuiStart(
        start_logging=lambda: start_logging(on_unexpected=show_unexpected_anywhere),
        install_qt_log=install_qt_log,
        install_notices=lambda: install_notices(log_folder=log_folder),
        phase=diagnostics_phase,
        beat=diagnostics.beat if diagnostics is not None else None,
    )


def build_main_window(
    *,
    app_service: AppServices | None = None,
    worker_factory: Callable[..., WorkerLike] | None = None,
) -> MainWindow:
    """Create the main window with the services given, or the ones this process builds."""
    # Before a widget asks where a step runs: the lookup of this computer's own names can be slow
    # on a misconfigured network, and it runs in the background.
    warm_up_own_host_names()
    services = app_service if app_service is not None else build_app_services()
    return MainWindow(
        services=window_services(services),
        worker_factory=worker_factory,
    )
