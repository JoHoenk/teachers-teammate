"""The composition root of the command line: what a start of it builds, and the way in.

A command asks the app through :class:`~.cli.CliServices`, so this module is where the app's
services are handed to it, and where the process itself is started — the add-on folder before any
import of it, and the log every warning goes to.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import sys

from .application.ports import LegacyKeyStore
from .cli import CliServices, exit_on_version, run_cli
from .composition import (
    AppServices,
    build_app_services,
    console_wanted,
    inject_addon_packages_dir,
    start_logging,
)
from .config import StoreLocation
from .infrastructure.storage_root import override_root


def cli_services(app_service: AppServices) -> CliServices:
    """Return what a command asks of the app, taken from its services."""
    return CliServices(
        providers=app_service.providers,
        settings=app_service.settings,
        reader=app_service.reader,
        run=app_service.run,
        run_checks=app_service.run_checks,
        data_flow=app_service.data_flow,
    )


def build_cli_app_service() -> AppServices:
    """Return the application's services, as the CLI entrypoints use them.

    A key an earlier version kept in the window store moves out when a command first reads it,
    so a command run before the window ever starts again still finds it.
    """
    services = build_app_services()
    store = old_key_store()
    if store is not None:
        services.keys.move_old_keys_on_use(store)
    return services


def old_key_store() -> LegacyKeyStore | None:
    """Return the window store an earlier version kept plain-text keys in (``None`` without Qt).

    The windows open it through ``gui/_qsettings.py``, which the command line may not import, so
    this opens the same store, only to move such a key out.  Goes once no supported version
    can have left a key there.
    """
    try:
        from PySide6.QtCore import QSettings  # noqa: PLC0415
    except ImportError:
        return None  # no Qt: no window ever kept a key on this computer
    location = StoreLocation.at(override_root())
    if location.ini_file is not None:
        return QSettings(str(location.ini_file), QSettings.Format.IniFormat)
    return QSettings(location.organization, location.application)


def main(
    app_service: AppServices | None = None,
    *,
    argv: Sequence[str] | None = None,
    exit_fn: Callable[[int], None] = sys.exit,
) -> None:
    """The command line's way in: start the process, run the command, exit with its code."""
    # A wheel install starts here, not in __main__ or frozen_entry.py: packages added under
    # Settings → Add-ons must be importable after a restart in every way of starting the app.
    exit_on_version(argv)
    inject_addon_packages_dir()
    # Where a warning or an unexpected error goes: always the log file, and the console with -v.
    start_logging(console=console_wanted(argv), argv=argv)
    service = app_service if app_service is not None else build_cli_app_service()
    exit_fn(run_cli(argv=argv, services=cli_services(service)))
