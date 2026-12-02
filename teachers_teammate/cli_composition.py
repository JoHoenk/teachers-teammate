"""CLI composition helpers for bootstrapping runtime dependencies."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import sys

from .application.composition import AppServices, build_app_services
from .application.ports import LegacyKeyStore
from .cli import exit_on_version, main
from .config import StoreLocation
from .infrastructure.storage_root import override_root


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


def run_cli_entrypoint(
    *,
    argv: Sequence[str] | None = None,
    exit_fn: Callable[[int], None] = sys.exit,
) -> None:
    """Run CLI entrypoint with composed dependencies."""
    exit_on_version(argv)
    main(app_service=build_cli_app_service(), argv=argv, exit_fn=exit_fn)
