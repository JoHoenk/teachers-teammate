"""The add-ons the application asks about, and the installs into their folder.

One adapter for everything an add-on needs of the outside world: the folder the packages live in,
what waits there for the next start, the pip that fills it, the license list it is read from, and
the import caches a failed install leaves behind.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path

from .addon_folder import addon_in_folder, addons_outdated, get_packages_dir
from .addon_imports import clear_stale_modules, importable, inject_packages_dir
from .addon_licenses import addon_license
from .addon_pip import (
    install_addon_subprocess,
    install_packages_subprocess,
    update_installed_addons,
)
from .addon_staging import addon_waits_for_restart, addons_restart_needed, pending_addon_packages


class PipAddons:
    """The add-on packages folder of this installation: what it holds, and what installs into it.

    Each method calls the function of that name this module imported, so a test of the adapter
    replaces it here.
    """

    def packages_dir(self) -> Path:
        """Return the folder the add-on packages are installed into."""
        return get_packages_dir()

    def outdated(self) -> bool:
        """Return whether an app update left add-ons that wait for *Update add-ons*."""
        return addons_outdated()

    def in_folder(self, distribution: str) -> bool:
        """Return whether *distribution* is installed as an add-on."""
        return addon_in_folder(distribution)

    def restart_needed(self) -> bool:
        """Return whether an install waits for the next start."""
        return addons_restart_needed()

    def pending(self) -> list[str]:
        """Return the names of the packages that wait for the next start."""
        return pending_addon_packages()

    def waits_for_restart(self, distribution: str) -> bool:
        """Return whether *distribution* is installed but waits for the next start."""
        return addon_waits_for_restart(distribution)

    def importable(self, modules: Iterable[str]) -> frozenset[str]:
        """Return the dotted *modules* that can be imported now."""
        return importable(modules)

    def make_importable(self) -> None:
        """Put the packages folder on ``sys.path``, so a new package imports in this run."""
        inject_packages_dir()

    def install(self, addon: str, progress_cb: Callable[[str], None]) -> None:
        """Install *addon* into the add-on packages directory with the bundled pip."""
        install_addon_subprocess(addon, self.packages_dir(), progress_cb)

    def install_packages(self, packages: list[str], progress_cb: Callable[[str], None]) -> None:
        """Install arbitrary pip *packages* into the add-on packages directory."""
        install_packages_subprocess(packages, self.packages_dir(), progress_cb)

    def update(self, progress_cb: Callable[[str], None]) -> None:
        """Install the add-ons in the packages directory again with the app's versions."""
        update_installed_addons(progress_cb)

    def license(self, package: str) -> str | None:
        """Return the license of an add-on's *package*, or ``None`` when the list does not know it."""
        return addon_license(package)

    def clear_stale(self, addon: str) -> None:
        """Evict cached ``sys.modules`` entries left over from a failed import of *addon*."""
        clear_stale_modules(addon)
