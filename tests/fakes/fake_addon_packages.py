"""The add-on packages folder as a test scripts it: what it holds, and the installs into it.

``AddonPackages`` is the folder the add-on packages live in and the pip that fills it.  A test hands
one of these to :func:`~teachers_teammate.composition.build_app_services`, so the
service's policy — what an add-on needs, what a row of the install list says — stays the real one
and nothing is installed or imported for real.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path

from teachers_teammate.application.ports import AddonPackages


class FakeAddonPackages:
    """What a test scripted about the add-on folder, and every install it recorded."""

    def __init__(
        self,
        *,
        packages_dir: Path | None = None,
        installed: bool = True,
        imports: Iterable[str] | None = None,
        licenses: Mapping[str, str] | None = None,
        outdated: bool = False,
        restart_needed: bool = False,
        pending: Sequence[str] = (),
    ) -> None:
        #: The folder the service says the packages are installed into.
        self._packages_dir = packages_dir if packages_dir is not None else Path("packages")
        #: Whether an add-on counts as installed: ``in_folder`` and ``importable``.
        self.installed = installed
        #: The modules that can be imported; ``None`` means every module answers *installed*.
        self._imports = None if imports is None else frozenset(imports)
        self._licenses = dict(licenses or {})
        self._outdated = outdated
        self._restart_needed = restart_needed
        self._pending = list(pending)
        #: Each install, as ``(add-on, progress callback)``.
        self.installs: list[tuple[str, Callable[[str], None]]] = []
        #: Each question which modules can be imported, with the modules asked about.
        self.import_checks: list[frozenset[str]] = []
        #: Each install of plain packages, as ``(packages, progress callback)``.
        self.package_installs: list[tuple[list[str], Callable[[str], None]]] = []
        #: Each update, with the caller's log callback.
        self.updates: list[Callable[[str], None]] = []
        #: The add-ons whose stale module entries were cleared.
        self.cleared: list[str] = []
        #: How often the packages folder was put on ``sys.path``.
        self.injected = 0

    def packages_dir(self) -> Path:
        """Return the scripted add-on packages folder."""
        return self._packages_dir

    def outdated(self) -> bool:
        """Return whether an app update left add-ons behind."""
        return self._outdated

    def in_folder(self, distribution: str) -> bool:
        """Return whether *distribution* counts as installed."""
        return self.installed

    def restart_needed(self) -> bool:
        """Return whether a scripted install waits for the next start."""
        return self._restart_needed

    def pending(self) -> list[str]:
        """Return the scripted names of the packages that wait for the next start."""
        return list(self._pending)

    def waits_for_restart(self, distribution: str) -> bool:
        """Return whether *distribution* is installed but waits for the next start."""
        return self._restart_needed

    def make_importable(self) -> None:
        """Record that the packages folder was put on ``sys.path``."""
        self.injected += 1

    def importable(self, modules: Iterable[str]) -> frozenset[str]:
        """Return the *modules* that can be imported now, and record the question."""
        asked = frozenset(modules)
        self.import_checks.append(asked)
        if self._imports is None:
            return asked if self.installed else frozenset()
        return asked & self._imports

    def install(self, addon: str, progress_cb: Callable[[str], None]) -> None:
        """Record the install of *addon*."""
        self.installs.append((addon, progress_cb))

    def install_packages(self, packages: list[str], progress_cb: Callable[[str], None]) -> None:
        """Record the install of plain *packages*."""
        self.package_installs.append((list(packages), progress_cb))

    def update(self, progress_cb: Callable[[str], None]) -> None:
        """Record an update with the caller's log callback."""
        self.updates.append(progress_cb)

    def license(self, package: str) -> str | None:
        """Return the scripted license of *package*, or ``None`` when none is scripted."""
        return self._licenses.get(package)

    def clear_stale(self, addon: str) -> None:
        """Record that *addon* left stale module entries behind."""
        self.cleared.append(addon)


def as_addon_packages(packages: FakeAddonPackages) -> AddonPackages:
    """Return *packages* as the port, so the type checker holds it to it."""
    return packages
