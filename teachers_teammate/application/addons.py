"""Add-ons: what of them is installed, and the installs themselves.

One place answers "which optional packages does this process find, which ones wait for the next
start, and what does installing one do".  The installs are slow and reach the network, so they
run in a background thread and only after the teacher asked for them.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from ..domain.addon_packages import addon_module
from ..domain.install_item import (
    PAGE_MODELS_ITEM,
    READER_ITEM,
    InstallItem,
    InstallKind,
)
from ..domain.local_models import PAGE_MODELS, READER_MODELS
from ..domain.model_tags import normalize_tag
from ..domain.providers import OLLAMA_PROVIDER
from .anonymization import AnonymizationService
from .ports import AddonPackages, ModelFiles
from .providers import ProviderService
from .reader import ReaderService


class AddonService:
    """The optional packages: what is installed, and what installing one does."""

    def __init__(
        self,
        *,
        model_files: ModelFiles,
        providers: ProviderService,
        reader: ReaderService,
        anonymization: AnonymizationService,
        packages: AddonPackages,
    ) -> None:
        self._model_files = model_files
        self._packages = packages
        self._providers = providers
        self._reader = reader
        self._anonymization = anonymization

    # ── What is installed ─────────────────────────────────────────────────

    def get_installation_status(
        self,
        *,
        provider_modules: dict[str, str] | None = None,
        spacy_models: list[str] | None = None,
        ollama_models: list[str] | None = None,
        ollama_url: str = "",
        langchain_packages: dict[str, str] | None = None,
    ) -> dict[InstallItem, bool]:
        """Probe availability of optional components and return a status map.

        Keys produced (all optional — only those whose *inputs* are supplied):
        - :data:`~teachers_teammate.domain.install_item.READER_ITEM` — always checked (the
          built-in reader's model files)
        - :data:`~teachers_teammate.domain.install_item.PAGE_MODELS_ITEM` — always checked (the
          page models of the automatic preparation)
        - both, ``.bundled`` — always checked: whether the app carries those files itself, so
          the Add-ons rows say *included* not *downloaded*
        - a :attr:`~.InstallKind.PROVIDER` item — for each entry in *provider_modules*
        - a :attr:`~.InstallKind.SPACY` item — for each id in *spacy_models*
        - a :attr:`~.InstallKind.OLLAMA` item — for each model in *ollama_models*
        - a :attr:`~.InstallKind.LANGCHAIN` item — for each entry in *langchain_packages*
        """
        result: dict[InstallItem, bool] = {}
        result[READER_ITEM] = self._reader.reader_installed()
        result[PAGE_MODELS_ITEM] = self._reader.page_models_installed()
        result[READER_ITEM.bundled] = self._model_files.is_bundled(READER_MODELS)
        result[PAGE_MODELS_ITEM.bundled] = self._model_files.is_bundled(PAGE_MODELS)

        if spacy_models:
            installed_spacy = set(self._anonymization.list_installed_spacy_models())
            for model_id in spacy_models:
                result[InstallItem(InstallKind.SPACY, model_id)] = model_id in installed_spacy

        if ollama_models:
            try:
                # Compare normalised tags: "llama3.2" and "llama3.2:latest" are one model.
                pulled = {
                    normalize_tag(name)
                    for name in self._providers.list_provider_models(
                        OLLAMA_PROVIDER, base_url=ollama_url
                    )
                }
            except Exception:  # noqa: BLE001
                # Ollama may be unreachable; treat as no models pulled
                pulled = set()
            for model in ollama_models:
                result[InstallItem(InstallKind.OLLAMA, model)] = normalize_tag(model) in pulled

        result.update(self._module_status(provider_modules or {}, langchain_packages or {}))
        return result

    def _module_status(
        self, providers: dict[str, str], langchain: dict[str, str]
    ) -> dict[InstallItem, bool]:
        """Return the status of every provider and LangChain package, asked in one go."""
        modules = {
            InstallItem(kind, key): module
            for kind, named in (
                (InstallKind.PROVIDER, providers),
                (InstallKind.LANGCHAIN, langchain),
            )
            for key, module in named.items()
        }
        found = self._packages.importable(modules.values()) if modules else frozenset()
        return {item: module in found for item, module in modules.items()}

    def is_addon_available(self, addon: str) -> bool:
        """Return whether the named add-on can be imported now, one just installed included."""
        module = addon_module(addon)
        return module in self._packages.importable((module,))

    def addon_license(self, package: str) -> str | None:
        """Return the license of an add-on's package, or ``None`` when the list does not know it."""
        return self._packages.license(package)

    def pending_addon_packages(self) -> list[str]:
        """Return the normalised names of the packages that wait for the next start."""
        return self._packages.pending()

    def addons_outdated(self) -> bool:
        """Return whether an app update left add-ons that wait for *Update add-ons*.

        They stay off (the app runs on its own bundle) until :meth:`update_addons` ran.  Reads the
        folder names and one small ``WHEEL`` file per package; ``False`` outside the installed
        app.
        """
        return self._packages.outdated()

    def addon_in_folder(self, distribution: str) -> bool:
        """Return whether *distribution* is installed as an add-on in the packages folder."""
        return self._packages.in_folder(distribution)

    def addon_waits_for_restart(self, distribution: str) -> bool:
        """Return whether *distribution* is installed but waits for the next start."""
        return self._packages.waits_for_restart(distribution)

    # ── Installing ────────────────────────────────────────────────────────

    def addon_packages_dir(self) -> Path:
        """Return the persistent user-writable directory for addon packages."""
        return self._packages.packages_dir()

    def install_addon(self, addon: str, progress_cb: Callable[[str], None]) -> None:
        """Install *addon* into the packages folder using the bundled pip."""
        self._packages.install(addon, progress_cb)

    def install_packages(
        self,
        packages: list[str],
        progress_cb: Callable[[str], None],
    ) -> None:
        """Install arbitrary pip *packages* into the addon packages directory."""
        self._packages.install_packages(packages, progress_cb)

    def update_addons(self, progress_cb: Callable[[str], None]) -> None:
        """Install the add-ons in the packages directory again with the app's package versions.

        Slow (downloads): call it from a background thread, and only after the teacher asked.

        Raises:
            OSError: if the packages directory cannot be written.
            RuntimeError: if pip fails for an add-on, or this is not the installed app.
        """
        self._packages.update(progress_cb)

    def clear_stale_addon_modules(self, addon: str) -> None:
        """Evict cached sys.modules entries left over from a failed addon import."""
        self._packages.clear_stale(addon)
