"""Text recognition, the model files it reads with, and the add-ons.

One place answers "which engines can read a page, and which models does the local server offer
for it".  And one place answers "which optional packages does this process find, which ones wait
for the next start, and what does installing one do"; the installs are slow and reach the
network, so they run in a background thread and only after the teacher asked for them.  Where a
page is read is Privacy's answer; how the preparation changes a page is the text engines'.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from ...domain.addon_packages import addon_module
from ...domain.data_location import is_ollama_cloud_model
from ...domain.install_item import InstallItem, InstallKind
from ...domain.model_tags import normalize_tag
from ...domain.ocr_engines import LOCAL_OCR_ENGINES
from ...domain.providers import OLLAMA_PROVIDER
from ..anonymization import AnonymizationService
from ..ports import AddonPackages
from ._models import ProviderModels


class ReaderService:
    """The text recognition: the engines and the models the local server offers for it."""

    def __init__(self, *, models: ProviderModels) -> None:
        self._models = models

    # ── The engines of text recognition ───────────────────────────────────

    def list_ocr_engines(self) -> list[str]:
        """Return supported OCR engine identifiers."""
        return list(LOCAL_OCR_ENGINES)

    def list_ocr_models(self, base_url: str = "") -> list[str]:
        """Return the Ollama models usable for text recognition (cloud models are left out)."""
        return [
            model
            for model in self._models.list_provider_models(OLLAMA_PROVIDER, base_url=base_url)
            if not is_ollama_cloud_model(model)
        ]


class AddonService:
    """The optional packages: what is installed, and what installing one does."""

    def __init__(
        self,
        *,
        models: ProviderModels,
        anonymization: AnonymizationService,
        packages: AddonPackages,
    ) -> None:
        self._packages = packages
        self._models = models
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

        Keys produced (only those whose *inputs* are supplied):
        - a :attr:`~.InstallKind.PROVIDER` item — for each entry in *provider_modules*
        - a :attr:`~.InstallKind.SPACY` item — for each id in *spacy_models*
        - a :attr:`~.InstallKind.OLLAMA` item — for each model in *ollama_models*
        - a :attr:`~.InstallKind.LANGCHAIN` item — for each entry in *langchain_packages*
        """
        result: dict[InstallItem, bool] = {}
        if spacy_models:
            installed_spacy = set(self._anonymization.list_installed_spacy_models())
            for model_id in spacy_models:
                result[InstallItem(InstallKind.SPACY, model_id)] = model_id in installed_spacy

        if ollama_models:
            try:
                # Compare normalised tags: "llama3.2" and "llama3.2:latest" are one model.
                pulled = {
                    normalize_tag(name)
                    for name in self._models.list_provider_models(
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

    def make_importable(self) -> None:
        """Put the packages folder on ``sys.path``, so what was just installed imports."""
        self._packages.make_importable()
