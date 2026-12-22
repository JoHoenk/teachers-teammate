"""Text recognition and the downloads.

One place answers "which engines can read a page, and which models does the local server offer
for it".  And one place answers "which models are here, and what does downloading one do"; a
download is slow and reaches the network, so it runs in a background thread and only after the
teacher asked for it.  Where a page is read is Privacy's answer; how the preparation changes a
page is the text engines'.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
import threading

from ...domain.data_location import is_ollama_cloud_model
from ...domain.install_item import InstallItem, InstallKind
from ...domain.model_tags import normalize_tag
from ...domain.name_models import NAME_MODELS
from ...domain.ocr_engines import LOCAL_OCR_ENGINES
from ...domain.providers import OLLAMA_PROVIDER
from ..anonymization import AnonymizationService
from ..ports import ModelFiles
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
    """The downloads of the Add-ons page: what is here, and what downloading one does."""

    def __init__(
        self,
        *,
        models: ProviderModels,
        anonymization: AnonymizationService,
        model_files: ModelFiles,
        license_of: Callable[[str], str | None],
    ) -> None:
        self._models = models
        self._anonymization = anonymization
        self._model_files = model_files
        self._license_of = license_of

    # ── What is here ──────────────────────────────────────────────────────

    def get_installation_status(
        self,
        *,
        spacy_models: list[str] | None = None,
        ollama_models: list[str] | None = None,
        ollama_url: str = "",
    ) -> dict[InstallItem, bool]:
        """Probe availability of the downloadable models and return a status map.

        Keys produced (only those whose *inputs* are supplied):
        - a :attr:`~.InstallKind.SPACY` item — for each id in *spacy_models*
        - a :attr:`~.InstallKind.OLLAMA` item — for each model in *ollama_models*
        """
        result: dict[InstallItem, bool] = {}
        if spacy_models:
            for model_id in spacy_models:
                model = NAME_MODELS[model_id]
                result[InstallItem(InstallKind.SPACY, model_id)] = self._model_files.is_installed(
                    model
                )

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

        return result

    def bundled_name_models(self) -> frozenset[str]:
        """Return the name-detection models this installation carries itself."""
        absent = {m.key for m in self._model_files.bundled_missing(NAME_MODELS.values())}
        return frozenset(NAME_MODELS) - absent

    def license_of(self, part: str) -> str | None:
        """Return the license of *part* (a package or a model), or ``None`` when none knows it."""
        return self._license_of(part)

    # ── Downloading ───────────────────────────────────────────────────────

    def download_name_models(
        self,
        models: Iterable[str],
        on_progress: Callable[[int, int], None] | None = None,
        cancel: threading.Event | None = None,
    ) -> None:
        """Download the name-detection *models* the app does not carry, reporting the bytes.

        Slow (a download): call it from a background thread, and only after the teacher asked.

        Raises:
            ModelDownloadCancelledError: when *cancel* is set (no partial file is kept).
            ModelDownloadError: for any other failure, with a sentence a teacher can act on.
        """
        self._model_files.download(
            [NAME_MODELS[model] for model in models],
            on_progress=on_progress,
            cancel=cancel,
        )
        self._anonymization.forget_installed_models()
