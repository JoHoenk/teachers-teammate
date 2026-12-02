"""Text recognition: the engines, the models they read with, and the reader's model files.

One place answers "which engines can read a page, which models does the local server offer
for it, and are the reader's model files downloaded".  The model files are downloaded only on
request, never at start-up.  Where a page is read is Privacy's answer; how the preparation
changes a page is the text engines'.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import threading

from ..domain.data_location import is_ollama_cloud_model
from ..domain.local_models import PAGE_MODELS, READER_MODELS
from ..domain.ocr_engines import LOCAL_OCR_ENGINES
from ..domain.providers import OLLAMA_PROVIDER
from .ports import ModelFiles
from .providers import ProviderService


class ReaderService:
    """The text recognition: the engines, their models, and the reader's model files."""

    def __init__(
        self,
        *,
        model_files: ModelFiles,
        providers: ProviderService,
    ) -> None:
        self._model_files = model_files
        self._providers = providers

    # ── The engines of text recognition ───────────────────────────────────

    def list_ocr_engines(self) -> list[str]:
        """Return supported OCR engine identifiers."""
        return list(LOCAL_OCR_ENGINES)

    def list_ocr_models(self, base_url: str = "") -> list[str]:
        """Return the Ollama models usable for text recognition (cloud models are left out)."""
        return [
            model
            for model in self._providers.list_provider_models(OLLAMA_PROVIDER, base_url=base_url)
            if not is_ollama_cloud_model(model)
        ]

    # ── The built-in reader's model files ─────────────────────────────────

    def reader_installed(self) -> bool:
        """Return whether the built-in reader's model files are downloaded."""
        return not self._model_files.missing(READER_MODELS)

    def download_reader(
        self,
        on_progress: Callable[[int, int], None] | None = None,
        cancel: threading.Event | None = None,
    ) -> None:
        """Download the built-in reader's model files (only ever on the teacher's request).

        Raises:
            ModelDownloadError: with a sentence a teacher can act on.
            ModelDownloadCancelledError: when *cancel* was set.
        """
        self._model_files.download(READER_MODELS, on_progress=on_progress, cancel=cancel)

    # ── The page models of the automatic image preparation ────────────────

    def page_models_installed(self) -> bool:
        """Return whether the page models (turn, flatten) are downloaded."""
        return not self._model_files.missing(PAGE_MODELS)

    def download_page_models(
        self,
        on_progress: Callable[[int, int], None] | None = None,
        cancel: threading.Event | None = None,
    ) -> None:
        """Download the page models (only ever on the teacher's request).

        Raises:
            ModelDownloadError: with a sentence a teacher can act on.
            ModelDownloadCancelledError: when *cancel* was set.
        """
        self._model_files.download(PAGE_MODELS, on_progress=on_progress, cancel=cancel)

    def models_dir(self) -> Path:
        """Return the folder the downloaded model files live in."""
        return self._model_files.root()
