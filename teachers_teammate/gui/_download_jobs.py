"""The two jobs a window starts to bring something onto this computer.

Each one runs on its own thread and reports through the signals of
:class:`~teachers_teammate.gui._long_job.LongJobThread`, so a window that shows a progress bar
never waits for it and a stopped job stops at its next chunk.  The dialogs that start them are
:mod:`teachers_teammate.gui._addon_installer_dialog`; the Add-ons page and the Setup Assistant
start them through :class:`~teachers_teammate.gui._install_round.InstallRound`.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import threading
from typing import Protocol

from ..exceptions import ModelDownloadCancelledError
from ..messages import Message
from ..texts import addons as txt
from ._long_job import ABORTED, LongJobThread


class SpacyDownloads(Protocol):
    """What a spaCy model download asks of the anonymization service."""

    def download_spacy_model(
        self, model: str, target: Path, progress_cb: Callable[[str], None]
    ) -> None: ...


class OllamaPulls(Protocol):
    """What a pull asks of the Ollama server service."""

    def pull_ollama_model(
        self,
        url: str,
        model_name: str,
        progress_cb: Callable[[str, float, float], None] | None,
        abort_event: threading.Event | None,
    ) -> None: ...


class ModelDownloadThread(LongJobThread):
    """Downloads a spaCy model package and reports the log as it arrives."""

    def __init__(self, anonymization: SpacyDownloads, model: str, target: Path) -> None:
        super().__init__()
        self._anonymization = anonymization
        self._model = model
        self._target = target

    def work(self) -> None:
        self._anonymization.download_spacy_model(self._model, self._target, self.log_line.emit)

    def failure_message(self, exc: BaseException) -> Message:
        return txt.addon_failure_message(exc)


class OllamaPullThread(LongJobThread):
    """Pulls one Ollama model, reporting the stream as it arrives."""

    def __init__(self, ollama: OllamaPulls, url: str, model_name: str) -> None:
        super().__init__()
        self._ollama = ollama
        self._url = url
        self._model_name = model_name

    def work(self) -> str:
        self._ollama.pull_ollama_model(self._url, self._model_name, self._report, self.stop_event)
        if self.stopped:  # the stream just ends when the pull is stopped
            raise ModelDownloadCancelledError(ABORTED)
        return self._model_name

    def _report(self, status: str, done: float, total: float) -> None:
        # Bytes travel as floats: a Qt ``int`` is 32 bits and a model is often over 2 GB.
        self.progress.emit((status, done, total))
