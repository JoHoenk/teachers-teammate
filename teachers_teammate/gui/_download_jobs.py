"""The jobs a window starts to bring something onto this computer.

Each one runs on its own thread and reports through the signals of
:class:`~teachers_teammate.gui._long_job.LongJobThread`, so a window that shows a progress bar
never waits for it and a stopped job stops at its next chunk.  The dialogs that start them are
:mod:`teachers_teammate.gui._addon_installer_dialog`; the Add-ons page and the Setup Assistant
start them through :class:`~teachers_teammate.gui._install_round.InstallRound`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
import threading
from typing import Protocol

from ..exceptions import ModelDownloadCancelledError
from ..messages import Message, message_of
from ._long_job import ABORTED, LongJobThread


class NameModelDownloads(Protocol):
    """What a name-detection model download asks of the add-on service."""

    def download_name_models(
        self,
        models: Iterable[str],
        on_progress: Callable[[int, int], None] | None = None,
        cancel: threading.Event | None = None,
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
    """Downloads name-detection model files and reports the bytes as they arrive."""

    def __init__(self, addons: NameModelDownloads, models: Sequence[str]) -> None:
        super().__init__()
        self._addons = addons
        self._models = list(models)

    def work(self) -> list[str]:
        self._addons.download_name_models(
            self._models, on_progress=self._report, cancel=self.stop_event
        )
        if self.stopped:  # a download is checked between two chunks, so it ends there
            raise ModelDownloadCancelledError(ABORTED)
        return self._models

    def _report(self, done: int, total: int) -> None:
        # Bytes travel as floats, as a pull's do: a Qt ``int`` is 32 bits.
        self.progress.emit((float(done), float(total)))

    def failure_message(self, exc: BaseException) -> Message:
        # The store's failures carry their own sentence, worded where the download was refused.
        return message_of(exc)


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
