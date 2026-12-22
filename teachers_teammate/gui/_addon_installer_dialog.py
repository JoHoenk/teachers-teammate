"""The dialog that downloads a name-detection model.

A download runs on its own thread and reports the bytes as they arrive; the dialog does not close
while it runs, so the job never reports into widgets that are gone.
"""

from __future__ import annotations

from typing import cast

from PySide6.QtCore import Signal
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..application.ai_resources import AddonService
from ..application.anonymization import AnonymizationService
from ..texts import addons as txt
from ..texts import dialogs as dlg
from ..texts.models import MODEL_LABEL
from . import _html
from ._constants import _SPACY_MODEL_CHOICES
from ._download_jobs import ModelDownloadThread
from ._long_job import Failure, LongJobThread, reason_text


def _model_for_system_language(anonymization: AnonymizationService) -> str:
    """Return the spaCy model of the system language, or the multilingual fallback."""
    return anonymization.system_spacy_model() or anonymization.spacy_model_for_language("")


class _DialogWithRunningJob(QDialog):
    """A dialog that starts a job on its own thread: it does not close while the job runs.

    A close would leave the job reporting into widgets that are gone, so the window refuses it
    until the job is done; the log keeps saying what the job does and the cancel button is the
    way out.
    """

    _thread: LongJobThread | None = None

    def reject(self) -> None:
        if self._job_running():
            return
        super().reject()

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._job_running():
            event.ignore()
            return
        super().closeEvent(event)

    def _job_running(self) -> bool:
        return self._thread is not None and self._thread.isRunning()


# ── spaCy model download ───────────────────────────────────────────────────────


class SpacyModelDownloadDialog(_DialogWithRunningJob):
    """Modal dialog that downloads a spaCy model package at runtime.

    Emits ``model_downloaded(package_name)`` on success so callers can refresh
    their model list.
    """

    model_downloaded = Signal(str)

    def __init__(
        self,
        default_model: str = "",
        parent: QWidget | None = None,
        *,
        anonymization: AnonymizationService,
        addons: AddonService,
    ) -> None:
        super().__init__(parent)
        self._anonymization = anonymization
        self._addons = addons
        # No model given: preselect the one for the language this computer is set to.
        default_model = default_model or _model_for_system_language(self._anonymization)

        self.setWindowTitle(txt.SPACY_DOWNLOAD_TITLE)
        self.setMinimumWidth(520)
        self.setMinimumHeight(360)

        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        desc = QLabel(txt.SPACY_DOWNLOAD_INTRO)
        desc.setWordWrap(True)
        layout.addWidget(desc)

        from PySide6.QtWidgets import QComboBox  # noqa: PLC0415

        form = QFormLayout()
        self._model_combo = QComboBox()
        # Only what the app does not carry: the other models are installed already.
        bundled = self._addons.bundled_name_models()
        for label, pkg in _SPACY_MODEL_CHOICES:
            if pkg in bundled:
                continue
            self._model_combo.addItem(label, userData=pkg)
        idx = self._model_combo.findData(default_model)
        if idx >= 0:
            self._model_combo.setCurrentIndex(idx)
        form.addRow(MODEL_LABEL, self._model_combo)
        layout.addLayout(form)

        self._log = QPlainTextEdit()
        self._log.setReadOnly(True)
        self._log.setMinimumHeight(160)
        self._log.setPlaceholderText(txt.DOWNLOAD_LOG_PLACEHOLDER)
        layout.addWidget(self._log)

        buttons = QDialogButtonBox()
        self._download_btn = QPushButton(txt.BUTTON_DOWNLOAD)
        self._download_btn.setDefault(True)
        buttons.addButton(self._download_btn, QDialogButtonBox.ButtonRole.AcceptRole)
        self._close_btn = QPushButton(txt.BUTTON_CLOSE)
        buttons.addButton(self._close_btn, QDialogButtonBox.ButtonRole.RejectRole)
        layout.addWidget(buttons)

        self._download_btn.clicked.connect(self._start_download)
        self._close_btn.clicked.connect(self.reject)
        if not self._model_combo.count():
            # Every model the app knows is there already: nothing left to download.
            self._download_btn.setEnabled(False)
            self._download_btn.setText(txt.BUTTON_INSTALLED)

    def _start_download(self) -> None:
        self._download_btn.setEnabled(False)
        self._download_btn.setText(txt.BUTTON_DOWNLOADING)
        self._log.clear()
        self._model_combo.setEnabled(False)

        model = self._model_combo.currentData()
        self._thread = ModelDownloadThread(self._addons, [model])
        self._thread.progress.connect(self._on_progress)
        self._thread.finished_ok.connect(self._on_download_ok)
        self._thread.finished_err.connect(self._on_download_err)
        self._thread.start()

    def _on_progress(self, payload: object) -> None:
        """Write how far the download came into the dialog's log."""
        done, total = cast("tuple[float, float]", payload)
        self._log.appendPlainText(txt.megabytes(int(done), int(total)))

    def _append_log(self, line: str) -> None:
        self._log.appendPlainText(line.rstrip("\n"))
        sb = self._log.verticalScrollBar()
        sb.setValue(sb.maximum())

    def _on_download_ok(self) -> None:
        model = self._model_combo.currentData()
        self._append_log(txt.MODEL_DOWNLOADED_LOG)
        self._download_btn.setText(txt.BUTTON_DOWNLOADED)
        self._close_btn.setText(txt.BUTTON_CLOSE)
        self.model_downloaded.emit(model)

    def _on_download_err(self, reason: Failure) -> None:
        self._log.appendHtml(_html.error_line(dlg.ERROR_HEAD, reason_text(reason)))
        sb = self._log.verticalScrollBar()
        sb.setValue(sb.maximum())
        self._download_btn.setEnabled(True)
        self._download_btn.setText(txt.BUTTON_RETRY)
        self._model_combo.setEnabled(True)
