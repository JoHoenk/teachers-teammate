"""The install round shown: the status line, the bar, the log and the install button.

The round itself (:mod:`teachers_teammate.gui._install_round`) does the work and comes from
outside; this pane says what it is doing, in the teacher's words, and hands the click on
*Install / Download Selected* back to the page, which knows what the tabs want downloaded.

The line names the step, the bar shows the percentage of a download, and the log carries what
the download reported.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from PySide6.QtCore import QTimer, Signal
from PySide6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ....domain.install_item import InstallItem, InstallKind
from ....texts import addons as txt
from ....texts import dialogs as dlg
from ... import _handles, _html, _theme
from ..._install_round import InstallRound
from ..._long_job import ABORTED

#: How long "Copied." stays on the copy button.
_COPIED_MS = 2000


class InstallStatusPane(QWidget):
    """What the teacher sees while a download round runs, and its two buttons."""

    #: The teacher clicked *Install / Download Selected*.
    install_requested = Signal()
    #: A round ended; True when something arrived (the page then looks again).
    finished = Signal(bool)
    #: A step that downloads began: the model tree marks what the manager is pulling again.
    step_shown = Signal()

    def __init__(
        self,
        round_: InstallRound,
        labels: Sequence[Callable[[InstallItem], str | None]],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._round = round_
        self._labels = labels
        # The one status line: the running step, then the last round's result, then what the
        # detection found.
        self._idle_status = txt.ADDONS_DETECTING
        self._idle_warning = False
        self._round_result = ""
        self._round_result_warning = False
        self._round_steps: list[InstallItem] = []
        self._status_item: InstallItem | None = None
        self._status_parts: tuple[str, str, int, int] | None = None
        self._status_line = ""
        self._done_count = 0

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        self._build_status_row(layout)
        self._build_log_row(layout)
        self._build_action_row(layout)
        self._copy_timer = QTimer(self)
        self._copy_timer.setSingleShot(True)
        self._copy_timer.setInterval(_COPIED_MS)
        self._copy_timer.timeout.connect(lambda: self._copy_btn.setText(txt.ADDONS_COPY_LOG))
        # The round comes from outside and may outlive the page: only its signals arrive here.
        round_.log_line.connect(self._dl_log_append)
        round_.item_started.connect(self._on_round_item_started)
        round_.item_done.connect(self._on_round_item_done)
        round_.model_progress.connect(self._on_round_model_progress)
        round_.pull_progress.connect(self._on_round_pull_progress)
        round_.failed.connect(self._on_round_failed)
        round_.finished.connect(self._on_round_finished)
        self.refresh()

    def _build_status_row(self, layout: QVBoxLayout) -> None:
        """Build the status line and the progress bar."""
        self._status = QLabel(self._idle_status)
        self._status.setWordWrap(True)
        _theme.set_role(self._status, _theme.Role.NOTE)
        layout.addWidget(self._status)

        self._dl_progress = QProgressBar()
        self._dl_progress.setRange(0, 100)
        self._dl_progress.setTextVisible(False)
        self._dl_progress.setFixedHeight(10)
        self._dl_progress.hide()
        layout.addWidget(self._dl_progress)

    def _build_log_row(self, layout: QVBoxLayout) -> None:
        """Build the details and copy buttons, and the log they open."""
        details_row = QWidget()
        details_layout = QHBoxLayout(details_row)
        details_layout.setContentsMargins(0, 0, 0, 0)
        self._details_btn = QPushButton(txt.ADDONS_SHOW_DETAILS)
        self._details_btn.setFlat(True)
        self._details_btn.setCheckable(True)
        self._details_btn.toggled.connect(self._on_details_toggled)
        self._copy_btn = QPushButton(txt.ADDONS_COPY_LOG)
        self._copy_btn.setFlat(True)
        self._copy_btn.clicked.connect(self._on_copy_log)
        self._copy_btn.hide()
        details_layout.addWidget(self._details_btn)
        details_layout.addWidget(self._copy_btn)
        details_layout.addStretch(1)
        layout.addWidget(details_row)

        self._dl_log = QPlainTextEdit()
        self._dl_log.setReadOnly(True)
        self._dl_log.setMaximumHeight(100)
        self._dl_log.setPlaceholderText(txt.SAVED_LOG_PLACEHOLDER)
        self._dl_log.hide()
        layout.addWidget(self._dl_log)

    def _build_action_row(self, layout: QVBoxLayout) -> None:
        """Build the install button and the abort button that appears while a round runs."""
        action_row = QWidget()
        action_layout = QHBoxLayout(action_row)
        action_layout.setContentsMargins(0, 0, 0, 0)
        self._dl_install_btn = QPushButton(txt.ADDONS_INSTALL)
        self._dl_install_btn.setObjectName(_handles.MODELS_INSTALL_BUTTON)
        self._dl_install_btn.clicked.connect(self.install_requested.emit)
        self._dl_abort_btn = QPushButton(txt.ADDONS_ABORT)
        self._dl_abort_btn.setToolTip(txt.ADDONS_ABORT_TOOLTIP)
        self._dl_abort_btn.clicked.connect(self._on_abort)
        self._dl_abort_btn.hide()
        action_layout.addStretch(1)
        action_layout.addWidget(self._dl_abort_btn)
        action_layout.addWidget(self._dl_install_btn)
        layout.addWidget(action_row)

    # ── what the page sets ───────────────────────────────────────────────────────

    def set_idle(self, text: str, warning: bool = False) -> None:
        """Set the line shown when no step runs, and show it."""
        self._idle_status = text
        self._idle_warning = warning
        self.refresh()

    def refresh(self) -> None:
        """Show the most important line: the running step, the result, then the idle one."""
        if self._status_parts is not None:
            verb, item, number, total = self._status_parts
            self._set_status(txt.addons_status_step(verb, item, number, total))
            return
        if self._round_result:
            self._set_status(self._round_result, warning=self._round_result_warning)
            return
        self._set_status(self._idle_status, warning=self._idle_warning)

    def begin_round(self, steps: Sequence[InstallItem]) -> None:
        """Clear the last result and the log before a round starts."""
        self._round_steps = list(steps)
        self._round_result = ""
        self._round_result_warning = False
        self._status_item = None
        self._status_parts = None
        self._done_count = 0
        self._dl_log.clear()
        self.show_details(False)

    def round_started(self) -> None:
        """Show that a round runs: the button stays where it is, disabled, and says so."""
        self._dl_install_btn.setEnabled(False)
        self._dl_install_btn.setText(txt.ADDONS_INSTALLING)
        self._dl_abort_btn.hide()
        self.refresh()

    def show_followed_pull(self, item: InstallItem) -> None:
        """Show the pull that was already running when the page opened."""
        self._dl_log.appendPlainText(f"(pull of {item.name!r} already in progress…)")
        self._show_step(item, 1)

    def show_details(self, shown: bool) -> None:
        """Open or close the log; the button follows."""
        self._details_btn.setChecked(shown)
        self._on_details_toggled(shown)

    # ── the status line ──────────────────────────────────────────────────────────

    def _set_status(self, text: str, warning: bool = False) -> None:
        """Write the status line; *warning* colours it as something to act on."""
        self._status_line = text
        self._status.setText(text)
        tone = _theme.Tone.WARNING if warning else _theme.Tone.MUTED
        _theme.set_role(self._status, _theme.Role.NOTE, tone)

    def _show_step(self, item: InstallItem, total: int) -> None:
        """Put *item* in the status line, with the bar and Abort that belong to it."""
        self._status_item = item
        self._status_parts = (
            self._verb(item),
            self._item_label(item),
            self._step_number(item),
            total,
        )
        self._dl_progress.show()
        abortable = self._round.can_abort()
        self._dl_abort_btn.setEnabled(abortable)
        self._dl_abort_btn.setVisible(abortable)
        self._dl_progress.setRange(0, 100)
        self._dl_progress.setValue(0)
        self.step_shown.emit()
        self.refresh()

    def _step_number(self, item: InstallItem) -> int:
        """Return the position of *item* in the running round, counting from 1."""
        try:
            return self._round_steps.index(item) + 1
        except ValueError:
            # A step the round does not list counts as the first one.
            return 1

    @staticmethod
    def _verb(item: InstallItem) -> str:
        """Return what the status line says the round is doing with *item*."""
        if item.kind is InstallKind.SPACY:
            return txt.ADDONS_VERB_INSTALL
        return txt.ADDONS_VERB_DOWNLOAD

    def _item_label(self, item: InstallItem | None) -> str:
        """Return the name of *item* as the status line writes it."""
        if item is None:
            return ""
        for label_of in self._labels:
            label = label_of(item)
            if label is not None:
                return label
        return item.name

    def _on_details_toggled(self, shown: bool) -> None:
        """Show the log and its Copy button, or hide them."""
        self._dl_log.setVisible(shown)
        self._copy_btn.setVisible(shown)
        self._details_btn.setText(txt.ADDONS_HIDE_DETAILS if shown else txt.ADDONS_SHOW_DETAILS)

    def _on_copy_log(self) -> None:
        """Put the log on the clipboard, for a bug report."""
        QApplication.clipboard().setText(self._dl_log.toPlainText())
        self._copy_btn.setText(txt.ADDONS_COPIED)
        self._copy_timer.start()

    # ── following the install round ──────────────────────────────────────────────

    def _on_round_item_started(self, item: InstallItem) -> None:
        """Show the step in the status line, with the bar that belongs to it."""
        self._show_step(item, len(self._round_steps) or 1)

    def _on_round_item_done(self, _item: InstallItem) -> None:
        self._done_count += 1

    def _on_round_model_progress(self, completed: float, total: float) -> None:
        """Show how far a model download came, as the percentage the bar carries."""
        if self._status_parts is None or total <= 0:
            return
        verb, item, number, count = self._status_parts
        percent = int(100 * completed / total)
        self._set_status(txt.addons_status_percent(verb, item, number, count, percent))
        self._dl_progress.setValue(percent)

    def _on_round_pull_progress(self, status: str, completed: int, total: int) -> None:
        if self._status_parts is None:
            # A pull the main window started before this page was opened: no step to count.
            self._set_status(status)
            return
        verb, item, number, count = self._status_parts
        if total > 0:
            percent = int(100 * completed / total)
            self._set_status(txt.addons_status_percent(verb, item, number, count, percent))
            self._dl_progress.setValue(percent)
        else:
            self._set_status(txt.addons_status_step(verb, item, number, count))

    def _on_round_failed(self, item: InstallItem | None, message: str) -> None:
        self._status_parts = None
        if message == ABORTED:
            self._round_result = txt.ADDONS_ABORTED
            self._round_result_warning = False
            self._dl_log.appendPlainText(txt.ADDONS_ABORTED)
        else:
            self._round_result = txt.addons_failed(self._item_label(item), message)
            self._round_result_warning = True
            self._dl_log.appendHtml(_html.error_line(dlg.ERROR_HEAD, message))
            self.show_details(True)
        self.refresh()

    def _on_round_finished(self, installed_any: bool) -> None:
        self._status_parts = None
        self._status_item = None
        self._dl_progress.hide()
        self._dl_abort_btn.hide()
        self._dl_install_btn.setEnabled(True)
        self._dl_install_btn.setText(txt.ADDONS_INSTALL)
        if not self._round_result and installed_any:
            self._round_result = txt.addons_installed(self._done_count)
            self._round_result_warning = False
        self.refresh()
        self.finished.emit(installed_any)

    def _on_abort(self) -> None:
        self._dl_abort_btn.setEnabled(False)
        self._round.abort()

    def _dl_log_append(self, line: str) -> None:
        self._dl_log.appendPlainText(line)
        sb = self._dl_log.verticalScrollBar()
        sb.setValue(sb.maximum())
