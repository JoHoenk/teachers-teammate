"""The busy bar, the status lines and the combo helper a window shows while it waits.

A model list, a download and a pull all take a moment, and every widget that shows one shows the
same three things: a small indeterminate bar, a grey line that says what is happening, and the
answer when it is over.  They live here once, so a status line reads the same in the main window
and in Settings.
"""

from __future__ import annotations

from PySide6.QtWidgets import QComboBox, QLabel, QProgressBar, QWidget

from ..texts import main_window
from ..texts.models import STATUS_ERROR, STATUS_KEY_MISSING, STATUS_LOADING
from . import _html, _theme

#: What the line says before anything has arrived.
LOADING_LINE = _html.toned(STATUS_LOADING, _theme.Tone.MUTED)

#: What the line says when the service has no key yet.
KEY_MISSING_LINE = _html.toned(STATUS_KEY_MISSING, _theme.Tone.WARNING)

#: What the line says when the query failed.
ERROR_LINE = _html.toned(STATUS_ERROR, _theme.Tone.ERROR)


class BusyIndicator(QProgressBar):
    """Small indeterminate bar shown next to a model combo while its list is being fetched."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setRange(0, 0)
        self.setFixedWidth(64)
        self.setTextVisible(False)
        self.setVisible(False)

    def wait(self, status: QLabel, guidance: QWidget, text: str) -> None:
        """Show the bar; *status* says what *text* names, and *guidance* steps aside.

        A hint line under a list that is still on its way would read like an answer, so it stays
        hidden until the answer is in.  The reason in *text* spares the wait a bare spinner.
        """
        self.setVisible(True)
        status.setText(busy_line(text))
        guidance.setVisible(False)

    def done(self) -> None:
        """Hide the bar: the answer is in."""
        self.setVisible(False)


def busy_line(text: str) -> str:
    """Return the grey line shown while what *text* names is still on its way."""
    return _html.toned(f"{main_window.DOT_MARK} {text}", _theme.Tone.MUTED)


def set_combo(combo: QComboBox, value: str) -> None:
    """Select *value* in *combo*, taking a value it does not offer when the combo is editable."""
    idx = combo.findText(value)
    if idx >= 0:
        combo.setCurrentIndex(idx)
    elif combo.isEditable():
        combo.setCurrentText(value)
