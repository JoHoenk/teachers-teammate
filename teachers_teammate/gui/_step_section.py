"""The heading of a numbered step and the line between two steps.

The panel's four steps are read as one workflow, so their headings and separators look the same
everywhere; keeping them here means the look is set once and the panel only names the step.
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from ..texts import main_window as txt
from . import _theme


def step_header(text: str, tooltip: str) -> QWidget:
    """Return the heading of a step: its name, and an "i" that explains it."""
    row = QWidget()
    h = QHBoxLayout(row)
    h.setContentsMargins(0, 4, 0, 2)
    lbl = QLabel(text.upper())
    _theme.set_role(lbl, _theme.Role.HEADING)
    info = QLabel(txt.STEP_INFO_MARK)
    _theme.set_role(info, _theme.Role.INFO_DISC, tone=_theme.Tone.INFO)
    info.setAlignment(Qt.AlignmentFlag.AlignCenter)
    info.setToolTip(tooltip)
    h.addWidget(lbl)
    h.addStretch()
    h.addWidget(info)
    return row


def separator() -> QWidget:
    """Return a thin line between two steps."""
    container = QWidget()
    layout = QVBoxLayout(container)
    layout.setContentsMargins(0, 6, 0, 6)
    layout.setSpacing(0)
    line = QFrame()
    line.setFrameShape(QFrame.Shape.HLine)
    _theme.set_role(line, _theme.Role.SEPARATOR)
    layout.addWidget(line)
    return container
