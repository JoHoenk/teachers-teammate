"""Plain-language "where is my data processed?" widgets.

Presentation only: the words come from :mod:`teachers_teammate.texts.privacy` and the
places from the application service
(:meth:`~teachers_teammate.application.data_flow.DataFlowService.describe_data_flow`); the
colours and the dots here only dress them, they never decide anything.
"""

from __future__ import annotations

from html import escape

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from ..domain.data_location import (
    DataFlow,
    DataFlowStage,
    DataLocation,
    PrivacyLevel,
    StageLocation,
)
from ..texts import main_window as win
from ..texts import privacy
from . import _handles, _html, _theme

#: The tone of each level: green keeps everything on this machine, red sends names.
_LEVEL_TONES = {
    PrivacyLevel.LOCAL: _theme.Tone.SUCCESS,
    PrivacyLevel.OWN_SERVER: _theme.Tone.WARNING,
    PrivacyLevel.ANON_EU: _theme.Tone.CAUTION,
    PrivacyLevel.ANON_NON_EU: _theme.Tone.WARNING,
    PrivacyLevel.NAMES_EU: _theme.Tone.ERROR,
    PrivacyLevel.NAMES_NON_EU: _theme.Tone.ERROR,
}


def level_tone(level: PrivacyLevel) -> _theme.Tone:
    """Return the tone that stands for *level*, for a label."""
    return _LEVEL_TONES[level]


def level_dot(level: PrivacyLevel) -> str:
    """Return the coloured dot that stands for *level*, as rich text."""
    return _html.toned(win.DOT_MARK, level_tone(level))


def location_level(location: StageLocation) -> PrivacyLevel:
    """Return the worst level *location* can stand for, for hints that know nothing of names."""
    if location.location is DataLocation.THIS_COMPUTER:
        return PrivacyLevel.LOCAL
    if location.location is DataLocation.OTHER_COMPUTER:
        return PrivacyLevel.OWN_SERVER
    return PrivacyLevel.NAMES_NON_EU


def _marked(stage: DataFlowStage, text: str, *, enabled: bool) -> str:
    """Return *text* (plain words) behind the step's dot; grey all over while unticked."""
    if not enabled:
        return _html.toned(f"{win.DOT_MARK} {text}", _theme.Tone.MUTED)
    return f"{level_dot(stage.privacy_level)} {escape(text)}"


def uses_line(stage: DataFlowStage, model: str, *, enabled: bool = True) -> str:
    """Return the "uses" line under a step as rich text: a dot, the model and the place.

    The dot has the colour of the step's privacy level while the step is on; an unticked step
    is grey all over, but still names what ticking it would use.
    """
    return _marked(stage, privacy.uses_text(stage, model), enabled=enabled)


def same_model_line(stage: DataFlowStage, *, enabled: bool = True) -> str:
    """Return the "uses" line of a step that runs the same model as the step before it."""
    return _marked(stage, privacy.SAME_MODEL_AS_PROOFREADING, enabled=enabled)


def names_line(stage: DataFlowStage) -> str:
    """Return the grey line under personal-info removal, empty while the step is off."""
    text = privacy.names_text(stage)
    return _html.toned(text, _theme.Tone.MUTED) if text else ""


class LocationHint(QLabel):
    """One line under an engine / AI-service picker: where the chosen option runs."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setTextFormat(Qt.TextFormat.RichText)
        self.setWordWrap(True)
        _theme.set_role(self, _theme.Role.SMALL)

    def set_location(self, location: StageLocation, note: str = "", details: str = "") -> None:
        """Show *location* with a short *note* (one line); *details* go into the tooltip."""
        text = f"{level_dot(location_level(location))} "
        text += f"<b>{escape(location.label)}</b>"
        if note:
            text += f" — {escape(note)}"
        self.setText(text)
        self.setToolTip(details or location.details)


class UsesLine(QWidget):
    """The grey line under a step in the main window: what it uses, and a "change…" link.

    The text comes from :func:`uses_line`; the link (when the step has a place in Settings)
    emits :attr:`change_requested`.
    """

    #: "change…" was clicked.
    change_requested = Signal()

    def __init__(self, *, with_link: bool = True, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(22, 0, 0, 0)  # under the text of the checkbox above
        layout.setSpacing(6)
        self.label = QLabel()
        _theme.set_role(self.label, _theme.Role.SMALL)
        self.label.setTextFormat(Qt.TextFormat.RichText)
        self.label.setWordWrap(True)
        layout.addWidget(self.label, stretch=1)
        self.change_link = QLabel(_html.link("change", privacy.CHANGE_LINK))
        _theme.set_role(self.change_link, _theme.Role.SMALL)
        self.change_link.linkActivated.connect(lambda _link: self.change_requested.emit())
        self.change_link.setVisible(with_link)
        layout.addWidget(self.change_link)

    def set_line(self, text: str, tooltip: str = "") -> None:
        """Show *text* (rich text) with *tooltip*; an empty text hides the whole line."""
        self.label.setText(text)
        self.label.setToolTip(tooltip)
        self.setVisible(bool(text))

    def text(self) -> str:
        """Return the rich text shown."""
        return self.label.text()


class DataFlowSummary(QFrame):
    """Compact box with the verdict on where the documents go, and what to do about it.

    The step-by-step lines ("uses: …") sit under the steps in the main window; the box keeps
    the headline and the advice.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName(_handles.DATA_FLOW_SUMMARY)
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setToolTip(privacy.DATA_FLOW_TOOLTIP)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 6, 8, 6)
        layout.setSpacing(3)
        self._title = QLabel(privacy.DATA_FLOW_TITLE)
        _theme.set_role(self._title, _theme.Role.HEADING)
        self._body = QLabel()
        self._body.setTextFormat(Qt.TextFormat.RichText)
        self._body.setWordWrap(True)
        layout.addWidget(self._title)
        layout.addWidget(self._body)

    def body(self) -> str:
        """Return the verdict and the advice as rich text, as the box shows them."""
        return self._body.text()

    def set_flow(self, flow: DataFlow) -> None:
        """Re-render for *flow*."""
        level = flow.level
        dot = win.DOT_MARK if level is PrivacyLevel.LOCAL else win.TRIANGLE_MARK
        rows = [
            _html.span(
                f"<b>{dot} {escape(privacy.level_text(level))}</b>",
                colour=_theme.TONE_COLOURS[level_tone(level)],
            )
        ]
        rows.extend(_html.toned(privacy.advice_text(tip), _theme.Tone.MUTED) for tip in flow.advice)
        self._body.setText("<br>".join(rows))
        self._body.updateGeometry()  # the advice lines come and go: re-measure the height
        self.updateGeometry()
