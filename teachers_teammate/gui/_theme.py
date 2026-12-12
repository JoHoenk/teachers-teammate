"""The one home for the GUI's look: its colours, font sizes and widget roles.

qdarkstyle is the ground: its dark palette is the base a colour is read against.  On top of it
sit the roles, and a role says what a colour *means* — a failure, a warning, a note, a stored
result.  A widget names a role (:func:`set_role`) instead of writing a stylesheet, and a colour it
paints is ``QColor(_theme.ERROR)``.

A role is *what* a widget is — a note, a heading, a button that starts something — and a tone is
what colour it reports.  :data:`RULES` gives each role the widgets it may be set on, its look, its
size and weight, and how it takes its tone; :func:`stylesheet` is generated from that one table,
so a role without a rule cannot be added and a role on the wrong widget fails where it is set.

Nothing else in ``gui/`` or ``texts/`` holds a hex value, a ``font-size`` or a
``setStyleSheet`` call: ``tests/architecture/test_styles_centralised.py`` keeps it so.  The sizes are in
points, relative to the platform's own font, so the proportions hold on Windows (9 pt), macOS
(13 pt) and Linux (10 to 11 pt).

Every colour a word is written in, and every word on a fill, reaches 4.5:1;
``tests/gui/test_theme.py`` holds it there.

:func:`apply_theme` is the only place a stylesheet is set on the application.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum

from PySide6.QtGui import QColor, QFont, QFontMetrics
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QLabel,
    QListWidget,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QTabBar,
    QToolButton,
    QWidget,
)
import qdarkstyle
from qdarkstyle.dark.palette import DarkPalette

from ..application.documents import ItemKind

# ── The ground ────────────────────────────────────────────────────────────────

BACKGROUND = DarkPalette.COLOR_BACKGROUND_1
"""The window behind everything, which a weaker tint is blended towards."""
TEXT = DarkPalette.COLOR_TEXT_1
"""Ordinary words."""
TEXT_HEADING = DarkPalette.COLOR_TEXT_3
"""A heading: a step's name, a box's title."""

# ── What a colour means ───────────────────────────────────────────────────────

MUTED = "#9DA9B5"
"""A note, a caption, a step that is off, a stage that is pending; the student's strike."""
ERROR = "#ff6b6b"
"""A failure, and the words the model took out."""
WARNING = "#e67e22"
"""Something that needs a look before the run is right."""
CAUTION = "#c9a227"
"""Anonymised text sent within the EU."""
SUCCESS = "#2ecc71"
"""A step that succeeded; a model that suits the computer."""
SUCCESS_STORED = "#27ae60"
"""A ✓ that comes from the store rather than from the run going on now."""
INFO = "#3498db"
"""Busy: a download, a check that is running."""
INSERT = "#58a6ff"
"""Text the correction put in."""

# ── The stages of a run ───────────────────────────────────────────────────────
# One colour each, in the chart's bars and in the results table while a stage runs.

STAGE_OCR = "#3498db"
"""Text recognition."""
STAGE_PROOFREADING = "#e67e22"
"""Proofreading."""
STAGE_EVALUATION = "#b07cd6"
"""The content review."""

# ── Fills with text on them ───────────────────────────────────────────────────

ROW_SAVED = "#1a3d2a"
"""A results row whose file was saved."""
ROW_ERROR = "#3d1a1a"
"""A row that is wrong: a results row whose file failed, a pattern the teacher has to fix."""
ROW_NEUTRAL = "#2b2b2b"
"""A results row that is neither: skipped or stopped."""
HOVER_WASH: tuple[int, int, int, int] = (255, 255, 255, 18)
"""The faint light a hovered results row takes, as red, green, blue and alpha."""
BANNER = "#6a5200"
"""The update banner and every other dark amber box."""
BANNER_LINK = "#ffd966"
"""A link on the banner: readable on its dark amber."""
HIGHLIGHT = "#ffe066"
"""The one bright fill, with dark text on it: a chosen item, a replaced placeholder."""
HIGHLIGHT_TEXT = "#222222"
"""The dark text that fill carries."""
SCAN_SURROUND = "#f0f0f0"
"""The paper behind a scan: the page itself, not the theme."""
BUTTON_FILL = "#1e8449"
"""A button that starts something (Run, Proofread this document)."""
BUTTON_HOVER = "#17663b"
BUTTON_DISABLED = "#95a5a6"
BUTTON_TEXT = "#ffffff"
OUTLINE_BORDER = "#555"
"""The edge of a small button beside a row, which is outlined rather than filled."""
OUTLINE_BORDER_HOVER = "#aaa"
"""The edge it takes while the pointer is on it."""
OUTLINE_HOVER_FILL = "#2c3e50"
"""The fill it takes then."""
SEPARATOR = "#444"
"""The thin line between two steps."""
DISC_TEXT = DarkPalette.COLOR_BACKGROUND_1
"""The text on a coloured disc, disc and colour light enough to carry a dark glyph."""

# ── The Check tab ─────────────────────────────────────────────────────────────

CHIP_BACKGROUND = "#34393e"
CHIP_TEXT = "#d3d8dc"
"""A badge in the list and a chip in the card: neutral grey, whatever the category says."""

#: Background and text colour of a mark in the text: what kind of thing the item is.
MARK_COLOURS: dict[ItemKind, tuple[str, str]] = {
    ItemKind.CORRECTION: ("#1d4a2b", "#c6f7d0"),
    ItemKind.UNEXPLAINED: ("#1d4a2b", "#c6f7d0"),
    ItemKind.CHANGED: ("#22406b", "#cfe1ff"),
    ItemKind.OWN: ("#22406b", "#cfe1ff"),
    ItemKind.TAKEN_OUT: ("#4a5058", "#dfe4e8"),
    ItemKind.UNCLEAR: ("#4d3a12", "#ffdf9e"),
    ItemKind.LEFT_OUT: ("#4d3a12", "#ffdf9e"),
}

#: The accent of a kind: its underline in the text, the bar at the left of its list row and its
#: swatch in the legend.  Four colours for seven kinds, since four things happened to the text.
MARK_ACCENTS: dict[ItemKind, str] = {
    ItemKind.CORRECTION: "#4caf50",
    ItemKind.UNEXPLAINED: "#4caf50",
    ItemKind.CHANGED: "#4a90d9",
    ItemKind.OWN: "#4a90d9",
    ItemKind.UNCLEAR: "#e0a030",
    ItemKind.LEFT_OUT: "#e0a030",
    ItemKind.TAKEN_OUT: "#8c949b",
}

#: The wash the scan draws over a marked sentence, one per band: the surest read first.  The
#: page shows through it, so the words stay readable while the shade says how hard they were.
SCAN_WASHES: tuple[tuple[str, int], ...] = (
    ("#8bc34a", 34),
    ("#ffc107", 58),
    ("#ff9800", 86),
    ("#f44336", 120),
)

#: How far a weaker tint is blended towards the background.
_WEAKER_SHARE = 0.45


def pale(colour: str) -> str:
    """Return *colour* blended towards the background: the same hue, drawn weaker."""
    tint = QColor(colour)
    base = QColor(BACKGROUND)
    return QColor(
        round(tint.red() + (base.red() - tint.red()) * _WEAKER_SHARE),
        round(tint.green() + (base.green() - tint.green()) * _WEAKER_SHARE),
        round(tint.blue() + (base.blue() - tint.blue()) * _WEAKER_SHARE),
    ).name()


def scan_wash(shade: int) -> QColor:
    """Return the colour the scan draws a marked sentence in for *shade*.

    *shade* is the band of the lines' mean confidence, 0 for the surest read: it steps through
    :data:`SCAN_WASHES`, and anything wider than the steps is drawn in the last one.
    """
    colour, alpha = SCAN_WASHES[min(max(shade, 0), len(SCAN_WASHES) - 1)]
    wash = QColor(colour)
    wash.setAlpha(alpha)
    return wash


# ── Font sizes ────────────────────────────────────────────────────────────────

#: The size of a font that is defined in pixels and so has none in points.
_FALLBACK_POINT_SIZE = 10.0


def base_point_size() -> float:
    """Return the platform's default font size in points."""
    size = QApplication.font().pointSizeF()
    return size if size > 0 else _FALLBACK_POINT_SIZE


class Tone(StrEnum):
    """The state a line or a badge reports, and so the colour it takes."""

    MUTED = "muted"
    """Nothing to report: a step that is off, a stage that is pending."""
    INFO = "info"
    """Busy: a download, a check that is running."""
    SUCCESS = "success"
    """Done, and right."""
    WARNING = "warning"
    """Something that needs a look before the run is right."""
    CAUTION = "caution"
    """Anonymised text sent within the EU."""
    ERROR = "error"
    """Something failed."""


#: The colour of each tone.
TONE_COLOURS: dict[Tone, str] = {
    Tone.MUTED: MUTED,
    Tone.INFO: INFO,
    Tone.SUCCESS: SUCCESS,
    Tone.WARNING: WARNING,
    Tone.CAUTION: CAUTION,
    Tone.ERROR: ERROR,
}


class ToneUse(StrEnum):
    """How a role takes its tone."""

    NONE = "none"
    """One look, whatever the caller says."""
    TEXT = "text"
    """The tone colours the words."""
    FILL = "fill"
    """The tone fills the shape; the words are :data:`DISC_TEXT`."""


class Role(StrEnum):
    """What a widget is, so the stylesheet can say how it looks."""

    NOTE = "note"
    """A note under a choice: muted and small."""
    LINE = "line"
    """A line of text that is not small: a caption, a state, a sentence about a failure."""
    SMALL = "small"
    """The text below a widget, whatever colour the text itself carries."""
    SYMBOL = "symbol"
    """A ✓ ✗ ▶ ⚠ beside a word, in the tone it is given."""
    HEADING = "heading"
    """A step's name, the Setup heading, a box's title."""
    TITLE = "title"
    """A page's title."""
    TABS = "tabs"
    """The main window's tab bar."""
    PRIMARY = "primary"
    """The button that starts the thing: Run, Proofread this document."""
    OUTLINED = "outlined"
    """A small button beside a row: outlined, not filled."""
    LINK = "link"
    """A word that stands where a button would: no frame, underlined, the colour of a link."""
    INFO_DISC = "info-disc"
    """A round badge that carries an explanation, in the tone it is given."""
    BANNER = "banner"
    """A box that is set apart from the page: the update offer, a caution."""
    BANNER_NOTE = "banner-note"
    """A banner that carries a paragraph: dark amber, with room around the words."""
    DISCLOSURE = "disclosure"
    """A toggle that opens a section: no border, bold, left-aligned."""
    PLAIN = "plain"
    """A scroll area that shows the page through it."""
    SIDEBAR = "sidebar"
    """A list that chooses a page."""
    SEPARATOR = "separator"
    """A thin line between two steps."""


@dataclass(frozen=True)
class RoleRule:
    """How one role looks, and on what it may be set."""

    widgets: tuple[type[QWidget], ...]
    """The classes the role may be set on; each is a selector of the rule."""
    look: str = ""
    """QSS declarations, without font size and weight."""
    step: float | None = None
    """Points above or below the platform's font; ``None`` keeps the inherited size."""
    bold: bool | None = None
    """``None`` keeps the inherited weight."""
    tone: ToneUse = ToneUse.NONE
    default_tone: Tone | None = None
    """The tone when the caller names none; ``None`` with a tone use makes one required."""
    parts: Mapping[str, str] = field(default_factory=dict)
    """Further rules by selector suffix: ``":hover"``, ``"::item:selected"``,
    ``" > QWidget > QWidget"``."""
    circle: bool = False
    """A circle one line of the role's font high: its size and radius follow the font."""


#: The edge of a disc, in pixels: transparent until the pointer is on it, so the glyph never moves.
_DISC_EDGE = 1

#: Every role, with the widgets it may be set on and how it looks.
RULES: dict[Role, RoleRule] = {
    # Words
    Role.NOTE: RoleRule((QLabel,), step=-1, tone=ToneUse.TEXT, default_tone=Tone.MUTED),
    Role.LINE: RoleRule((QLabel, QPlainTextEdit), tone=ToneUse.TEXT, default_tone=Tone.MUTED),
    Role.SMALL: RoleRule((QLabel,), step=-1, bold=False),
    Role.SYMBOL: RoleRule((QLabel,), step=3, bold=True, tone=ToneUse.TEXT),
    Role.HEADING: RoleRule((QLabel,), f"color: {TEXT_HEADING};", step=1, bold=True),
    Role.TITLE: RoleRule((QLabel,), step=4, bold=True),
    Role.TABS: RoleRule((QTabBar,), step=4),
    # Shapes
    Role.PRIMARY: RoleRule(
        (QPushButton,),
        f"background: {BUTTON_FILL}; color: {BUTTON_TEXT}; padding: 6px 12px; border-radius: 4px;",
        bold=True,
        parts={
            ":hover": f"background: {BUTTON_HOVER};",
            ":disabled": f"background: {BUTTON_DISABLED};",
        },
    ),
    Role.OUTLINED: RoleRule(
        (QPushButton,),
        f"border: 1px solid {OUTLINE_BORDER}; border-radius: 4px; padding: 2px 6px; margin: 2px;",
        parts={
            ":hover": f"border-color: {OUTLINE_BORDER_HOVER}; background: {OUTLINE_HOVER_FILL};"
        },
    ),
    Role.LINK: RoleRule(
        (QToolButton, QPushButton),
        f"border: none; background: transparent; color: {INFO}; padding: 4px 2px;"
        " text-decoration: underline;",
    ),
    Role.INFO_DISC: RoleRule(
        (QLabel, QPushButton),
        f"border: {_DISC_EDGE}px solid transparent; padding: 0px; color: {DISC_TEXT};",
        step=-1,
        bold=True,
        tone=ToneUse.FILL,
        default_tone=Tone.INFO,
        parts={":hover": f"border-color: {TEXT};"},
        circle=True,
    ),
    Role.BANNER: RoleRule((QFrame,), f"background: {BANNER}; border-radius: 4px; padding: 2px;"),
    Role.BANNER_NOTE: RoleRule(
        (QLabel,), f"background: {BANNER}; border-radius: 4px; padding: 6px;"
    ),
    Role.DISCLOSURE: RoleRule(
        (QToolButton, QPushButton), "border: none; text-align: left; padding: 4px 2px;", bold=True
    ),
    Role.PLAIN: RoleRule(
        (QScrollArea,),
        "background: transparent; border: none;",
        parts={" > QWidget > QWidget": "background: transparent;"},
    ),
    Role.SIDEBAR: RoleRule(
        (QListWidget,),
        "padding: 8px 6px; outline: 0;",
        step=1,
        bold=False,
        parts={
            "::item": "padding: 9px 12px; border-radius: 6px;",
            "::item:selected": "background: palette(highlight); color: palette(highlighted-text);",
        },
    ),
    Role.SEPARATOR: RoleRule((QFrame,), f"color: {SEPARATOR};"),
}

_FONTS: dict[tuple[Role, float], QFont] = {}


def font_size(role: Role) -> float:
    """Return the size in points that *role* is drawn at."""
    step = RULES[role].step
    return base_point_size() + (0.0 if step is None else step)


def font(role: Role) -> QFont:
    """Return the font of *role*: a painted mark or a table cell uses this.

    The caller gets a copy, so a widget that changes the weight of its own font cannot change
    what the next widget of the same role is drawn with.
    """
    key = (role, base_point_size())
    drawn = _FONTS.get(key)
    if drawn is None:
        rule = RULES[role]
        drawn = QFont()
        drawn.setPointSizeF(font_size(role))
        if rule.bold is not None:
            drawn.setBold(rule.bold)
        _FONTS[key] = drawn
    return QFont(drawn)


# ── Widget roles ──────────────────────────────────────────────────────────────

ROLE_PROPERTY = "role"
TONE_PROPERTY = "tone"


def _selector(role: Role, rule: RoleRule, *, tone: Tone | None = None, part: str = "") -> str:
    """Return the selector of *role*: one per widget class the rule allows."""
    attributes = f'[{ROLE_PROPERTY}="{role}"]'
    if tone is not None:
        attributes += f'[{TONE_PROPERTY}="{tone}"]'
    return ",\n".join(f"{widget.__name__}{attributes}{part}" for widget in rule.widgets)


def _font_css(rule: RoleRule) -> str:
    """Return the declarations that set *rule*'s size and weight."""
    css = ""
    if rule.step is not None:
        css += f" font-size: {base_point_size() + rule.step}pt;"
    if rule.bold is not None:
        css += f" font-weight: {'bold' if rule.bold else 'normal'};"
    return css


def _shape_css(role: Role, rule: RoleRule) -> str:
    """Return the size and radius of a round role: its font's line height, edge included.

    QSS draws a square where the radius is more than half the side, so both come from the font.
    """
    if not rule.circle:
        return ""
    inner = QFontMetrics(font(role)).height()
    radius = (inner + 2 * _DISC_EDGE) // 2
    return (
        f" min-width: {inner}px; max-width: {inner}px;"
        f" min-height: {inner}px; max-height: {inner}px; border-radius: {radius}px;"
    )


def _block(role: Role, rule: RoleRule) -> str:
    """Return the rules of one role: its own, its parts, and one per tone it takes."""
    css = [f"{_selector(role, rule)} {{ {rule.look}{_font_css(rule)}{_shape_css(role, rule)} }}"]
    css += [
        f"{_selector(role, rule, part=part)} {{ {declarations} }}"
        for part, declarations in rule.parts.items()
    ]
    if rule.tone is not ToneUse.NONE:
        declaration = "color" if rule.tone is ToneUse.TEXT else "background"
        css += [
            f"{_selector(role, rule, tone=tone)} {{ {declaration}: {colour}; }}"
            for tone, colour in TONE_COLOURS.items()
        ]
    return "\n".join(css)


#: Rules for every widget of a kind, whatever its role.  Fusion draws a combo box's list like a
#: menu, with a column for a tick and one for an icon before the words: a list as narrow as a
#: two-letter box (the level) would have no room left for them.
_GROUND = "QComboBox QAbstractItemView { min-width: 5em; }"


def stylesheet() -> str:
    """Return the QSS of every role and of the ground, appended to qdarkstyle's."""
    return "\n".join([_GROUND, *(_block(role, rule) for role, rule in RULES.items())])


def set_role(widget: QWidget, role: Role, tone: Tone | None = None) -> None:
    """Give *widget* the look of *role*, in *tone* where the role takes one.

    The stylesheet is re-applied to the widget, so a label that turns from a note into a warning
    is drawn in the new colour at once.  A widget the role is not drawn on, or a tone the role
    cannot report, is a mistake in the call: the widget is built with its role once, so this
    fails where the page is built instead of drawing nothing.
    """
    rule = RULES[role]
    if not isinstance(widget, rule.widgets):
        allowed = " or ".join(cls.__name__ for cls in rule.widgets)
        raise TypeError(f"role {role} is drawn on a {allowed}, not a {type(widget).__name__}")
    tone = rule.default_tone if tone is None else tone
    if rule.tone is ToneUse.NONE and tone is not None:
        raise ValueError(f"role {role} has one look and takes no tone")
    if rule.tone is not ToneUse.NONE and tone is None:
        raise ValueError(f"role {role} takes a tone")
    widget.setProperty(ROLE_PROPERTY, str(role))
    widget.setProperty(TONE_PROPERTY, str(tone) if tone is not None else "")
    style = widget.style()
    style.unpolish(widget)
    style.polish(widget)
    widget.update()


def set_bold(widget: QWidget, bold: bool = True) -> None:
    """Draw *widget*'s words in bold, or not.

    A role whose rule sets a weight (:attr:`RoleRule.bold`) keeps it: the stylesheet outranks the
    widget's font.  Use it on a role that leaves the weight alone, such as ``LINE``.
    """
    drawn = widget.font()
    drawn.setBold(bold)
    widget.setFont(drawn)


def apply_theme(app: QApplication) -> None:
    """Set qdarkstyle and every role on *app*: the one place a stylesheet is set on the app."""
    app.setStyleSheet(qdarkstyle.load_stylesheet(qt_api="pyside6") + stylesheet())
