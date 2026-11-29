"""The marks and character formats of the Check tab.

How one item is drawn — its background, its text colour, its accent and its underline — and the
two marks that say what a row is: its bullet and its word's colour.  The colours themselves live
in ``gui/_theme.py``, so a mark means the same in the text, in the list and in the card, and the
app's one palette says what each of them is.

The rule the tab follows: colour says what happened to the text, a word says the category.

* ``CORRECTION`` and ``UNEXPLAINED`` are green, ``CHANGED`` and ``OWN`` blue, ``UNCLEAR`` and
  ``LEFT_OUT`` amber, ``TAKEN_OUT`` grey, each with an accent (:data:`_theme.MARK_ACCENTS`) drawn
  as the mark's underline, as the bar at the left of its row and as its swatch in the legend.
* Paler means one thing: a spelling or punctuation change.
* A badge or a chip is neutral grey and carries the name: the category, or what kind of thing an
  item is where it has no category.
"""

from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtGui import QColor, QPalette, QTextCharFormat

from ...application.check_items import CheckItem, ItemKind, counts_for_looked_at
from .. import _theme

#: The bullet in front of a row the teacher has not looked at yet.
TODO_DOT = "\u2022"

#: The underline of a mark: the kinds that are not a plain change say so with its style.
_UNDERLINE = {
    ItemKind.UNCLEAR: QTextCharFormat.UnderlineStyle.DotLine,
    ItemKind.LEFT_OUT: QTextCharFormat.UnderlineStyle.DotLine,
    ItemKind.TAKEN_OUT: QTextCharFormat.UnderlineStyle.DashUnderline,
}

#: The underline of every other mark: a plain line, so the mark reads without its colour.
_SOLID = QTextCharFormat.UnderlineStyle.SingleUnderline


@dataclass(frozen=True)
class MarkLook:
    """How one item is drawn: its background, its text colour, its accent and its underline."""

    background: str
    text: str
    accent: str
    underline: QTextCharFormat.UnderlineStyle | None = None

    def format(self, *, chosen: bool = False) -> QTextCharFormat:
        """Return the character format of a mark with this look; *chosen* draws it stronger."""
        fmt = QTextCharFormat()
        if chosen:
            fmt.setBackground(QColor(_theme.HIGHLIGHT))
            fmt.setForeground(QColor(_theme.HIGHLIGHT_TEXT))
            return fmt
        fmt.setBackground(QColor(self.background))
        fmt.setForeground(QColor(self.text))
        if self.underline is not None:
            fmt.setUnderlineStyle(self.underline)
            fmt.setUnderlineColor(QColor(self.accent))
        return fmt


def todo_mark(item: CheckItem, *, looked_at: bool) -> str:
    """The bullet in front of a row: one the teacher has not looked at yet and has to.

    A row that does not count for looked-at — a change of the teacher's own — has no bullet, and
    a row already looked at has none either; the row's colour says it was looked at.
    """
    return TODO_DOT if counts_for_looked_at(item) and not looked_at else ""


def row_text(palette: QPalette, *, looked_at: bool, selected: bool) -> QColor:
    """Return the colour a row's bullet and words are drawn in.

    A selected row takes the theme's selection text, a looked-at one the theme's grey for text
    that is there but not the point, and every other row the ordinary text colour.  Nothing is
    faded: a colour drawn at an alpha was unreadable on the list's dark background.
    """
    if selected:
        return palette.color(QPalette.ColorRole.HighlightedText)
    if looked_at:
        return palette.color(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text)
    return palette.color(QPalette.ColorRole.Text)


def look(item: CheckItem) -> MarkLook:
    """Return how *item* is drawn in the text and in the card's context line.

    A kept correction is green, the teacher's own change blue, an unclear or not proofread
    passage amber and a taken-out correction grey.  A spelling or punctuation change is drawn
    weaker, background and underline alike, because it is a small thing to look at.  Every mark
    is underlined in its kind's accent, so it reads without its colour.
    """
    background, text = _theme.MARK_COLOURS[item.kind]
    accent = _theme.MARK_ACCENTS[item.kind]
    if item.is_minor:
        background = _theme.pale(background)
        accent = _theme.pale(accent)
    return MarkLook(background, text, accent, _UNDERLINE.get(item.kind, _SOLID))
