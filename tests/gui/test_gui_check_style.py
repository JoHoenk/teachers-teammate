"""GUI tests for the marks' colours and icons: one look per item, every kind covered."""

from __future__ import annotations

import pytest
from PySide6.QtGui import QColor

from teachers_teammate.application.check_items import CheckItem, ItemKind
from teachers_teammate.domain.proofreading.review import CHANGE_CATEGORIES
from teachers_teammate.gui import _theme
from teachers_teammate.gui.check import _style

from ._wcag import contrast, luminance


def _item(kind: ItemKind, *, category: str = "", minor: bool = False) -> CheckItem:
    """Return an item of *kind*, with the category and the minor flag the look reads."""
    return CheckItem(
        key="edit:1",
        kind=kind,
        number=1,
        before="bunte",
        after="braune",
        category=category,
        explanation="Farbe.",
        optional=False,
        needed=None,
        raw_span=(4, 9),
        corrected_spans=((4, 10),),
        is_minor=minor,
    )


@pytest.mark.gui
@pytest.mark.parametrize("kind", list(ItemKind), ids=lambda kind: kind.value)
def test_every_kind_has_a_look_whose_text_reads(kind: ItemKind) -> None:
    """
    Given  a kind of item the list can show
    When   its look is asked for
    Then   it has a background, a text colour and an accent, and the text reads on its background
    """
    look = _style.look(_item(kind, category="grammar"))

    assert QColor(look.background).isValid()
    assert QColor(look.text).isValid()
    assert QColor(look.accent).isValid()
    assert contrast(QColor(look.text), QColor(look.background)) >= 4.5


@pytest.mark.gui
def test_the_four_kinds_of_mark_have_four_backgrounds() -> None:
    """
    Given  a kept correction, the teacher's own change, an unclear passage and a taken-out one
    When   their looks are compared
    Then   each has a background of its own, so a colour names one kind of thing
    """
    kinds = (ItemKind.CORRECTION, ItemKind.OWN, ItemKind.UNCLEAR, ItemKind.TAKEN_OUT)

    backgrounds = [_style.look(_item(kind)).background for kind in kinds]

    assert len(set(backgrounds)) == len(backgrounds)


@pytest.mark.gui
def test_a_mark_is_a_dark_tint_that_stands_off_the_text() -> None:
    """
    Given  a kept correction on the theme the app runs with
    When   its look is made
    Then   the background is darker than the text and lighter than the page, so the mark reads
    """
    look = _style.look(_item(ItemKind.CORRECTION, category="grammar"))
    background = QColor(look.background)

    assert luminance(background) < luminance(QColor(look.text))
    assert contrast(background, QColor(_theme.BACKGROUND)) > 1.2


@pytest.mark.gui
@pytest.mark.parametrize("kind", list(ItemKind), ids=lambda kind: kind.value)
def test_a_marks_underline_is_the_accent_of_its_kind(kind: ItemKind) -> None:
    """
    Given  a mark of any kind
    When   its character format is made
    Then   the underline is drawn in the accent of that kind, not in its text colour
    """
    mark = _style.look(_item(kind)).format()

    assert mark.underlineColor() == QColor(_theme.MARK_ACCENTS[kind])


@pytest.mark.gui
def test_the_chosen_mark_has_the_one_bright_background() -> None:
    """
    Given  every kind of item, and the same item chosen in the list
    When   both marks are made
    Then   the chosen one has the bright background no other kind has, with dark text on it
    """
    chosen = _style.look(_item(ItemKind.CORRECTION, category="grammar")).format(chosen=True)

    assert chosen.background().color() == QColor(_theme.HIGHLIGHT)
    assert chosen.foreground().color() == QColor(_theme.HIGHLIGHT_TEXT)
    for kind in ItemKind:
        plain = _style.look(_item(kind, category="grammar")).format()
        assert plain.background().color() != chosen.background().color()


@pytest.mark.gui
def test_a_minor_mark_is_weaker_than_the_change_it_belongs_to() -> None:
    """
    Given  a punctuation change and the same change marked as minor
    When   both looks are made
    Then   the minor one keeps the hue, its background and its underline drawn closer to the page
    """
    plain = _style.look(_item(ItemKind.CORRECTION, category="punctuation"))
    minor = _style.look(_item(ItemKind.CORRECTION, category="punctuation", minor=True))

    assert minor.background != plain.background
    assert minor.accent == _theme.pale(plain.accent)
    assert minor.text == plain.text
    assert contrast(QColor(minor.background), QColor(_theme.BACKGROUND)) < contrast(
        QColor(plain.background), QColor(_theme.BACKGROUND)
    )


@pytest.mark.gui
def test_every_mark_is_underlined() -> None:
    """
    Given  every kind of item
    When   its look is made
    Then   it is underlined, so a mark reads without its colour
    """
    for kind in ItemKind:
        assert _style.look(_item(kind)).underline is not None
