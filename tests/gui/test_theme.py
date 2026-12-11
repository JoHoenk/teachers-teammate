"""GUI tests for the theme: the palette of the Check tab and the roles every widget names."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from PySide6.QtCore import QPoint
from PySide6.QtGui import QColor, QFontMetrics, QImage
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QStyle,
    QStyleOptionButton,
    QToolButton,
    QWidget,
)

from teachers_teammate.application.documents import ItemKind
from teachers_teammate.gui import _theme
from teachers_teammate.texts import main_window as win

from ._wcag import contrast


def _hue_distance(first: int, second: int) -> int:
    """How far apart two hues are on the colour wheel, in degrees, the short way round."""
    step = abs(first - second) % 360
    return min(step, 360 - step)


@pytest.mark.gui
def test_the_four_accents_are_four_colours_that_read_on_the_page() -> None:
    """
    Given  the accents the four kinds of mark are drawn in
    When   they are compared with each other and with the page
    Then   no two are the same, so a colour names one kind of thing, and each reads on the page
    """
    accents = set(_theme.MARK_ACCENTS.values())

    assert len(accents) == 4
    for colour in accents:
        assert contrast(QColor(colour), QColor(_theme.BACKGROUND)) >= 3


@pytest.mark.gui
def test_no_chip_colour_is_a_mark_colour_or_an_accent() -> None:
    """
    Given  the grey of the badges and chips
    When   it is compared with the marks in the text and with their accents
    Then   it is neither and looks unlike the grey of a taken-out mark, so grey never means a
           kind of change
    """
    marks = {colour for pair in _theme.MARK_COLOURS.values() for colour in pair}
    accents = set(_theme.MARK_ACCENTS.values())
    chips = {_theme.CHIP_BACKGROUND, _theme.CHIP_TEXT}

    assert not chips & marks
    assert not chips & accents
    taken_out = QColor(_theme.MARK_COLOURS[ItemKind.TAKEN_OUT][0])
    assert contrast(QColor(_theme.CHIP_BACKGROUND), taken_out) >= 1.3


@pytest.mark.gui
def test_the_student_and_the_model_are_struck_in_different_colours() -> None:
    """
    Given  the two kinds of crossed-out words, the student's and the model's
    When   their colours are compared
    Then   a cool grey stands against a warm red, so the strikes are told apart by hue and not
           by brightness alone
    """
    student = QColor(_theme.MUTED)
    model = QColor(_theme.ERROR)

    assert student != model
    assert _hue_distance(student.hue(), model.hue()) >= 60


@pytest.mark.gui
def test_every_word_the_theme_writes_outside_a_tone_reads_on_the_window() -> None:
    """
    Given  the colours the theme writes words in that are no tone: a stored ✓, an insertion, a
           stage, the text and the headings (the tones are measured over the role table)
    When   each is measured against the window behind it
    Then   every one reaches 4.5:1, the contrast a small text needs to be read at a glance
    """
    words = {
        "stored": _theme.SUCCESS_STORED,
        "insert": _theme.INSERT,
        "ocr stage": _theme.STAGE_OCR,
        "proofreading stage": _theme.STAGE_PROOFREADING,
        "evaluation stage": _theme.STAGE_EVALUATION,
        "text": _theme.TEXT,
        "heading": _theme.TEXT_HEADING,
    }

    faint = {
        name: round(contrast(QColor(colour), QColor(_theme.BACKGROUND)), 2)
        for name, colour in words.items()
        if contrast(QColor(colour), QColor(_theme.BACKGROUND)) < 4.5
    }

    assert not faint


@pytest.mark.gui
def test_every_word_on_a_fill_reads_on_it() -> None:
    """
    Given  the fills that carry a word: a button, a disc, a banner, a results row, a mark
    When   each word is measured against its fill
    Then   every pair reaches 4.5:1, so a label on a colour is never guessed at
    """
    fills = {
        "primary button": (_theme.BUTTON_TEXT, _theme.BUTTON_FILL),
        "primary button, hovered": (_theme.BUTTON_TEXT, _theme.BUTTON_HOVER),
        "info disc": (_theme.DISC_TEXT, _theme.INFO),
        "warning disc": (_theme.DISC_TEXT, _theme.WARNING),
        "error disc": (_theme.DISC_TEXT, _theme.ERROR),
        "outlined button, hovered": (_theme.TEXT, _theme.OUTLINE_HOVER_FILL),
        "highlight": (_theme.HIGHLIGHT_TEXT, _theme.HIGHLIGHT),
        "banner": (_theme.TEXT, _theme.BANNER),
        "banner link": (_theme.BANNER_LINK, _theme.BANNER),
        "saved row": (_theme.TEXT, _theme.ROW_SAVED),
        "error row": (_theme.TEXT, _theme.ROW_ERROR),
        "neutral row": (_theme.TEXT, _theme.ROW_NEUTRAL),
        "chip": (_theme.CHIP_TEXT, _theme.CHIP_BACKGROUND),
    }
    fills.update({f"mark {kind}": pair for kind, pair in _theme.MARK_COLOURS.items()})

    faint = {
        name: round(contrast(QColor(word), QColor(fill)), 2)
        for name, (word, fill) in fills.items()
        if contrast(QColor(word), QColor(fill)) < 4.5
    }

    assert not faint


@pytest.mark.gui
def test_every_role_is_a_rule_and_draws_a_selector(qapp) -> None:
    """
    Given  the roles a widget can name, and the rules the theme holds
    When   the table is compared with the enum, and each role with the app's stylesheet
    Then   the two name the same roles and each role's attribute selector is drawn, so naming a
           role always draws something
    """
    sheet = _theme.stylesheet()

    assert set(_theme.RULES) == set(_theme.Role)
    missing = [role for role in _theme.Role if f'{_theme.ROLE_PROPERTY}="{role}"' not in sheet]

    assert not missing


@pytest.mark.gui
def test_every_toned_role_reads_in_every_tone() -> None:
    """
    Given  the role table, and the colour of each tone a toned role can take
    When   each word role is measured against the window, and the words of each filled role
           against its fill
    Then   every pair reaches 4.5:1, so no tone a role accepts is a colour nobody can read
    """
    window = QColor(_theme.BACKGROUND)
    faint: list[str] = []

    for role, rule in _theme.RULES.items():
        for tone, colour in _theme.TONE_COLOURS.items():
            if rule.tone is _theme.ToneUse.TEXT:
                word, fill = QColor(colour), window
            elif rule.tone is _theme.ToneUse.FILL:
                word, fill = QColor(_theme.DISC_TEXT), QColor(colour)
            else:
                continue
            if contrast(word, fill) < 4.5:
                faint.append(f"{role} in {tone}")

    assert not faint


@pytest.mark.gui
def test_a_line_on_a_read_only_box_is_drawn_in_the_muted_colour(qtbot, dark_theme) -> None:
    """
    Given  the read-only box that shows the prompts a step sends
    When   it is given the line role
    Then   its words are drawn muted, so a caption on a text box keeps its grey
    """
    view = QPlainTextEdit()
    qtbot.addWidget(view)
    _theme.set_role(view, _theme.Role.LINE)

    assert view.palette().color(view.foregroundRole()) == QColor(_theme.MUTED)


@pytest.mark.gui
def test_the_list_of_a_narrow_combo_box_has_room_for_its_words(qtbot, dark_theme) -> None:
    """
    Given  a combo box as narrow as the level's, holding A1 to C2
    When   its list opens
    Then   the list is wider than the box by at least a line's height: the list leaves a column
           for a tick and one for an icon before the words, and a list as narrow as the box left
           none for them
    """
    combo = QComboBox()
    qtbot.addWidget(combo)
    combo.addItems(["A1", "A2", "B1", "B2", "C1", "C2"])
    combo.setFixedWidth(40)
    combo.show()

    combo.showPopup()

    assert combo.view().width() >= combo.width() + QFontMetrics(combo.font()).height()
    combo.hidePopup()


@pytest.mark.gui
def test_a_heading_inside_another_role_keeps_its_size(qtbot, dark_theme) -> None:
    """
    Given  a heading inside a label that carries the small role
    When   both are polished on the theme the app runs with
    Then   the heading is drawn at the heading's size, so no rule of the widget around it
           outranks the role it names
    """
    around = QLabel("around")
    qtbot.addWidget(around)
    _theme.set_role(around, _theme.Role.SMALL)
    heading = QLabel("Heading", around)
    _theme.set_role(heading, _theme.Role.HEADING)
    around.show()

    assert heading.font().pointSizeF() == _theme.font_size(_theme.Role.HEADING)


@pytest.mark.gui
def test_set_role_refuses_a_widget_or_a_tone_the_rule_does_not_allow(qtbot) -> None:
    """
    Given  a label and the role table
    When   a role is set on a widget it is not drawn on, a tone is given to a role that has one
           look, and a role that takes a tone is given none
    Then   each call is refused, so a look cannot silently draw nothing
    """
    label = QLabel("x")
    qtbot.addWidget(label)

    with pytest.raises(TypeError, match="is drawn on a QLabel"):
        _theme.set_role(QPlainTextEdit(), _theme.Role.NOTE)
    with pytest.raises(ValueError, match="has one look and takes no tone"):
        _theme.set_role(label, _theme.Role.HEADING, _theme.Tone.WARNING)
    with pytest.raises(ValueError, match="takes a tone"):
        _theme.set_role(label, _theme.Role.SYMBOL)


@pytest.mark.gui
def test_a_note_that_turns_into_a_warning_redraws(qtbot, dark_theme) -> None:
    """
    Given  a label that is a muted note, on the theme the app runs with
    When   the same label is given the warning tone
    Then   its palette carries the warning colour, so the change is drawn at once
    """
    label = QLabel("Battery")
    qtbot.addWidget(label)
    _theme.set_role(label, _theme.Role.NOTE)
    assert label.palette().color(label.foregroundRole()) == QColor(_theme.MUTED)

    _theme.set_role(label, _theme.Role.NOTE, _theme.Tone.WARNING)

    assert label.palette().color(label.foregroundRole()) == QColor(_theme.WARNING)


@pytest.mark.gui
def test_the_font_of_a_role_is_a_copy_its_caller_may_change() -> None:
    """
    Given  the font a table cell asks the theme for
    When   the caller makes it bold
    Then   the next cell of the same role still gets the theme's weight, not the caller's
    """
    drawn = _theme.font(_theme.Role.SMALL)

    drawn.setBold(True)

    assert not _theme.font(_theme.Role.SMALL).bold()


def _longest_run_of(image: QImage, colour: QColor, row: int, *, tolerance: int = 40) -> int:
    """The longest stretch of *row* drawn in (or near) *colour*."""
    wanted = (colour.red(), colour.green(), colour.blue())
    longest = run = 0
    for column in range(image.width()):
        pixel = QColor(image.pixel(column, row))
        found = (pixel.red(), pixel.green(), pixel.blue())
        near = all(
            abs(value - want) <= tolerance for value, want in zip(found, wanted, strict=True)
        )
        run = run + 1 if near else 0
        longest = max(longest, run)
    return longest


@pytest.mark.gui
def test_the_word_that_stands_for_a_button_is_underlined(qtbot, dark_theme) -> None:
    """
    Given  the *read badly* button, which stands where a link would
    When   it is drawn on the theme the app runs with
    Then   a line of its colour runs under the words, so it reads as a button without relying on
           colour alone
    """
    button = QToolButton()
    qtbot.addWidget(button)
    button.setText("Read badly? Change how pages are read…")
    button.setAutoRaise(True)
    _theme.set_role(button, _theme.Role.LINK)
    button.resize(button.fontMetrics().horizontalAdvance(button.text()) + 20, 28)
    button.show()

    image = button.grab().toImage()
    link = QColor(_theme.INFO)
    underline = max(_longest_run_of(image, link, row) for row in range(image.height()))

    assert underline >= button.fontMetrics().horizontalAdvance(button.text()) * 0.8


@pytest.fixture(params=[9.0, 11.0, 13.0], ids=["windows", "linux", "macos"])
def platform_font(request, qapp) -> Iterator[float]:
    """Give the app the default font size of one platform, with the theme built for it."""
    before_font = QApplication.font()
    before_sheet = qapp.styleSheet()
    sized = QApplication.font()
    sized.setPointSizeF(request.param)
    QApplication.setFont(sized)
    _theme.apply_theme(qapp)
    yield request.param
    QApplication.setFont(before_font)
    qapp.setStyleSheet(before_sheet)


def _contents(button: QPushButton, *, hovered: bool) -> tuple[int, int]:
    """The room the style leaves for *button*'s glyph, with the pointer on it or not."""
    option = QStyleOptionButton()
    button.initStyleOption(option)
    if hovered:
        option.state |= QStyle.StateFlag.State_MouseOver
    room = button.style().subElementRect(QStyle.SubElement.SE_PushButtonContents, option, button)
    return room.width(), room.height()


@pytest.mark.gui
def test_a_disc_holds_its_glyph_whole_on_every_platform(qtbot, platform_font) -> None:
    """
    Given  the ⓘ disc of a results row, on the default font of Windows, Linux and macOS
    When   it is drawn, with the pointer off it and on it
    Then   the room inside it is as wide and as tall as the glyph both times, so the glyph is
           never cut and does not move when the edge appears
    """
    holder = QWidget()
    qtbot.addWidget(holder)
    disc = QPushButton(win.INFO_MARK, holder)
    _theme.set_role(disc, _theme.Role.INFO_DISC, tone=_theme.Tone.ERROR)
    holder.show()
    metrics = QFontMetrics(disc.font())

    still = _contents(disc, hovered=False)
    hovered = _contents(disc, hovered=True)

    assert still == hovered
    assert still[0] >= metrics.horizontalAdvance(win.INFO_MARK)
    assert still[1] >= metrics.height()


@pytest.mark.gui
def test_a_disc_is_round_on_every_platform(qtbot, platform_font) -> None:
    """
    Given  a disc on the default font of Windows, Linux and macOS
    When   it is drawn in its parent
    Then   its corner shows the window and its sides its fill, so it is a circle and not a
           rounded square whatever size the font makes it
    """
    holder = QWidget()
    qtbot.addWidget(holder)
    holder.resize(80, 80)
    # No glyph: its size comes from the font all the same, and the glyph fills the room inside,
    # so its edge would cover the pixels that tell the fill.
    disc = QPushButton("", holder)
    disc.move(10, 10)
    _theme.set_role(disc, _theme.Role.INFO_DISC, tone=_theme.Tone.ERROR)
    holder.show()
    side = disc.width()
    image = holder.grab().toImage()

    def pixel(x: int, y: int) -> QColor:
        return QColor(image.pixel(QPoint(10 + x, 10 + y)))

    assert disc.width() == disc.height()
    assert pixel(1, 1) != QColor(_theme.ERROR)
    assert pixel(2, side // 2) == QColor(_theme.ERROR)
