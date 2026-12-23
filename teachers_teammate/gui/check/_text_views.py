"""The three texts of the Check tab: what was read, with corrections, and the final text.

A view shows one stored text and marks what the review did to it.  The marks are overlays
(:class:`QTextEdit.ExtraSelection`), never document formatting, so the text a view stores is the
same with and without them and typing can never write a mark into a text.  Positions come from
:class:`~.plain_map.PlainMap`, never from arithmetic on the widget's text.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import cast

from PySide6.QtCore import QEvent, QObject, QPoint, Qt, Signal
from PySide6.QtGui import (
    QAction,
    QColor,
    QContextMenuEvent,
    QFont,
    QHelpEvent,
    QKeySequence,
    QMouseEvent,
    QTextCharFormat,
    QTextCursor,
    QTextDocument,
    QWheelEvent,
)
from PySide6.QtWidgets import QMenu, QTextEdit, QToolTip, QWidget

from ...application.documents import CheckDocument, CheckItem, ItemKind, SentView
from ...domain.anonymization import surface_pattern
from ...domain.document_edits import split_at_gaps
from ...domain.formatted_text import FormattedDocument, Style, TextFormat
from ...domain.markdown_render import render
from ...domain.proofreading.quotes import map_forward
from ...domain.proofreading.text_edits import TextEdit
from ...domain.text import Text
from ...texts import check as check_text
from ...texts import review as txt
from .. import _theme
from .._formatted_text import (
    FormattedTextEdit,
    _toggle,
    chip_placeholders,
    document_from_qt,
    foreground_of,
    render_html,
    style_of,
)
from .._timers import single_shot
from . import _style
from ._masking import Masking
from ._plain_map import PlainMap

#: Pause after the last keystroke before an edit is converted back and stored.
EDIT_COMMIT_DELAY_MS = 400

#: Text size of the views, in points, and the range Ctrl+wheel moves it in.
TEXT_POINT_SIZE = 11
MIN_POINT_SIZE = 8
MAX_POINT_SIZE = 24

#: The formatting an editable view offers, with the key that applies it and its menu label.
_FORMATTING: tuple[tuple[str, str, str], ...] = (
    ("Ctrl+B", "bold", check_text.FORMAT_BOLD),
    ("Ctrl+I", "italic", check_text.FORMAT_ITALIC),
    ("Ctrl+U", "underline", check_text.FORMAT_UNDERLINE),
    ("Ctrl+Shift+X", "strike", check_text.FORMAT_STRIKE),
    ("Ctrl+Shift+=", "insert", check_text.FORMAT_INSERT),
)


@dataclass(frozen=True)
class Mark:
    """One stretch of the corrected text a mark is drawn on."""

    key: str
    """The item the mark belongs to."""
    start: int
    end: int
    """The span in the plain text of the corrected text (masked when names are hidden)."""
    kind: ItemKind
    look: _style.MarkLook
    """How the item is drawn: the same look the list's badge and the card's chip use."""
    tip: str = ""
    """What hovering the mark says: its words, its category and the first line of the why."""


def marks_of(doc: CheckDocument, masking: Masking) -> tuple[Mark, ...]:
    """Return the marks of *doc*, in the text the views show.

    One mark per corrected span of an item.  A correction that was taken out has no span in the
    corrected text any more, and an unclear passage never had one, so their words are found where
    the span of the student's text landed.
    """
    hunks = tuple(change.hunk for change in doc.aligned.changes) if doc.aligned else ()
    marks: list[Mark] = []
    for item in doc.items:
        spans = item.corrected_spans
        if (
            not spans
            and hunks
            and item.kind in (ItemKind.TAKEN_OUT, ItemKind.UNCLEAR, ItemKind.LEFT_OUT)
        ):
            spans = (map_forward(item.raw_span, hunks),)
        for start, end in spans:
            carried = masking.carry((start, end), doc.corrected_plain)
            marks.append(
                Mark(
                    item.key,
                    carried[0],
                    carried[1],
                    item.kind,
                    _style.look(item),
                    _mark_tip(item, masking),
                )
            )
    return tuple(marks)


def _mark_tip(item: CheckItem, masking: Masking) -> str:
    """Return what hovering the mark of *item* says: its words, its category, and why.

    The first line of the explanation only: the card is where the whole of it is read.  A passage
    the AI did not proofread is explained by the wording of the app, not by the run that stored it.
    """
    if item.kind is ItemKind.LEFT_OUT:
        return f"{masking.mask(item.before)}\n{txt.NOT_PROOFREAD_WHY}"
    before = masking.mask(item.before)
    after = masking.mask(item.after)
    lines = [f"{before} \u2192 {after}" if before and after else before or after]
    if item.category:
        lines.append(txt.category_label(item.category))
    why = masking.mask(item.explanation or item.why).strip()
    if why:
        lines.append(why.splitlines()[0])
    return "\n".join(line for line in lines if line)


def _text_font(point_size: int) -> QFont:
    """Return the proportional font the views read in."""
    font = QFont()
    font.setPointSize(point_size)
    return font


def _task_format() -> QTextCharFormat:
    """Return the format of printed text: grey, with no underline of its own."""
    fmt = QTextCharFormat()
    fmt.setForeground(QColor(_theme.MUTED))
    return fmt


def _struck_format() -> QTextCharFormat:
    """Return the format of the words the model took out: red and struck through."""
    fmt = QTextCharFormat()
    fmt.setForeground(QColor(_theme.ERROR))
    fmt.setFontStrikeOut(True)
    return fmt


def _fragment_styles(document: QTextDocument, first: int, last: int) -> set[Style]:
    """Return the styles of the characters *first*..*last* of *document*."""
    styles: set[Style] = set()
    block = document.findBlock(first)
    while block.isValid() and block.position() <= last:
        iterator = block.begin()
        while not iterator.atEnd():
            fragment = iterator.fragment()
            if fragment.isValid():
                start = fragment.position()
                end = start + fragment.length()
                if start < last and first < end:
                    styles.add(style_of(fragment.charFormat()))
            iterator += 1
        block = block.next()
    return styles


def _places(plain_map: PlainMap, start: int, end: int) -> list[tuple[int, int]]:
    """Return the ranges of the plain text *start*..*end* covers that the document shows.

    A list marker, the `` | `` between two table cells and the blank line between two blocks are
    not part of any place: they end one and start the next.
    """
    places: list[tuple[int, int]] = []
    for offset in range(start, end):
        if plain_map.virtual(offset):
            continue
        if places and places[-1][1] == offset:
            places[-1] = (places[-1][0], offset + 1)
            continue
        places.append((offset, offset + 1))
    return places


def _edit_style(document: QTextDocument, first: int, last: int) -> Style:
    """Return the style the words of an edit are written in, as the domain's rule decides.

    A replacement takes the style of the runs it replaces, and none when they differ.  An
    insertion takes a style only where both neighbours are the same run, which is what equal
    formats in one block say.
    """
    if first < last:
        styles = _fragment_styles(document, first, last)
        return next(iter(styles)) if len(styles) == 1 else Style.NONE
    if first <= 0:
        return Style.NONE
    before, after = document.findBlock(first - 1), document.findBlock(first)
    if not before.isValid() or before != after:
        return Style.NONE
    styles = _fragment_styles(document, first - 1, first - 1 + 1) | _fragment_styles(
        document, first, first + 1
    )
    return next(iter(styles)) if len(styles) == 1 else Style.NONE


def _format_at(document: QTextDocument, first: int, last: int) -> QTextCharFormat:
    """Return the character format the words stand in, so a font or colour survives an edit."""
    for position in (first, first - 1, last):
        if 0 <= position < document.characterCount():
            block = document.findBlock(position)
            iterator = block.begin()
            while not iterator.atEnd():
                fragment = iterator.fragment()
                if fragment.isValid():
                    start = fragment.position()
                    if start <= position < start + fragment.length():
                        return QTextCharFormat(fragment.charFormat())
                iterator += 1
    return QTextCharFormat()


def _with_style(base: QTextCharFormat, style: Style) -> QTextCharFormat:
    """Return *base* with its character styles set to *style*: the font is left alone.

    The colour is the one the view shows the style in, so words written over a struck run are
    red and an insertion mark is blue; a run of no style takes the text's own colour again.
    """
    fmt = QTextCharFormat(base)
    fmt.setForeground(foreground_of(style))
    fmt.setFontWeight(QFont.Weight.Bold if Style.BOLD in style else QFont.Weight.Normal)
    fmt.setFontItalic(Style.ITALIC in style)
    fmt.setFontUnderline(Style.UNDERLINE in style)
    fmt.setFontStrikeOut(Style.STRIKE in style)
    if Style.SUPERSCRIPT in style:
        fmt.setVerticalAlignment(QTextCharFormat.VerticalAlignment.AlignSuperScript)
    elif Style.SUBSCRIPT in style:
        fmt.setVerticalAlignment(QTextCharFormat.VerticalAlignment.AlignSubScript)
    else:
        fmt.setVerticalAlignment(QTextCharFormat.VerticalAlignment.AlignNormal)
    return fmt


#: Qt answers ``characterAt`` with this non-character at a block or a table boundary.
_BOUNDARY = "\ufdd0"


def _is_separator(char: str) -> bool:
    """Whether *char* separates two words: whitespace, a block boundary, or nothing at all."""
    return not char or char == _BOUNDARY or char.isspace()


def _placeholder_spans(plain: str, placeholders: Sequence[str]) -> tuple[tuple[int, int, str], ...]:
    """Return every occurrence of *placeholders* in *plain*, as ``(start, end, token)``."""
    pattern = surface_pattern(placeholders)
    if pattern is None:
        return ()
    return tuple((match.start(), match.end(), match.group(0)) for match in pattern.finditer(plain))


def _spread(inserted: Sequence[tuple[int, int, int]]) -> tuple[tuple[int, int, int], ...]:
    """Return the inserted runs at the positions the document has once all of them are in.

    Each of *inserted* is ``(position, length, corrected_start)`` as the document was before any
    of them was put in — they go in last hunk first — so every run before one moves it on by its
    own length.
    """
    shift = 0
    runs: list[tuple[int, int, int]] = []
    for position, length, corrected_start in sorted(inserted):
        runs.append((position + shift, position + shift + length, corrected_start))
        shift += length
    return tuple(runs)


class _ZoomWheel(QObject):
    """Ctrl+wheel on a text view changes its text size instead of scrolling."""

    def __init__(self, view: CheckTextView) -> None:
        super().__init__(view)
        self._view = view

    def eventFilter(self, _obj: QObject | None, event: QEvent | None) -> bool:
        if event is not None and event.type() == QEvent.Type.Wheel:
            wheel = cast(QWheelEvent, event)
            if wheel.modifiers() & Qt.KeyboardModifier.ControlModifier:
                self._view.zoom_by(1 if wheel.angleDelta().y() > 0 else -1)
                return True
        return False


class CheckTextView(FormattedTextEdit):
    """One text of the Check tab: a proportional font, a plain map, marks as overlays."""

    item_clicked = Signal(str)
    """A mark was clicked: the key of the item it belongs to."""
    zoom_changed = Signal(int)
    """Ctrl+wheel changed the text size; the window stores it for the next document."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFont(_text_font(TEXT_POINT_SIZE))
        self.setReadOnly(True)
        self._point_size = TEXT_POINT_SIZE
        self._map: PlainMap | None = None
        self._plain = ""
        self._format: TextFormat = "plain"
        self._mark_cursors: list[tuple[Mark, QTextCursor]] = []
        self._task_ranges: tuple[tuple[int, int], ...] = ()
        self._chosen = ""
        self._rendering = False
        self._reason = ""
        self.installEventFilter(_ZoomWheel(self))

    # ── the text ──────────────────────────────────────────────────────────

    def set_text(self, text: str, text_format: TextFormat) -> None:
        """Fill the view from a stored text (already masked when names are hidden)."""
        self._format = text_format
        self._plain = Text.parse(text, text_format).plain
        self._rendering = True
        try:
            self.setHtml(self._html_of(Text.parse(text, text_format).document))
        finally:
            self._rendering = False
        self._map = self._map_of(self._plain)
        self._mark_cursors = []
        self._task_ranges = ()
        self.setExtraSelections([])

    def _html_of(self, doc: FormattedDocument) -> str:
        """Return the HTML of *doc* as this view shows it; a view with chips adds them here."""
        return render_html(doc, strike=_theme.Tone.MUTED)

    def _map_of(self, plain: str) -> PlainMap | None:
        """Return the map of the current document, or ``None`` when it is not *plain*."""
        plain_map = PlainMap(self.document(), plain)
        return plain_map if plain_map.matches(plain) else None

    @property
    def mapped(self) -> bool:
        """Whether the document reproduces the plain text, so marks can be placed."""
        return self._map is not None

    @property
    def plain(self) -> str:
        """The plain text the view shows: what its offsets are in."""
        return self._plain

    def set_editable(self, editable: bool, *, reason: str = "") -> None:
        """Allow or refuse typing in the view; *reason* is what a keystroke is answered with."""
        self.setReadOnly(not editable)
        self._reason = "" if editable else reason

    def keyPressEvent(self, e) -> None:  # Qt override
        """Say why the view cannot be typed in when the teacher tries, and only then."""
        if self.isReadOnly() and self._reason and e.text().isprintable() and e.text():
            where = self.mapToGlobal(self.cursorRect().bottomLeft())
            QToolTip.showText(where, self._reason, self)
        super().keyPressEvent(e)

    # ── the marks ─────────────────────────────────────────────────────────

    def set_marks(self, marks: Sequence[Mark], *, plain: str, chosen: str = "") -> None:
        """Mark the words at *marks*, which are spans of *plain*; *chosen* is drawn stronger."""
        self._plain = plain
        self._map = self._map_of(plain)
        self._chosen = chosen
        self._mark_cursors = []
        if self._map is None:
            self.setExtraSelections([])
            return
        self._mark_cursors = [
            (mark, self._map.cursor(self.document(), mark.start, mark.end))
            for mark in marks
            if mark.end > mark.start
        ]
        self._apply_marks()

    def set_task_ranges(self, ranges: Sequence[tuple[int, int]], *, plain: str) -> None:
        """Draw the printed text of *plain* as grey and leave the marks alone.

        *ranges* point into the plain text of the view.  They belong to one text: a view showing
        another one (the transcription with names hidden) is given none, and says nothing.
        """
        self._task_ranges = tuple(ranges) if plain == self._plain else ()
        self._apply_marks()

    def _apply_marks(self) -> None:
        """Draw the printed text and the marks of the stored cursors as overlays."""
        selections: list[QTextEdit.ExtraSelection] = []
        selections.extend(self._task_selections())
        for mark, cursor in self._mark_cursors:
            selection = QTextEdit.ExtraSelection()
            selection.cursor = cursor
            selection.format = mark.look.format(chosen=mark.key == self._chosen)
            selections.append(selection)
        self.setExtraSelections(selections)

    def _task_selections(self) -> list[QTextEdit.ExtraSelection]:
        """Return the overlays of the printed text, before the marks so the marks win."""
        if self._map is None:
            return []
        selections: list[QTextEdit.ExtraSelection] = []
        for start, end in self._task_ranges:
            if end <= start:
                continue
            selection = QTextEdit.ExtraSelection()
            selection.cursor = self._map.cursor(self.document(), start, end)
            selection.format = _task_format()
            selections.append(selection)
        return selections

    def reveal(self, key: str) -> None:
        """Scroll to the mark of *key*, with the caret at its first word and nothing selected.

        The words are not selected: the theme draws a selection in its own blue over the mark's
        colour, and the mark already says which item it is.
        """
        for mark, cursor in self._mark_cursors:
            if mark.key == key:
                caret = QTextCursor(self.document())
                caret.setPosition(cursor.selectionStart())
                self.setTextCursor(caret)
                self.ensureCursorVisible()
                return

    def plain_offset(self) -> int | None:
        """Return where the cursor stands in the plain text, or ``None`` without a map."""
        if self._map is None:
            return None
        return self._map.offset(self.textCursor().position())

    def corrected_offset(self) -> int | None:
        """Return where the cursor stands in the plain text of the corrected text it shows.

        *With corrections* puts the student's words in front of the words that replaced them and
        says itself where its cursor stands; the other views show the corrected text itself, so
        their plain offset is the answer.
        """
        return self.plain_offset()

    def _key_at(self, point: QPoint) -> str:
        """Return the key of the innermost mark at *point*, or ``""``."""
        position = self.cursorForPosition(point).position()
        best = ""
        best_length: int | None = None
        for mark, cursor in self._mark_cursors:
            start, end = cursor.selectionStart(), cursor.selectionEnd()
            if start <= position < end and (best_length is None or end - start < best_length):
                best, best_length = mark.key, end - start
        return best

    def event(self, event: QEvent) -> bool:  # Qt override
        """Show the tip of the mark under the pointer; elsewhere the view's own tip."""
        if isinstance(event, QHelpEvent) and event.type() == QEvent.Type.ToolTip:
            tip = self._tip_at(event.pos())
            if tip:
                QToolTip.showText(event.globalPos(), tip, self)
                return True
        return super().event(event)

    def _tip_at(self, point: QPoint) -> str:
        """Return the tip of the innermost mark at *point*, or ``""``."""
        key = self._key_at(point)
        return next((mark.tip for mark, _cursor in self._mark_cursors if mark.key == key), "")

    def mousePressEvent(self, event: QMouseEvent) -> None:
        """A click on a mark tells the page which item it belongs to."""
        if event.button() == Qt.MouseButton.LeftButton:
            key = self._key_at(event.position().toPoint())
            if key:
                self.item_clicked.emit(key)
        super().mousePressEvent(event)

    # ── the text size ─────────────────────────────────────────────────────

    @property
    def point_size(self) -> int:
        """The text size of the view, in points."""
        return self._point_size

    def set_point_size(self, point_size: int) -> None:
        """Read the text at *point_size* points."""
        self._point_size = max(MIN_POINT_SIZE, min(MAX_POINT_SIZE, point_size))
        self.setFont(_text_font(self._point_size))

    def zoom_by(self, step: int) -> None:
        """Make the text one point larger or smaller, and tell the window."""
        before = self._point_size
        self.set_point_size(before + step)
        if self._point_size != before:
            self.zoom_changed.emit(self._point_size)


class _EditableView(CheckTextView):
    """A view the teacher can type in: an edit is stored after a pause in typing."""

    text_edited = Signal(str)
    """The stored text changed: the new text, in the notation of the document."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setReadOnly(False)
        self._formatting: list[QAction] = []
        self._stored = ""
        self._timer = single_shot(self, EDIT_COMMIT_DELAY_MS, self.flush)
        self.textChanged.connect(self._on_changed)
        self.focus_lost.connect(self.flush)

    def set_text(self, text: str, text_format: TextFormat) -> None:
        """Fill the view from a stored text and remember it as the text to compare against.

        The text to compare against is the canonical form of the stored text, not the stored
        text itself: a plain text keeps a line break at its end that the document does not
        show, and comparing against the stored text would make the first commit "edit" a text
        nobody touched.
        """
        super().set_text(text, text_format)
        self._set_formatting(text_format == "markdown")
        self._stored = self._text_of(Text.parse(text, text_format).document)

    def refill(self, text: str, text_format: TextFormat) -> None:
        """Fill the view again; text it already shows stays, with its cursor and undo history."""
        if not self._shows(text, text_format):
            self.set_text(text, text_format)
            return
        self._plain = Text.parse(text, text_format).plain
        self._map = self._map_of(self._plain)

    def _shows(self, text: str, text_format: TextFormat) -> bool:
        """Whether the view holds *text*, as far as it is stored."""
        if text_format != self._format:
            return False
        return self._text_of(Text.parse(text, text_format).document) == self._stored

    def _set_formatting(self, offered: bool) -> None:
        """Offer the formatting keys and menu entries only where the document stores them.

        A plain text is stored through the plain renderer, which drops every character style:
        an edit made with Ctrl+B there would do nothing and never be stored, so the keys are
        not offered at all.
        """
        if offered == bool(self._formatting):
            return
        for action in self._formatting:
            self.removeAction(action)
            action.deleteLater()
        self._formatting = []
        if not offered:
            return
        for sequence, attribute, label in _FORMATTING:
            action = QAction(label, self)
            action.setShortcut(QKeySequence(sequence))
            action.setShortcutContext(Qt.ShortcutContext.WidgetShortcut)
            action.triggered.connect(lambda _checked=False, attr=attribute: _toggle(self, attr))
            self.addAction(action)
            self._formatting.append(action)

    def contextMenuEvent(self, event: QContextMenuEvent) -> None:
        """Show the standard menu, with what this view offers and the formatting actions."""
        menu = self.createStandardContextMenu(event.pos())
        self._add_menu_entries(menu)
        if self._formatting:
            menu.addSeparator()
            menu.addActions(self._formatting)
        menu.exec(event.globalPos())

    def _add_menu_entries(self, menu: QMenu) -> None:
        """Add the entries only a subclass offers to its context *menu*."""
        _ = menu

    def _text_of(self, doc: FormattedDocument) -> str:
        """Return *doc* in the notation of the document."""
        return render(doc, self._format)

    def _on_changed(self) -> None:
        """Note a keystroke: the marks belong to the text that was there, so they go."""
        if self._rendering or self.isReadOnly():
            return
        self._mark_cursors = []
        self.setExtraSelections([])
        self._timer.start()

    def flush(self) -> None:
        """Store typed-but-uncommitted text right now."""
        self._timer.stop()
        if self._rendering or self.isReadOnly():
            return
        text = self._text_of(document_from_qt(self.document()))
        if text == self._stored:
            return  # nothing changed: a commit that stores nothing would only cost a reload
        self._stored = text
        self.text_edited.emit(text)


class ReadView(_EditableView):
    """*What was read*: the transcription, with reading fixes typed into it.

    With names hidden it holds the string a request is made from instead — the anonymizer's
    text, or the one a stored proofreading was sent with.  Each placeholder is a chip, so the
    teacher sees which words stand for a name, and hovering one shows the name behind it.
    """

    hide_requested = Signal(str)
    """*Hide this* was chosen on selected words: the words, as they are read."""
    keep_requested = Signal(str)
    """*Don't hide this* was chosen on a placeholder: the name it stands for."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setToolTip(check_text.READ_TIP)
        self._names: dict[str, str] = {}
        self._chips: tuple[tuple[int, int, str], ...] = ()
        self._rules_open = False

    def set_rules_open(self, open_: bool) -> None:
        """Say whether a rule written here reaches the next send: only then the menu offers one."""
        self._rules_open = open_

    def show_sent(self, sent: SentView, text_format: TextFormat) -> None:
        """Fill the box from *sent*: the text it holds, chipped at its placeholders."""
        self._names = dict(sent.names)
        super().set_text(sent.text, text_format)
        self._chips = _placeholder_spans(self._plain, sent.placeholders)

    def refill_sent(self, sent: SentView, text_format: TextFormat) -> None:
        """:meth:`show_sent`, keeping text the box already shows with the same placeholders."""
        if tuple(sent.names) != tuple(self._names) or not self._shows(sent.text, text_format):
            self.show_sent(sent, text_format)
            return
        self._names = dict(sent.names)
        self.refill(sent.text, text_format)
        self._chips = _placeholder_spans(self._plain, sent.placeholders)

    def set_text(self, text: str, text_format: TextFormat) -> None:
        """Fill the box from a text without placeholders: the transcription as it is read."""
        self._names = {}
        self._chips = ()
        super().set_text(text, text_format)

    def _html_of(self, doc: FormattedDocument) -> str:
        """Return the HTML of *doc*, with a chip around every placeholder."""
        return chip_placeholders(super()._html_of(doc), tuple(self._names))

    def _tip_at(self, point: QPoint) -> str:
        """Show the name behind the placeholder under the pointer; elsewhere the mark's tip."""
        token = self.chip_at(point)
        if token:
            return self._names.get(token, "")
        return super()._tip_at(point)

    def chip_at(self, point: QPoint) -> str:
        """Return the placeholder token at *point*, or ``""``."""
        if self._map is None:
            return ""
        return self.chip_at_offset(self._map.offset(self.cursorForPosition(point).position()))

    def chip_at_offset(self, offset: int | None) -> str:
        """Return the placeholder token at the plain *offset*, or ``""``."""
        for start, end, token in self._chips:
            if offset is not None and start <= offset < end:
                return token
        return ""

    # ── what changes what is hidden ───────────────────────────────────────

    def _add_menu_entries(self, menu: QMenu) -> None:
        """Offer *Don't hide this* on a placeholder, or *Hide this* on selected words."""
        offsets = self._selection_offsets()
        if offsets is None or not self._rules_open:
            return
        menu.setToolTipsVisible(True)
        token = self._chip_touched(*offsets)
        if token:
            menu.addSeparator()
            menu.addAction(self._keep_action(token))
            return
        words = self._hideable_words(*offsets)
        if words:
            menu.addSeparator()
            menu.addAction(self._hide_action(words))

    def _keep_action(self, token: str) -> QAction:
        """Return the entry that sends the name behind *token* as it is from now on."""
        name = self._names.get(token, "")
        action = QAction(check_text.KEEP_THIS, self)
        action.setToolTip(check_text.KEEP_THIS_TIP)
        action.triggered.connect(lambda _checked=False, kept=name: self.keep_requested.emit(kept))
        return action

    def _hide_action(self, words: str) -> QAction:
        """Return the entry that hides *words* from now on."""
        action = QAction(check_text.HIDE_THIS, self)
        action.setToolTip(check_text.HIDE_THIS_TIP)
        action.triggered.connect(
            lambda _checked=False, hidden=words: self.hide_requested.emit(hidden)
        )
        return action

    def _selection_offsets(self) -> tuple[int, int] | None:
        """Return the plain offsets of the selection, or ``None`` when nothing is selected.

        The selection is read through the map: a position in text the plain text does not hold
        snaps to the words beside it, so no arithmetic on the widget's own text is needed.
        """
        cursor = self.textCursor()
        if self._map is None or not cursor.hasSelection():
            return None
        start = self._map.offset(cursor.selectionStart())
        end = self._map.offset(cursor.selectionEnd())
        return (start, end) if end > start else None

    def _chip_touched(self, start: int, end: int) -> str:
        """Return the placeholder the selected words are in or touch, or ``""``."""
        return next(
            (
                token
                for chip_start, chip_end, token in self._chips
                if chip_start < end and start < chip_end
            ),
            "",
        )

    def _hideable_words(self, start: int, end: int) -> str:
        """Return the selected words if they can be hidden as a whole, else ``""``."""
        words = self._plain[start:end].strip()
        return words if words and "\n" not in words else ""


class FinalView(_EditableView):
    """*Final text*: the corrected text, which every card action edits."""

    def apply_plain_edits(self, edits: Sequence[TextEdit]) -> None:
        """Apply *edits* (plain offsets of the corrected text) as one undo step.

        The edits are applied last to first, so an earlier one never moves a later one, and the
        whole action is one edit block: one Ctrl+Z takes it back.

        Every edit carries its character format, because Qt's own rule differs from the one the
        domain applies (:func:`~teachers_teammate.domain.document_edits.apply_edits`): a
        replacement takes the style of the run it replaces, and an insertion only a style both
        neighbours share.  The font of the place is kept, so the written words look like the ones
        around them.
        """
        if self._map is None or not edits or self.isReadOnly():
            return
        document = self.document()
        cursor = QTextCursor(document)
        cursor.beginEditBlock()
        for edit in sorted(edits, key=lambda edit: edit.start, reverse=True):
            for piece in self._pieces(edit):
                first, last = self._map.span(piece.start, piece.end)
                style = _edit_style(document, first, last)
                cursor.setPosition(first)
                cursor.setPosition(last, QTextCursor.MoveMode.KeepAnchor)
                cursor.insertText(piece.text, _with_style(_format_at(document, first, last), style))
        cursor.endEditBlock()
        self.flush()

    def _pieces(self, edit: TextEdit) -> list[TextEdit]:
        """Return *edit* split into the places it reaches into, the last place first.

        A place is what the document shows as one stretch of text: a paragraph, a list item, a
        table cell.  The gap between two of them — the blank line, the marker, the separator — is
        part of neither, so the text of an edit that crosses one is split at it, one part per
        place; a place left without a part loses the words the edit covered there.  Qt would merge
        the two places instead, and the domain's rule keeps them.
        """
        if self._map is None or edit.start == edit.end:
            return [edit]
        places = _places(self._map, edit.start, edit.end)
        if not places:
            return []
        gaps = [self._plain[before[1] : after[0]] for before, after in pairwise(places)]
        parts = split_at_gaps(edit.text, gaps)
        return [
            TextEdit(start, end, part)
            for (start, end), part in reversed(list(zip(places, parts, strict=False)))
        ]


class MarkedView(CheckTextView):
    """*With corrections*: the corrected text with the student's words struck through.

    Read-only, and the only view that carries formatting of its own: the student's words are
    inserted in front of the words that replaced them.  Nothing is ever converted back from it.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._struck: tuple[tuple[int, int, int], ...] = ()

    def show_document(self, doc: CheckDocument, masking: Masking, *, chosen: str = "") -> None:
        """Show *doc*: the corrected text, the student's words, and the marks of the review."""
        text = masking.mask(doc.corrected)
        self._struck = ()
        self.set_text(text, doc.text_format)
        self._chosen = chosen
        if self._map is None:
            return
        marks = marks_of(doc, masking)
        cursors = [
            (mark, self._map.cursor(self.document(), mark.start, mark.end))
            for mark in marks
            if mark.end > mark.start
        ]
        self._insert_struck_words(doc, masking)
        self._mark_cursors = cursors
        self._apply_marks()

    def corrected_offset(self) -> int | None:
        """Return where the cursor stands in the corrected text the view shows.

        A cursor inside the words inserted for the student stands where the words they replaced
        begin: those are the words the sentence is about.
        """
        if self._map is None:
            return None
        position = self.textCursor().position()
        shift = 0
        for start, end, corrected_start in self._struck:
            if end <= position:
                shift += end - start
                continue
            if start < position:
                return corrected_start
            break
        return self._map.offset(position - shift)

    def _insert_struck_words(self, doc: CheckDocument, masking: Masking) -> None:
        """Put the student's words in front of the words that replaced them, last hunk first."""
        if self._map is None or doc.aligned is None:
            return
        hunks = sorted(doc.aligned.changes, key=lambda change: change.hunk.corrected_start)
        cursor = QTextCursor(self.document())
        cursor.beginEditBlock()
        inserted: list[tuple[int, int, int]] = []
        for change in reversed(hunks):
            hunk = change.hunk
            if not hunk.original:
                continue
            start, _ = masking.carry(
                (hunk.corrected_start, hunk.corrected_start), doc.corrected_plain
            )
            position = self._map.insertion(start)
            cursor.setPosition(position)
            words = self._space_before(position) + masking.mask(hunk.original)
            words += self._space_after(position)
            cursor.insertText(words, _struck_format())
            inserted.append((position, len(words), start))
        cursor.endEditBlock()
        self._struck = _spread(inserted)

    def _space_before(self, position: int) -> str:
        """One space in front of the student's words unless a separator is already there."""
        if position <= 0:
            return ""
        return "" if _is_separator(self.document().characterAt(position - 1)) else " "

    def _space_after(self, position: int) -> str:
        """One space behind the student's words unless a separator is already there."""
        return "" if _is_separator(self.document().characterAt(position)) else " "
