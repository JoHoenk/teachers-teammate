"""Inline word-level diff widget: deleted in red/strikethrough, added in green."""

from __future__ import annotations

import html

from PySide6.QtGui import QFont
from PySide6.QtWidgets import QTextEdit, QWidget

from ..application.check_items import ItemKind
from ..domain.proofreading.word_diff import diff_opcodes, tokenize
from . import _html, _theme


class DiffWidget(QTextEdit):
    """Inline word-level diff: deleted in red/strikethrough, added in green."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setReadOnly(True)
        font = _theme.font(_theme.Role.SMALL)
        font.setStyleHint(QFont.StyleHint.TypeWriter)
        self.setFont(font)
        self._last_key: tuple[str, str, int] | None = None

    def set_texts(self, original: str, corrected: str) -> None:
        key = (original, corrected, self.font().pointSize())
        if key == self._last_key:
            return  # same comparison at the same size: keep the rendered diff (and scroll)
        self._last_key = key
        if not original:
            self.setPlainText("(no OCR text available for comparison)")
            return
        if not corrected:
            self.setPlainText("(no correction available - skipped or not yet generated)")
            return

        orig_tokens = tokenize(original)
        corr_tokens = tokenize(corrected)

        # No size here: a <pre> without one keeps the size of the font the widget was given.
        parts = ["<html><body><pre style='white-space: pre-wrap; font-family: monospace;'>"]
        for tag, i1, i2, j1, j2 in diff_opcodes(orig_tokens, corr_tokens):
            if tag == "equal":
                parts.append(self._escape_tokens(orig_tokens[i1:i2]))
            elif tag == "replace":
                parts.append(self._taken_out(orig_tokens[i1:i2]))
                parts.append(self._changed(corr_tokens[j1:j2]))
            elif tag == "delete":
                parts.append(self._taken_out(orig_tokens[i1:i2]))
            elif tag == "insert":
                parts.append(self._changed(corr_tokens[j1:j2]))
        parts.append("</pre></body></html>")
        self.setHtml("".join(parts))

    @staticmethod
    def _changed(tokens: list[str]) -> str:
        """Return the words the correction put in, in the mark the Check tab gives them."""
        background, colour = _theme.MARK_COLOURS[ItemKind.CORRECTION]
        words = DiffWidget._escape_tokens(tokens)
        return _html.span(words, colour=colour, background=background)

    @staticmethod
    def _taken_out(tokens: list[str]) -> str:
        """Return the words the correction took out, struck through in their mark."""
        background, colour = _theme.MARK_COLOURS[ItemKind.TAKEN_OUT]
        words = DiffWidget._escape_tokens(tokens)
        return _html.span(words, colour=colour, background=background, strike=True)

    @staticmethod
    def _escape_tokens(tokens: list[str]) -> str:
        return "".join(html.escape(token) for token in tokens)

    def clear_diff(self) -> None:
        self._last_key = None
        self.clear()
