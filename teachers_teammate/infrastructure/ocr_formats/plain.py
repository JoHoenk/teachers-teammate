"""Fallback parser: verbatim text split into paragraphs at blank lines."""

from __future__ import annotations

from typing import ClassVar

from ...domain.formatted_text import FormattedDocument, parse_plain
from ...interfaces import OcrOutputParser


class PlainTextParser(OcrOutputParser):
    """Accepts any text; every blank-line-separated chunk becomes one paragraph."""

    name: ClassVar[str] = "plain"

    def can_parse(self, text: str) -> bool:  # noqa: ARG002  # interface parameter; always accepts
        return True

    def parse(self, text: str) -> FormattedDocument:
        return parse_plain(text)
