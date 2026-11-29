"""Notation-aware text queries for adapters (GUI, CLI).

Stored OCR/correction text is either plain text or Markdown (see
:mod:`teachers_teammate.domain.formatted_text`).  Adapters must not import the parsers in
``infrastructure/ocr_formats`` themselves; they ask :class:`TextFormatter` for the view they
need: the structured document (to display), the markup-free text (to diff or measure) or the
canonical Markdown (to store an edit).

Parser imports are lazy so importing this module does not require ``markdown-it-py``/``lxml``.
"""

from __future__ import annotations

from ..domain.formatted_text import FormattedDocument, TextFormat, normalize_text_format
from ..domain.text import Text


def _text(source: str, text_format: TextFormat) -> Text:
    """Return stored *source* as the :class:`Text` it is, parsed once and memoised there."""
    from ..infrastructure.ocr_formats import text_of  # noqa: PLC0415

    return text_of(source, text_format)


class TextFormatter:
    """Parses and renders stored text according to its notation flag."""

    @staticmethod
    def normalize(text_format: str | None) -> TextFormat:
        """Return *text_format* as a valid :data:`TextFormat` (unknown -> ``"plain"``)."""
        return normalize_text_format(text_format)

    @staticmethod
    def text(source: str, text_format: str | None) -> Text:
        """Return stored *source* as one :class:`Text`: its notation, its plain form, its model."""
        return _text(source, normalize_text_format(text_format))

    @staticmethod
    def document(text: str, text_format: str | None) -> FormattedDocument:
        """Return the structured document for stored *text*."""
        return _text(text, normalize_text_format(text_format)).document

    @staticmethod
    def plain_text(text: str, text_format: str | None) -> str:
        """Return *text* without markup; crossed-out words are kept (diffs, metrics)."""
        return _text(text, normalize_text_format(text_format)).plain

    @staticmethod
    def markdown(doc: FormattedDocument) -> str:
        """Return *doc* as canonical Markdown (what edits are stored as)."""
        from ..infrastructure.ocr_formats import MarkdownRenderer  # noqa: PLC0415

        return MarkdownRenderer().render(doc)

    @staticmethod
    def plain(doc: FormattedDocument) -> str:
        """Return *doc* as plain text (what a plain-text document is stored as)."""
        from ..infrastructure.ocr_formats import PlainTextRenderer  # noqa: PLC0415

        return PlainTextRenderer().render(doc)
