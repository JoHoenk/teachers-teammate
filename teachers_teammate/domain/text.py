"""A text as one value: what is stored, its notation, and the plain text offsets count in.

:class:`Text` holds the string, its notation and its plain form together, so no consumer derives
the plain form itself or shows Markdown as plain text: :attr:`Text.source` is what is stored,
:attr:`Text.format` is the notation it is stored in, :attr:`Text.plain` is the same text without
markup — the space every offset of the app is in — and :attr:`Text.document` is the parsed form
that an edit is made on.

Parsing a Markdown text needs the parser, which lives outside the domain: a reader builds a
:class:`Text` through ``infrastructure.ocr_formats.text_of`` (``TextFormatter.text`` in the
application layer), and the domain works on what it is given, as it does with the documents of
:mod:`~.proofreading.markdown_shield`.  A plain text needs no parser, so :meth:`Text.plain_text`
builds one here.

Pure: no I/O, no parser.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .document_edits import apply_edits as apply_to_document
from .formatted_text import PLAIN, FormattedDocument, TextFormat, parse_plain
from .markdown_render import render, render_plain
from .proofreading import text_edits
from .proofreading.text_edits import TextEdit


@dataclass(frozen=True)
class Text:
    """One text of a document: its stored form, its notation and the plain text of its offsets."""

    source: str
    """The text as it is stored, written in :attr:`format`."""
    format: TextFormat
    """Its notation: ``"plain"`` verbatim, ``"markdown"`` the canonical rich form."""
    plain: str
    """The same text without markup, crossed-out words kept: the space of every offset."""
    document: FormattedDocument
    """The parsed form; the notation-aware edits are made on it."""

    @classmethod
    def plain_text(cls, source: str) -> Text:
        """Return verbatim *source* as a :class:`Text` with no notation at all."""
        return cls(source, PLAIN, source, parse_plain(source))

    def apply(self, edits: Sequence[TextEdit]) -> Text:
        """Return this text with *edits* made: plain positions, the notation kept.

        The rules are :mod:`~.document_edits`': a replacement takes the style of what it
        replaces, an insertion only where both neighbours share a style, and layout is never
        crossed.  The window applies the same rule through Qt, so its undo history survives; a
        test holds the two to the same Markdown.
        """
        if not edits:
            return self
        if self.format == PLAIN:
            return Text.plain_text(text_edits.apply_edits(self.source, edits))
        document = apply_to_document(self.document, edits)
        return Text(render(document, self.format), self.format, render_plain(document), document)
