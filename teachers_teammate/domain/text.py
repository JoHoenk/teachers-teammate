"""A text as one value: what is stored, its notation, and the plain text offsets count in.

:class:`Text` holds the string, its notation and its plain form together, so no consumer derives
the plain form itself or shows Markdown as plain text: :attr:`Text.source` is what is stored,
:attr:`Text.format` is the notation it is stored in, :attr:`Text.plain` is the same text without
markup — the space every offset of the app is in — and :attr:`Text.document` is the parsed form
that an edit is made on.

:meth:`Text.parse` is the one place a stored text is read: the plain notation verbatim, the
canonical Markdown one through :mod:`~.markdown_parse`.  It memoises, because the same stored text
is asked for again and again (to show, to diff, to count words).  A *model's* answer may be in any
notation and becomes stored text through the lenient readers of ``infrastructure.ocr_formats``.

Pure: no I/O.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

from .document_edits import apply_edits as apply_to_document
from .formatted_text import (
    MARKDOWN,
    PLAIN,
    FormattedDocument,
    TextFormat,
    normalize_text_format,
    parse_plain,
)
from .markdown_parse import parse_markdown
from .markdown_render import render, render_plain
from .proofreading import text_edits
from .proofreading.text_edits import TextEdit

#: How many parsed texts the cache keeps: a document's texts, and the ones worked on beside them.
_TEXT_CACHE_SIZE = 128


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
    @lru_cache(maxsize=_TEXT_CACHE_SIZE)
    def parse(cls, source: str, text_format: TextFormat) -> Text:
        """Return stored *source* as the :class:`Text` it is, parsed once and memoised.

        The one place a stored text is parsed and its plain form derived from that one parse, so
        no reader holds the two apart and no offset is counted in a space the text does not have.
        """
        if text_format == PLAIN:
            return cls(source, PLAIN, source, parse_plain(source))
        document = parse_markdown(source)
        return cls(source, MARKDOWN, render_plain(document), document)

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


def text_of(source: str, text_format: str | None) -> Text:
    """Return stored *source* as the :class:`Text` it is.

    For a notation as a state file or a teacher's fix holds it: :meth:`Text.parse` holds the one
    parse and its cache.
    """
    return Text.parse(source, normalize_text_format(text_format))
