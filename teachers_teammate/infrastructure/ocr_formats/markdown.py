"""The *NotationReader* adapter for Markdown: a model's answer, read leniently.

Many vision-language models answer in Markdown, and some embed layout HTML in it.  This is the
reader for those answers: notation detection (:meth:`MarkdownParser.can_parse`), a fence around the
whole answer (:func:`~teachers_teammate.domain.markdown_parse.unwrap_fenced_page`), and the HTML block a model may write in place of a
Markdown table, which is read with ``lxml`` before the canonical walk of
:func:`~teachers_teammate.domain.markdown_parse.parse_markdown` turns the rest into the document
model.  A rendered document goes back out through :func:`~.markdown_render.render_markdown`, so
what is stored is the canonical notation the domain reads.
"""

from __future__ import annotations

import logging
import re
from typing import ClassVar

from lxml import etree

from ...domain.formatted_text import INLINE_TAG_ALTERNATION, Block, FormattedDocument, Span
from ...domain.markdown_parse import parse_markdown
from ...interfaces import OcrOutputParser
from .chandra_html import parse_html_blocks

_logger = logging.getLogger(__name__)

# Layout tags of HTML a model may answer with instead of Markdown (<table>, <p>, <br>, ...).
_LAYOUT_TAGS = r"table|thead|tbody|tr|td|th|p|div|ul|ol|li|h[1-6]|blockquote"

# Constructs that mark text as Markdown.  Deliberately conservative -- a bare "- item"
# list or a stray "*" is common in plain OCR output and must not trigger parsing, and neither
# does "# 3 apples" (a number sign before a count, not a heading).
_SIGNAL_RE = re.compile(
    rf"""
      \*\*\S(?:.*?\S)?\*\*                                  # **bold**
    | ~~\S(?:.*?\S)?~~                                      # ~~struck~~
    | ^\#{{1,6}}[ \t]+(?!\d)\S                                # # heading
    | ^[ \t]*\|?[ \t]*:?-{{3,}}:?[ \t]*(?:\|[ \t]*:?-{{3,}}:?[ \t]*)+\|?[ \t]*$   # table rule
    | </?(?:{INLINE_TAG_ALTERNATION})>                                 # inline style tags
    | </?(?:{_LAYOUT_TAGS})(?:\s[^<>]*)?/?>                  # HTML layout tags
    | <br\s*/?>                                             # HTML line break
    | !\[[^\]]*\]\([^)]*\)                                  # image
    """,
    re.MULTILINE | re.VERBOSE | re.IGNORECASE,
)


def read_html_block(content: str) -> tuple[Block, ...]:
    """Read a raw HTML block (e.g. a ``<table>`` a model embedded) into blocks.

    An answer that is not valid HTML keeps its markup as one plain paragraph, which is also what
    the canonical notation holds.
    """
    if not content.strip():
        return ()
    try:
        return parse_html_blocks(content)
    except etree.LxmlError, ValueError:
        _logger.debug("An HTML block does not parse, keeping it as plain text")
        return (Block("paragraph", (Span(content.strip()),)),)


class MarkdownParser(OcrOutputParser):
    """Parses Markdown (with inline ``<sup>``/``<sub>``/``<u>`` and embedded HTML) leniently.

    A model's answer is not canonical: it may hold layout HTML, a fence or a table of HTML.
    Reading those is the reader's; the walk itself is the domain's.
    """

    name: ClassVar[str] = "markdown"

    def can_parse(self, text: str) -> bool:
        return _SIGNAL_RE.search(text) is not None

    def parse(self, text: str) -> FormattedDocument:
        return parse_markdown(text, read_html_block=read_html_block)
