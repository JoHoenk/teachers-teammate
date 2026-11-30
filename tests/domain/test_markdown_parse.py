"""Tests for the canonical Markdown parser (``domain/markdown_parse.py``).

The app reads back the notation it writes, so the one thing this parser must do is invert
:func:`~teachers_teammate.domain.markdown_render.render_markdown`: a document rendered and read
again is the same document.  What the canonical notation cannot hold — a raw HTML block, a fence —
degrades to a plain paragraph, as it does in the reader that meets a model's answers.
"""

from __future__ import annotations

import pytest
from hypothesis import given

from teachers_teammate.domain.formatted_text import (
    Block,
    FormattedDocument,
    Span,
    Style,
    list_markers,
    normalize_text_format,
    parse_plain,
)
from teachers_teammate.domain.markdown_parse import parse_markdown
from teachers_teammate.domain.markdown_render import render_markdown, render_plain
from teachers_teammate.domain.text import Text

from tests._properties import markdown_documents, styled_runs


def _paragraph(*spans: Span) -> Block:
    return Block("paragraph", tuple(spans))


@given(document=markdown_documents())
def test_a_rendered_document_is_read_back_unchanged(document: FormattedDocument) -> None:
    """
    Given  a document the canonical notation holds, every block kind and every style in it
    When   it is rendered to Markdown and parsed again
    Then   the document comes back block by block, the same text and the same styles
    """
    assert parse_markdown(render_markdown(document)) == document


@given(spans=styled_runs())
def test_the_styles_of_a_paragraph_survive_the_notation(spans: tuple[Span, ...]) -> None:
    """
    Given  the styled spans of one paragraph, markers and inline tags in their text included
    When   the paragraph is rendered and parsed again
    Then   every run keeps its text and its style
    """
    document = FormattedDocument((_paragraph(*spans),))

    assert parse_markdown(render_markdown(document)).blocks[0].spans == spans


def test_the_parser_reads_every_block_the_notation_holds() -> None:
    """
    Given  canonical Markdown with a heading, a paragraph, a bullet and a nested numbered item,
           a table and a figure
    When   it is parsed
    Then   each block kind, list depth and number, table cell and alt text is recovered
    """
    text = (
        "## Head\n\nPara\nsecond line\n\n- a\n    1. nested\n- b\n\n"
        "| A | B |\n| --- | --- |\n| 1 | 2 |\n\n![flower]()"
    )

    document = parse_markdown(text)

    assert document.blocks[0] == Block("heading", (Span("Head"),), level=2)
    assert document.blocks[1].text == "Para\nsecond line"
    items = [block for block in document.blocks if block.kind == "list_item"]
    assert [(block.text, block.level, block.ordered) for block in items] == [
        ("a", 0, False),
        ("nested", 1, True),
        ("b", 0, False),
    ]
    table = next(block for block in document.blocks if block.kind == "table")
    assert [[cell[0].text for cell in row] for row in table.rows] == [["A", "B"], ["1", "2"]]
    assert document.blocks[-1] == Block("figure", (Span("flower"),))


@pytest.mark.parametrize(
    ("markdown", "markers"),
    [
        ("3. Antwort **drei**\n4. Antwort vier", ["3. ", "4. "]),
        ("1. a\n\nZwischentext\n\n2. b", ["1. ", "2. "]),
    ],
)
def test_the_numbers_of_a_list_survive_the_notation(markdown: str, markers: list[str]) -> None:
    """
    Given  a list that starts at 3, and one that is resumed after an interrupting paragraph
    When   each is parsed and rendered again
    Then   the numbers are kept rather than counted from 1
    """
    document = parse_markdown(markdown)

    assert render_markdown(document) == markdown
    assert [marker for _block, marker in list_markers(document.blocks) if marker] == markers


def test_an_html_block_stays_one_plain_paragraph() -> None:
    """
    Given  Markdown with a raw HTML block, which the canonical notation never writes
    When   it is parsed
    Then   the markup is one plain paragraph, as the lenient reader keeps it when its HTML parser
           fails: no tag is read and no text is lost
    """
    document = parse_markdown("<table><tr><td>a</td></tr></table>\n\nnext")

    assert document.blocks == (
        Block("paragraph", (Span("<table><tr><td>a</td></tr></table>"),)),
        Block("paragraph", (Span("next"),)),
    )


def test_a_fence_stays_one_plain_paragraph() -> None:
    """
    Given  Markdown holding a fenced block, which the canonical notation never writes
    When   it is parsed
    Then   the code is one plain paragraph, its comment not a heading
    """
    document = parse_markdown("```python\n# Kommentar\nx = 1\n```")

    assert document.blocks == (Block("paragraph", (Span("# Kommentar\nx = 1"),)),)


def test_an_inline_style_tag_needs_no_html_parser() -> None:
    """
    Given  Markdown with the inline tags the notation uses for styles Markdown lacks
    When   it is parsed
    Then   each tag's style is read, and the line-break tag is a line break
    """
    document = parse_markdown("ein <sup>hoch</sup> und <u>unterstrichen</u><br>neu")

    assert document.blocks[0].spans == (
        Span("ein "),
        Span("hoch", Style.SUPERSCRIPT),
        Span(" und "),
        Span("unterstrichen", Style.UNDERLINE),
        Span("\nneu"),
    )


@pytest.mark.parametrize(
    ("stored", "flag"), [("Ein Satz.", "plain"), ("Ein **fetter** Satz.", "markdown")]
)
def test_a_stored_text_is_parsed_once_and_kept(stored: str, flag: str) -> None:
    """
    Given  a stored text asked for repeatedly, in either notation
    When   Text.parse is asked for it
    Then   the same value comes back every time, with the document and plain form of its notation
    """
    notation = normalize_text_format(flag)

    text = Text.parse(stored, notation)

    assert Text.parse(stored, notation) is text
    assert text.format == notation
    if notation == "plain":
        assert (text.plain, text.document) == (stored, parse_plain(stored))
    else:
        assert (text.plain, text.document) == (
            render_plain(parse_markdown(stored)),
            parse_markdown(stored),
        )
