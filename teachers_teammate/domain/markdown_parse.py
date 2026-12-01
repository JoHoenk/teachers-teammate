"""Reading stored Markdown back into the document model.

The app stores a rich text in the canonical notation
:func:`~.markdown_render.render_markdown` writes, so what it reads back is that notation:
paragraphs, headings, lists, tables, emphasis, strike-through and the inline ``<sup>``/``<sub>``/
``<u>`` tags of :data:`~.formatted_text.INLINE_TAG_STYLE`.  The reader lives beside the renderer it
inverts, so :meth:`~.text.Text.parse` builds a text without leaving the domain and
``parse(render(doc)) == doc`` is tested where both live.

What the canonical notation cannot hold degrades instead of failing: a raw HTML block or a fence
becomes one plain paragraph.  A *model's* answer may be in any notation — layout HTML, an embedded
``<table>``, a fence of another language — and needs the lenient reader of
``infrastructure.ocr_formats``, which reads those blocks and passes them in.

Pure: no I/O, no ``lxml``.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
import dataclasses
from dataclasses import dataclass
import re
from typing import TYPE_CHECKING

from markdown_it import MarkdownIt

from .formatted_text import (
    INLINE_TAG_STYLE,
    Block,
    FormattedDocument,
    Span,
    Style,
    TableRow,
    compact_list_numbers,
    merge_spans,
    strip_spans,
)

if TYPE_CHECKING:
    from markdown_it.token import Token

#: Reads one raw HTML block of a notation that is not canonical (``<table>`` a model embedded).
HtmlBlockReader = Callable[[str], tuple[Block, ...]]

_HTML_TAG_RE = re.compile(r"<\s*(/)?\s*([a-zA-Z][a-zA-Z0-9]*)\b[^>]*>")

_TOKEN_STYLE: dict[str, Style] = {
    "strong": Style.BOLD,
    "em": Style.ITALIC,
    "s": Style.STRIKE,
}

_PARSER = MarkdownIt("commonmark", {"html": True}).enable(["table", "strikethrough"])

# Info strings of a fence that merely wraps the whole answer (chat models like to write
# ```markdown ... ```); any other language means the page really is a code block.
_WRAPPER_INFO = frozenset({"", "markdown", "md", "html"})


def unwrap_fenced_page(text: str) -> str:
    """Return the content of *text* if one code fence wraps all of it, else *text* unchanged."""
    tokens = _PARSER.parse(text)
    if len(tokens) != 1 or tokens[0].type != "fence":
        return text
    if tokens[0].info.strip().lower() not in _WRAPPER_INFO:
        return text
    return tokens[0].content


def _plain_html_block(content: str) -> tuple[Block, ...]:
    """Return a raw HTML block as one plain paragraph: the canonical notation holds none."""
    text = content.strip()
    return (Block("paragraph", (Span(text),)),) if text else ()


class _InlineState:
    """Accumulates spans while walking the children of one ``inline`` token."""

    def __init__(self) -> None:
        self.spans: list[Span] = []
        self.figures: list[str] = []
        self._open: Counter[Style] = Counter()

    @property
    def style(self) -> Style:
        style = Style.NONE
        for flag, count in self._open.items():
            if count > 0:
                style |= flag
        return style

    def toggle(self, flag: Style, *, opening: bool) -> None:
        self._open[flag] = max(self._open[flag] + (1 if opening else -1), 0)

    def add(self, text: str) -> None:
        if text:
            self.spans.append(Span(text, self.style))


def _parse_inline(token: Token) -> _InlineState:
    """Walk the children of *token*, turning markers and inline tags into styled spans."""
    state = _InlineState()
    for child in token.children or []:
        kind = child.type
        if kind in ("text", "text_special", "code_inline"):
            state.add(child.content)
        elif kind in ("softbreak", "hardbreak"):
            state.add("\n")
        elif kind.endswith(("_open", "_close")) and kind.rsplit("_", 1)[0] in _TOKEN_STYLE:
            flag = _TOKEN_STYLE[kind.rsplit("_", 1)[0]]
            state.toggle(flag, opening=kind.endswith("_open"))
        elif kind == "html_inline":
            match = _HTML_TAG_RE.match(child.content)
            if match is None:
                continue
            tag = match.group(2).lower()
            if tag == "br":
                state.add("\n")
            elif tag in INLINE_TAG_STYLE:
                state.toggle(INLINE_TAG_STYLE[tag], opening=match.group(1) is None)
        elif kind == "image":
            state.figures.append(child.content)
    return state


def _spans_of(token: Token) -> tuple[tuple[Span, ...], list[str]]:
    """Return the spans of one ``inline`` token, and the alt texts of its images."""
    state = _parse_inline(token)
    return strip_spans(merge_spans(state.spans)), state.figures


@dataclass
class _ListState:
    """One open list while walking the token stream."""

    ordered: bool
    next_number: int = 1
    item_number: int | None = None


class _BlockBuilder:
    """Collects blocks while the token stream is walked, tracking open lists and items."""

    def __init__(self) -> None:
        self.blocks: list[Block] = []
        self._lists: list[_ListState] = []
        self._item_pending = False
        # Per open list item: index in *blocks* of the block holding its first paragraph.
        self._item_blocks: list[int | None] = []

    def open_list(self, *, ordered: bool, start: int) -> None:
        self._lists.append(_ListState(ordered, next_number=start))

    def close_list(self) -> None:
        if self._lists:
            self._lists.pop()

    def open_item(self) -> None:
        self._item_pending = True
        self._item_blocks.append(None)
        if self._lists:
            current = self._lists[-1]
            current.item_number = current.next_number if current.ordered else None
            current.next_number += 1

    def close_item(self) -> None:
        if self._item_blocks:
            self._item_blocks.pop()

    def paragraph(self, spans: tuple[Span, ...], figures: list[str]) -> None:
        """Add a paragraph token's content: a list item, an item continuation or a paragraph."""
        if self._continues_item(spans, figures):
            # A further paragraph of the same item stays in the item (as a line break), so
            # the stored Markdown does not move it out of the list.
            first = self.blocks[-1]
            self.blocks[-1] = dataclasses.replace(
                first, spans=merge_spans([*first.spans, Span("\n"), *spans])
            )
        else:
            self.blocks.extend(Block("figure", (Span(alt),)) for alt in figures)
            if spans and self._lists and self._item_pending:
                current = self._lists[-1]
                self.blocks.append(
                    Block(
                        "list_item",
                        spans,
                        level=len(self._lists) - 1,
                        ordered=current.ordered,
                        number=current.item_number,
                    )
                )
                if self._item_blocks:
                    self._item_blocks[-1] = len(self.blocks) - 1
            elif spans:
                self.blocks.append(Block("paragraph", spans))
        self._item_pending = False

    def _continues_item(self, spans: tuple[Span, ...], figures: list[str]) -> bool:
        """``True`` if a paragraph is a further paragraph of the list item emitted last.

        Only when nothing was emitted since the item's first paragraph (a nested list in
        between would be reordered otherwise).
        """
        return (
            bool(spans)
            and not figures
            and not self._item_pending
            and bool(self._item_blocks)
            and self._item_blocks[-1] is not None
            and self._item_blocks[-1] == len(self.blocks) - 1
        )


def _table(tokens: list[Token], start: int) -> tuple[Block, int]:
    """Return the table block of the tokens from *start*, and the index of its ``table_close``."""
    rows: list[TableRow] = []
    cells: list[tuple[Span, ...]] = []
    index = start + 1
    while index < len(tokens) and tokens[index].type != "table_close":
        kind = tokens[index].type
        if kind == "tr_open":
            cells = []
        elif kind == "tr_close":
            rows.append(tuple(cells))
        elif kind == "inline":
            spans, _figures = _spans_of(tokens[index])
            cells.append(spans)
        index += 1
    return Block("table", rows=tuple(rows)), index


def parse_markdown(
    text: str, *, read_html_block: HtmlBlockReader = _plain_html_block
) -> FormattedDocument:
    """Return canonical Markdown *text* as the document it was rendered from.

    Args:
        text: The stored text, in the notation :func:`~.markdown_render.render_markdown` writes.
        read_html_block: Reads an HTML block of a notation that is not canonical; by default the
            block stays one plain paragraph.
    """
    tokens = _PARSER.parse(text)
    builder = _BlockBuilder()
    blocks = builder.blocks
    index = 0
    while index < len(tokens):
        token = tokens[index]
        kind = token.type
        if kind in ("bullet_list_open", "ordered_list_open"):
            ordered = kind == "ordered_list_open"
            start = int(token.attrs.get("start", 1)) if ordered else 1
            builder.open_list(ordered=ordered, start=start)
        elif kind in ("bullet_list_close", "ordered_list_close"):
            builder.close_list()
        elif kind == "list_item_open":
            builder.open_item()
        elif kind == "list_item_close":
            builder.close_item()
        elif kind == "heading_open":
            spans, figures = _spans_of(tokens[index + 1])
            blocks.extend(Block("figure", (Span(alt),)) for alt in figures)
            blocks.append(Block("heading", spans, level=int(token.tag[1:])))
            index += 2
        elif kind == "paragraph_open":
            builder.paragraph(*_spans_of(tokens[index + 1]))
            index += 2
        elif kind == "table_open":
            block, index = _table(tokens, index)
            blocks.append(block)
        elif kind == "html_block":
            blocks.extend(read_html_block(token.content))
        elif kind in ("fence", "code_block"):
            content = token.content.strip("\n")
            if content.strip():
                blocks.append(Block("paragraph", (Span(content),)))
        index += 1
    return FormattedDocument(compact_list_numbers(tuple(blocks)))
