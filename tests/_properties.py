"""The examples the property tests draw from.

``word_diff`` anchors a review on a plain text, the offset maps move a position through one, and
the chunking and the sentence split cover one; the properties over all of them hold over plain
texts.  The strategies here make such a text out of words the tokenizer keeps whole, joined by one
space, and a pair of a raw text and a corrected one that differs from it by whole words.

``markdown_documents`` draws the documents the canonical notation holds, so rendering one and
reading the notation back is a round trip.

``OCR_ENGINES`` draws an engine the app offers, with the model and the server address a run would
read it with, so a property holds over every engine's declared facts.

``MESSAGES`` draws a message of any key, with data of every kind one carries, so what a store
writes of a message and reads back is a round trip.
"""

from __future__ import annotations

import hypothesis.strategies as st

from teachers_teammate.domain.formatted_text import Block, FormattedDocument, Span, Style
from teachers_teammate.domain.ocr_engines import ENGINES
from teachers_teammate.messages import Arg, Message, MessageKey

#: One word of a plain text: letters, optionally followed by one mark of punctuation.
WORD = st.from_regex(r"[A-Za-zÄÖÜäöüß]{1,8}[.,!?]?", fullmatch=True)

#: The words of a text, in order.
WORDS = st.lists(WORD, max_size=12)

#: A plain text: its words, joined by one space.
PLAIN = WORDS.map(" ".join)

#: What becomes of one word of the raw text in the corrected one.
_ACTION = st.sampled_from(["keep", "replace", "insert", "drop"])


@st.composite
def word_replacements(draw: st.DrawFn) -> tuple[str, str]:
    """Draw a raw text and a corrected text whose words stand one to one in it.

    A word is either kept or replaced, so the two texts have the same layout: the hunks applied
    to the raw text must give the corrected one character for character.
    """
    raw: list[str] = []
    corrected: list[str] = []
    for _ in range(draw(st.integers(max_value=12))):
        word = draw(WORD)
        raw.append(word)
        corrected.append(word if draw(st.booleans()) else draw(WORD))
    return " ".join(raw), " ".join(corrected)


@st.composite
def word_edits(draw: st.DrawFn) -> tuple[str, str]:
    """Draw a raw text and a corrected text that differs from it by whole words.

    A word is kept, replaced, followed by a new one, or gone; the two texts are joined by one
    space each, so a dropped word leaves the layout to the diff as well.
    """
    raw: list[str] = []
    corrected: list[str] = []
    for _ in range(draw(st.integers(max_value=12))):
        word = draw(WORD)
        raw.append(word)
        action = draw(_ACTION)
        if action == "keep":
            corrected.append(word)
        elif action == "replace":
            corrected.append(draw(WORD))
        elif action == "insert":
            corrected.extend((word, draw(WORD)))
    return " ".join(raw), " ".join(corrected)


# ── Documents in the canonical Markdown notation ─────────────────────────────

#: What a block's words are drawn from: the characters Markdown reads as markup, so the escapes
#: and the inline tags a rendered document carries are drawn from as well.
MARKDOWN_CHARS = "abZ*_~<>[]()!#\\`&|,;:?-'\"€„“"

#: One word of a block: never a blank, so it splits no line and pads none.
_BLOCK_WORD = st.text(alphabet=MARKDOWN_CHARS, min_size=1, max_size=4)

#: One line of a block: words joined by one space, with no blank at either end.
_LINE = st.lists(_BLOCK_WORD, min_size=1, max_size=3).map(" ".join)

#: One run of a block's text: lines joined by a line break, never by a blank line.
RUN = st.lists(_LINE, min_size=1, max_size=2).map("\n".join)

#: A run of one line: a heading's text, a table cell's.
SINGLE_LINE = _LINE

#: A figure's alt text: one line, and none of what the notation cannot write between its brackets
#: (no bracket, no backslash).
ALT = st.lists(
    st.text(alphabet="abZ*_~.,?!-'€„“", min_size=1, max_size=4), min_size=1, max_size=3
).map(" ".join)

#: The styles a canonical document carries, combinations included.
STYLES = st.sampled_from(
    [
        Style.NONE,
        Style.BOLD,
        Style.ITALIC,
        Style.STRIKE,
        Style.UNDERLINE,
        Style.SUPERSCRIPT,
        Style.SUBSCRIPT,
        Style.BOLD | Style.ITALIC,
        Style.STRIKE | Style.BOLD,
    ]
)


@st.composite
def styled_runs(
    draw: st.DrawFn, *, texts: st.SearchStrategy[str] = RUN, max_size: int = 4
) -> tuple[Span, ...]:
    """Draw the spans of one block: no blank at an edge, and no two neighbours in one style.

    A renderer writes a styled run's edge blanks outside its markers, so a document that has none
    is the shape both the renderer and the parser give back.
    """
    spans: list[Span] = []
    for _ in range(draw(st.integers(min_value=1, max_value=max_size))):
        style = draw(STYLES)
        if spans and spans[-1].style == style:
            style = Style.BOLD if style == Style.NONE else Style.NONE
        spans.append(Span(draw(texts), style))
    return tuple(spans)


#: The block kinds the canonical notation holds, in the order a test draws one.
_BLOCK_KINDS = st.sampled_from(["paragraph", "heading", "list_item", "table", "figure"])


@st.composite
def markdown_documents(draw: st.DrawFn) -> FormattedDocument:
    """Draw a document the canonical notation holds, every block kind included.

    A list item nests at most one level deeper than an open item, since a deeper one without a
    parent reads as indented code; a table has rows of one width, since the notation pads a
    shorter one; and a table cell is one line, since the notation writes a line break as a tag.
    """
    blocks: list[Block] = []
    level = -1  # no list item is open: the first one is at the top level
    for _ in range(draw(st.integers(min_value=1, max_value=5))):
        kind = draw(_BLOCK_KINDS)
        if kind == "list_item":
            level = draw(st.integers(min_value=0, max_value=min(level + 1, 2)))
            blocks.append(
                Block(
                    "list_item",
                    draw(styled_runs()),
                    level=level,
                    ordered=draw(st.booleans()),
                )
            )
            continue
        level = -1
        if kind == "paragraph":
            blocks.append(Block("paragraph", draw(styled_runs())))
        elif kind == "heading":
            blocks.append(
                Block(
                    "heading",
                    draw(styled_runs(texts=SINGLE_LINE)),
                    level=draw(st.integers(min_value=1, max_value=6)),
                )
            )
        elif kind == "figure":
            blocks.append(Block("figure", (Span(draw(ALT)),)))
        else:
            width = draw(st.integers(min_value=1, max_value=3))
            rows = tuple(
                tuple(draw(styled_runs(texts=SINGLE_LINE, max_size=2)) for _ in range(width))
                for _ in range(draw(st.integers(min_value=1, max_value=3)))
            )
            blocks.append(Block("table", rows=rows))
    return FormattedDocument(tuple(blocks))


# ── The OCR engines the app offers ───────────────────────────────────────────

#: An engine the app offers, by id (``domain/ocr_engines.py``).
OCR_ENGINES = st.sampled_from(sorted(ENGINES))

#: The model a run reads pages with: none, one on the teacher's server, one on Ollama's.
OCR_MODELS = st.sampled_from(["", "llava:11b", "gpt-oss:120b-cloud"])

#: The server a run asks: this computer, one on the school's network, and Ollama's own.
OLLAMA_ADDRESSES = st.sampled_from(
    ["http://127.0.0.1:11434", "http://192.168.1.5:11434", "https://ollama.com"]
)


# ── The messages a store keeps ───────────────────────────────────────────────

#: The whole numbers, sizes and counts a message carries.
_COUNTS = st.integers(min_value=-1_000, max_value=1_000_000)

#: The seconds, temperatures and factors a message carries.
_REALS = st.floats(allow_nan=False, allow_infinity=False, width=32)

#: The own words of an error the app did not write.
_TEXTS = st.text(max_size=20)


def messages(depth: int = 2) -> st.SearchStrategy[Message]:
    """Draw a message of any key, with the data of every kind a key may carry.

    A key's data is not the key's: a message is drawn with arguments of every kind, so the codec
    is asked about nested messages, lists of them and plain values alike.
    """
    value: st.SearchStrategy[Arg] = st.one_of(
        _TEXTS, _COUNTS, _REALS, st.none(), messages(depth - 1) if depth else st.nothing()
    )
    if depth:
        value = st.one_of(value, st.tuples(messages(depth - 1), messages(depth - 1)))
    keys = st.sampled_from(sorted(MessageKey))
    return st.builds(
        Message,
        key=keys,
        args=st.dictionaries(
            st.sampled_from(["text", "name", "reason", "page", "seconds"]), value, max_size=3
        ),
    )


#: A message of any key: what a store writes and reads back.
MESSAGES = messages()
