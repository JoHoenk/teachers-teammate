"""Property tests for the plain map between a review's offsets and the document showing them.

The map is the one bridge between a review's offsets (plain text) and what a teacher clicks (a
:class:`QTextDocument`).  Its invariant is a round trip: a position that holds real text in the
plain text comes back as itself.
"""

from __future__ import annotations

from hypothesis import given, settings, strategies as st
from PySide6.QtGui import QTextDocument

from teachers_teammate.application.formatting import TextFormatter
from teachers_teammate.gui._formatted_text import render_html
from teachers_teammate.gui.check._plain_map import PlainMap

from tests._properties import WORDS

#: A stored Markdown text: paragraphs of words, which is what the walker has to reproduce.
MARKDOWN = st.lists(WORDS, max_size=3).map(
    lambda paragraphs: "\n\n".join(" ".join(words) + "." for words in paragraphs)
)


def _mapped(markdown: str) -> tuple[PlainMap, str]:
    """Return the map of *markdown* rendered into a Qt document, and its plain text."""
    document = QTextDocument()
    document.setHtml(render_html(TextFormatter.document(markdown, "markdown")))
    plain = TextFormatter.plain_text(markdown, "markdown")
    return PlainMap(document, plain), plain


@given(markdown=MARKDOWN)
@settings(max_examples=25, deadline=None)
def test_a_position_of_real_text_comes_back_to_its_offset(qapp, markdown: str) -> None:
    """
    Given  a stored Markdown text rendered into a Qt document
    When   every offset that holds real text is located in the document and mapped back
    Then   it is the offset it was, and the document reproduces the plain text
    """
    plain_map, plain = _mapped(markdown)
    assert plain_map.matches(plain)
    for offset, char in enumerate(plain):
        if char.isspace():
            continue
        assert plain_map.offset(plain_map.position(offset)) == offset
