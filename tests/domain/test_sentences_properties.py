"""Property tests for the sentences of a page.

A sentence's span is what a note is anchored on, so the spans must cover the page's words: no word
outside a sentence, and none in two of them.
"""

from __future__ import annotations

from itertools import pairwise

from hypothesis import given

from teachers_teammate.domain.page_layout import sentences

from tests._properties import PLAIN


def _covered(spans: tuple[tuple[int, int], ...], length: int) -> set[int]:
    """Return the character offsets the *spans* cover."""
    covered: set[int] = set()
    for start, end in spans:
        assert 0 <= start < end <= length
        covered.update(range(start, end))
    return covered


@given(text=PLAIN)
def test_the_spans_are_in_order_disjoint_and_inside_the_text(text: str) -> None:
    """
    Given  a plain text
    When   its sentences are taken
    Then   every span lies inside the text, in order, and none overlaps another
    """
    spans = sentences(text)
    _covered(spans, len(text))
    for (_, end), (start, _) in pairwise(spans):
        assert start >= end


@given(text=PLAIN)
def test_every_word_is_in_a_sentence(text: str) -> None:
    """
    Given  a plain text
    When   its sentences are taken
    Then   no word of the text is left out — a span may carry the whitespace after it, and the
           spans do not overlap, so no word is in two sentences
    """
    spans = sentences(text)
    covered = _covered(spans, len(text))
    assert {offset for offset, char in enumerate(text) if not char.isspace()} <= covered
