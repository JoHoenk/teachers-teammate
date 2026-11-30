"""Property tests for splitting a text for a request's budget.

The pieces are what a proofreading request carries, so the one thing the split must not do is lose
or double a character: the pieces join back to the text.  A piece that is still too long holds no
space — a single word that no cut can make shorter.
"""

from __future__ import annotations

from hypothesis import given, strategies as st

from teachers_teammate.domain.text_chunks import split_for_budget

from tests._properties import PLAIN


@given(text=PLAIN, max_chars=st.integers(min_value=1, max_value=40))
def test_the_pieces_join_back_to_the_text(text: str, max_chars: int) -> None:
    """
    Given  a plain text and a budget of characters
    When   the text is split for that budget
    Then   the pieces and their separators give the text back
    """
    chunks = split_for_budget(text, max_chars, "plain")
    assert "".join(chunk.text + chunk.separator for chunk in chunks) == text


@given(text=PLAIN, max_chars=st.integers(min_value=1, max_value=40))
def test_a_piece_is_within_the_budget_unless_it_holds_no_break(text: str, max_chars: int) -> None:
    """
    Given  a plain text and a budget of characters
    When   the text is split for that budget
    Then   every piece fits the budget, or is one word too long to fit any
    """
    for chunk in split_for_budget(text, max_chars, "plain"):
        assert chunk.length <= max_chars or " " not in chunk.text


@given(text=PLAIN)
def test_a_text_within_the_budget_stays_whole(text: str) -> None:
    """
    Given  a plain text and a budget at least as long as the text
    When   the text is split for that budget
    Then   there is one piece, and it is the text
    """
    chunks = split_for_budget(text, len(text) + 1, "plain")
    assert [chunk.text for chunk in chunks] == [text]
