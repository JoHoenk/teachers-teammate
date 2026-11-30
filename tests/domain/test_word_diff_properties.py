"""Property tests for the word diff: the hunks are the change, and nothing else.

A review is stored as hunks anchored on the raw text, so the diff must never lose a change or
invent one, and its spans must stay inside the two texts it read.  The properties hold over every
pair of a raw text and a corrected one that the strategies can draw.
"""

from __future__ import annotations

from hypothesis import given

from teachers_teammate.domain.proofreading.word_diff import Hunk, word_diff

from tests._properties import word_edits, word_replacements


def _applied(raw: str, hunks: tuple[Hunk, ...]) -> str:
    """Return *raw* with every hunk's correction in place of its span.

    An insertion has no text on the raw side to stand between, so where two pieces of the result
    would otherwise touch without whitespace, one space goes between them.
    """
    pieces: list[str] = []
    cursor = 0
    for hunk in hunks:
        pieces.append(raw[cursor : hunk.raw_start])
        pieces.append(hunk.corrected)
        cursor = hunk.raw_end
    pieces.append(raw[cursor:])
    applied = ""
    for piece in pieces:
        if applied and piece and not applied[-1].isspace() and not piece[0].isspace():
            applied += " "
        applied += piece
    return applied


@given(pair=word_replacements())
def test_the_hunks_applied_to_the_raw_text_give_the_corrected_text(
    pair: tuple[str, str],
) -> None:
    """
    Given  a raw text and a corrected text whose words stand one to one in it
    When   the word diff between them is applied to the raw text
    Then   the corrected text comes out character for character
    """
    raw, corrected = pair
    assert _applied(raw, word_diff(raw, corrected)) == corrected


@given(pair=word_edits())
def test_the_hunks_carry_every_change_and_leave_the_layout_alone(
    pair: tuple[str, str],
) -> None:
    """
    Given  a raw text and a corrected text that drops, replaces and inserts words
    When   the word diff between them is applied to the raw text
    Then   the words are the corrected ones, with only whitespace between them apart
    """
    raw, corrected = pair
    applied = _applied(raw, word_diff(raw, corrected))
    assert " ".join(applied.split()) == " ".join(corrected.split())


@given(pair=word_edits())
def test_every_hunk_is_inside_both_texts_in_order_and_disjoint(
    pair: tuple[str, str],
) -> None:
    """
    Given  a raw text and a corrected text that differs from it by whole words
    When   they are word-diffed
    Then   each hunk quotes exactly its span of both texts, and the spans are in order, disjoint
           and inside the text
    """
    raw, corrected = pair
    hunks = word_diff(raw, corrected)
    raw_end = corrected_end = 0
    for hunk in hunks:
        assert 0 <= hunk.raw_start <= hunk.raw_end <= len(raw)
        assert 0 <= hunk.corrected_start <= hunk.corrected_end <= len(corrected)
        assert hunk.raw_start >= raw_end
        assert hunk.corrected_start >= corrected_end
        raw_end, corrected_end = hunk.raw_end, hunk.corrected_end
        assert raw[hunk.raw_start : hunk.raw_end] == hunk.original
        assert corrected[hunk.corrected_start : hunk.corrected_end] == hunk.corrected
        assert (hunk.kind == "insert") == (not hunk.original)
        assert (hunk.kind == "delete") == (not hunk.corrected)
