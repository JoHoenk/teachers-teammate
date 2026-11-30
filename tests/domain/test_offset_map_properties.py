"""Property tests for the offset map: replaced runs, and the diff of two texts.

The map of replaced runs is the inverse of the anonymiser's restore: a placeholder stands where a
word stood, and a position must come back to where it was.  Only the words that were replaced lose
their position, and there every offset of the run comes back to the run's start.

The map of two texts is made from their word diff: what the diff calls changed is a run, and what
both texts share keeps its characters, so a position leaves a shared stretch where it entered it,
in the same order, and widens only inside a change.
"""

from __future__ import annotations

from hypothesis import given, strategies as st

from teachers_teammate.domain.offset_map import OffsetMap

from tests._properties import WORD, word_edits

#: What a replaced run becomes: one stand-in per anonymised expression.
STAND_IN = "[NAME]"


@st.composite
def replaced_runs(draw: st.DrawFn) -> tuple[OffsetMap, str, str]:
    """Draw a map of a text whose runs were replaced, plus the text before and after.

    The runs are the whole words that a placeholder took, the pieces are joined without a
    separator, so a run's span in both texts is exactly the one the map records.
    """
    old_parts: list[str] = []
    new_parts: list[str] = []
    runs: list[tuple[int, int, int, int]] = []
    old_at = new_at = 0
    for _ in range(draw(st.integers(max_value=6))):
        word = draw(WORD)
        old_parts.append(word)
        if draw(st.booleans()):
            runs.append((old_at, old_at + len(word), new_at, new_at + len(STAND_IN)))
            new_parts.append(STAND_IN)
            new_at += len(STAND_IN)
        else:
            new_parts.append(word)
            new_at += len(word)
        old_at += len(word)
    return OffsetMap.of_runs(runs), "".join(old_parts), "".join(new_parts)


@given(drawn=replaced_runs())
def test_a_position_outside_a_replaced_run_comes_back_to_itself(
    drawn: tuple[OffsetMap, str, str],
) -> None:
    """
    Given  a text with runs replaced by a stand-in, and the map that records the runs
    When   every position outside a replaced run is moved into the new text and back
    Then   it is the position it was
    """
    offset_map, old, new = drawn
    for offset in range(len(old) + 1):
        if any(run[0] <= offset < run[1] for run in offset_map.runs):
            continue
        moved = offset_map.start(offset)
        assert 0 <= moved <= len(new)
        assert offset_map.back(moved) == offset


@given(drawn=replaced_runs())
def test_a_position_inside_a_replaced_run_comes_back_to_its_start(
    drawn: tuple[OffsetMap, str, str],
) -> None:
    """
    Given  a text with runs replaced by a stand-in, and the map that records the runs
    When   every position inside a replaced run is moved into the new text and back
    Then   it is the start of the run: the words that stood there are gone
    """
    offset_map, _old, _new = drawn
    for old_start, old_end, _new_start, _new_end in offset_map.runs:
        for offset in range(old_start, old_end):
            assert offset_map.back(offset_map.start(offset)) == old_start


@given(pair=word_edits())
def test_every_position_of_a_diffed_text_lands_in_the_other_in_order(
    pair: tuple[str, str],
) -> None:
    """
    Given  two texts that differ by whole words
    When   every position of the first is carried over as a start and as an end
    Then   it lands inside the other text, a start never passes its end, and neither moves back
    """
    text, other = pair
    offset_map = OffsetMap.between(text, other)

    starts = [offset_map.start(offset) for offset in range(len(text) + 1)]
    ends = [offset_map.end(offset) for offset in range(len(text) + 1)]

    assert all(0 <= at <= len(other) for at in starts)
    assert all(0 <= at <= len(other) for at in ends)
    assert starts == sorted(starts)
    assert ends == sorted(ends)
    assert all(starts[offset] <= ends[offset] for offset in range(len(text) + 1))


@given(pair=word_edits())
def test_a_character_both_texts_share_is_carried_to_the_same_character(
    pair: tuple[str, str],
) -> None:
    """
    Given  two texts that differ by whole words
    When   a character outside the stretches they changed is carried over
    Then   it ends on the same character of the other text, which is what a run does not do
    """
    text, other = pair
    offset_map = OffsetMap.between(text, other)
    changed = {
        at
        for old_start, old_end, _new_start, _new_end in offset_map.runs
        for at in range(old_start, old_end)
    }

    for at in range(len(text)):
        if at in changed or at + 1 in changed:
            continue
        assert other[offset_map.end(at + 1) - 1] == text[at]


@given(pair=word_edits())
def test_a_changed_stretch_is_widened_to_what_replaced_it(pair: tuple[str, str]) -> None:
    """
    Given  two texts that differ by whole words
    When   every position of a changed stretch is carried over as a start and as an end
    Then   it begins where the replacement begins and ends where it ends
    """
    text, other = pair
    offset_map = OffsetMap.between(text, other)

    for old_start, old_end, new_start, new_end in offset_map.runs:
        for offset in range(old_start, old_end):
            assert (offset_map.start(offset), offset_map.end(offset)) == (new_start, new_end)


@given(pair=word_edits())
def test_a_position_where_words_were_put_in_stays_before_them(pair: tuple[str, str]) -> None:
    """
    Given  two texts that differ by whole words
    When   a position where the other text put words in is carried over as a start and an end
    Then   both stand before the words put in, and come back to the position
    """
    text, other = pair
    offset_map = OffsetMap.between(text, other)

    for old_start, old_end, new_start, _new_end in offset_map.runs:
        if old_start == old_end:
            assert (offset_map.start(old_start), offset_map.end(old_start)) == (
                new_start,
                new_start,
            )
            assert offset_map.back(new_start) == old_start
