"""Property tests for the offset map of replaced runs.

The map is the inverse of the anonymiser's restore: a placeholder stands where a word stood, and
a position must come back to where it was.  Only the words that were replaced lose their position,
and there every offset of the run comes back to the run's start.
"""

from __future__ import annotations

from hypothesis import given, strategies as st

from teachers_teammate.domain.offset_map import OffsetMap

from tests._properties import WORD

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
    return OffsetMap(tuple(runs)), "".join(old_parts), "".join(new_parts)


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
