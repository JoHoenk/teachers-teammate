"""Unit tests for the offset map: replaced runs, and the diff of two texts (``domain/offset_map.py``)."""

from __future__ import annotations

from teachers_teammate.domain.offset_map import OffsetMap


def _map(*runs: tuple[int, int, int, int]) -> OffsetMap:
    """Return an offset map of *runs*."""
    return OffsetMap.of_runs(runs)


def test_a_position_before_a_run_does_not_move() -> None:
    """
    Given  a text whose run 5..10 grew by three characters
    When   a position before that run is carried over
    Then   it stays where it was
    """
    offsets = _map((5, 10, 5, 13))

    assert (offsets.start(2), offsets.end(2)) == (2, 2)


def test_a_position_after_a_growing_run_moves_by_the_difference() -> None:
    """
    Given  a text whose run 5..10 grew by three characters
    When   a position after that run is carried over
    Then   it moves by the three characters the run gained
    """
    offsets = _map((5, 10, 5, 13))

    assert (offsets.start(12), offsets.end(12)) == (15, 15)


def test_a_position_after_a_shrinking_run_moves_back() -> None:
    """
    Given  a text whose run 5..10 shrank by four characters
    When   a position after that run is carried over
    Then   it moves back by the four characters the run lost
    """
    offsets = _map((5, 10, 5, 6))

    assert (offsets.start(12), offsets.end(12)) == (8, 8)


def test_a_position_inside_a_run_widens_to_the_replacement() -> None:
    """
    Given  a text whose run 5..10 became 5..13
    When   a position inside that run is carried over
    Then   it begins at the replacement's start and ends at its end
    """
    offsets = _map((5, 10, 5, 13))

    assert (offsets.start(7), offsets.end(7)) == (5, 13)


def test_a_position_at_a_runs_end_is_already_past_it() -> None:
    """
    Given  a text whose run 5..10 grew by three characters
    When   the position at the run's end is carried over
    Then   it is past the run, so it moves by the difference and stays zero-width
    """
    offsets = _map((5, 10, 5, 13))

    assert (offsets.start(10), offsets.end(10)) == (13, 13)


def test_several_runs_add_up() -> None:
    """
    Given  a text with two replaced runs, one growing and one shrinking
    When   a position after both is carried over
    Then   it moves by the sum of both differences
    """
    offsets = _map((2, 4, 2, 8), (10, 14, 14, 15))

    assert (offsets.start(20), offsets.end(20)) == (21, 21)


def test_an_empty_map_moves_nothing() -> None:
    """
    Given  a text nothing was replaced in
    When   a position is carried over
    Then   it stays where it was
    """
    offsets = OffsetMap()

    assert (offsets.start(3), offsets.end(9)) == (3, 9)


def test_a_span_that_ends_where_a_run_begins_stops_before_the_replacement() -> None:
    """
    Given  a text whose run 13..23 became 13..24 (a placeholder replaced by a longer name)
    When   a span that ends exactly where the run begins is carried over
    Then   it ends before the replacement, and a span that begins there begins at its start
    """
    offsets = _map((13, 23, 13, 24))

    assert offsets.end(13) == 13
    assert offsets.start(13) == 13


def test_a_span_that_ends_inside_a_run_still_covers_the_whole_replacement() -> None:
    """
    Given  a text whose run 13..23 became 13..24
    When   a span that ends one character into the run is carried over
    Then   it ends at the replacement's end
    """
    offsets = _map((13, 23, 13, 24))

    assert offsets.end(14) == 24


def test_positions_between_many_runs_add_up_the_runs_before_them() -> None:
    """
    Given  a text with three replaced runs, each longer than the placeholder it replaced
    When   positions between and after the runs are carried over
    Then   each moves by the runs that end at or before it, and no more
    """
    offsets = _map((2, 4, 2, 5), (10, 12, 11, 15), (20, 22, 23, 26))

    assert [offsets.start(at) for at in (0, 4, 9, 12, 19, 22, 30)] == [0, 5, 10, 15, 22, 26, 34]
    assert [offsets.end(at) for at in (0, 4, 10, 12, 20, 22, 30)] == [0, 5, 11, 15, 23, 26, 34]


def test_a_position_in_the_new_text_goes_back_to_where_its_run_began() -> None:
    """
    Given  a text whose run 5..10 grew to 5..13
    When   positions of the new text are carried back
    Then   the one inside the replacement is the run's start, the ones outside keep their shift
    """
    offsets = _map((5, 10, 5, 13))

    assert [offsets.back(at) for at in (2, 7, 13, 16)] == [2, 5, 10, 13]


def test_carrying_a_position_over_and_back_gives_it_again() -> None:
    """
    Given  a text with three replaced runs
    When   every second position of it is carried over and back
    Then   it stands where it stood, except where a replacement took its place
    """
    offsets = _map((2, 4, 2, 5), (10, 12, 11, 15), (20, 22, 23, 26))

    outside = [at for at in range(0, 40) if not any(run[0] <= at < run[1] for run in offsets.runs)]

    assert all(offsets.back(offsets.start(at)) == at for at in outside)


def test_a_map_of_two_texts_records_what_changed_between_them() -> None:
    """
    Given  a text and the text that was made of it by replacing one word
    When   the map of the two is built
    Then   the changed word is the one run, spanning the word in both texts
    """
    mapped = OffsetMap.between("Der bunte Hund", "Der braune Hund")

    assert mapped.runs == ((4, 9, 4, 10),)


def test_a_map_of_two_texts_counts_the_layout_the_word_diff_calls_equal() -> None:
    """
    Given  two texts that differ by a collapsed double space and by one word
    When   offsets after the collapse are carried over
    Then   they move by the space that is gone, which the hunks alone do not know
    """
    text = "Er gehte heim.  Der Hund bellt."
    other = "Er ging heim. Der Hund bellt."

    mapped = OffsetMap.between(text, other)

    assert mapped.start(text.index("Der")) == other.index("Der")
    assert mapped.start(text.index("bellt")) == other.index("bellt")
    assert mapped.end(len(text)) == len(other)


def test_a_map_of_two_texts_widens_an_offset_inside_a_changed_stretch() -> None:
    """
    Given  a word that the other text spells differently
    When   an offset inside it is carried over as the start and as the end of a span
    Then   the start goes before what replaced the word and the end after it
    """
    mapped = OffsetMap.between("Der bunte Hund", "Der braune Hund")

    assert mapped.start(6) == 4
    assert mapped.end(6) == 10


def test_a_map_of_two_texts_puts_an_insertion_point_in_a_re_spaced_gap_at_its_edge() -> None:
    """
    Given  a gap of two spaces that the other text has as one
    When   the offset between the two spaces is carried over
    Then   it lands at an edge of the one space, not beyond it
    """
    text = "Der  bellt"
    other = "Der bellt"

    assert OffsetMap.between(text, other).start(4) in (3, 4)


def test_a_map_of_two_texts_puts_a_position_at_an_inserted_word_before_it() -> None:
    """
    Given  a text and the same text with a word put in the middle
    When   the position where the word was put in is carried over as a start and as an end
    Then   both stand before the inserted word: it goes with the words that follow it, so a span
           that ends there leaves it out and a span that begins there takes it in
    """
    text = "Der bellt"
    other = "Der böse bellt"

    mapped = OffsetMap.between(text, other)

    assert (mapped.start(4), mapped.end(4)) == (4, 4)
    assert other[mapped.start(4) : mapped.end(len(text))] == "böse bellt"


def test_a_map_of_two_texts_puts_a_word_inserted_at_the_start_before_the_text() -> None:
    """
    Given  a text and the same text with a word put in front of it
    When   the start of the text is carried over
    Then   it stands at the start of the other text, so the whole text takes the word in
    """
    mapped = OffsetMap.between("Hund bellt", "Der Hund bellt")

    assert (mapped.start(0), mapped.end(0)) == (0, 0)


def test_a_map_of_two_texts_keeps_a_zero_width_span_where_a_change_begins() -> None:
    """
    Given  a text whose first word the other text spells differently
    When   the zero-width span at the beginning of that word is carried over
    Then   it stays at the beginning, instead of widening over the replacement
    """
    mapped = OffsetMap.between("bunte Hund", "braune Hund")

    assert (mapped.start(0), mapped.end(0)) == (0, 0)


def test_a_map_of_two_texts_puts_the_end_of_the_text_at_the_end_of_the_other() -> None:
    """
    Given  a text whose last word grew in the other one
    When   the position at the end of the text is carried over
    Then   it stands at the end of the other text, as it does after any run
    """
    text = "Der Hund bellt"
    other = "Der Hund bellte laut"

    mapped = OffsetMap.between(text, other)

    assert (mapped.start(len(text)), mapped.end(len(text))) == (len(other), len(other))
