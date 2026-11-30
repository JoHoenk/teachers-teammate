"""Property tests for a review that fits its raw text.

A review is stored with character offsets into the raw text, and ``fits`` is what the readers of a
stored document check before they show it: an explanation on the wrong words is worse than none.
A review built from the word diff of a text always fits that text, and one whose quote drifted does
not.
"""

from __future__ import annotations

from hypothesis import given

from teachers_teammate.domain.proofreading.edits import EditPart
from teachers_teammate.domain.proofreading.review import (
    CorrectionReview,
    EditNote,
    fitted_review,
    fits,
)
from teachers_teammate.domain.proofreading.word_diff import word_diff

from tests._properties import word_edits


def _note(edit_id: int, part: EditPart) -> EditNote:
    """Return the edit *edit_id* with one hunk and one explanation."""
    return EditNote(
        id=edit_id,
        parts=(part,),
        sentences=(),
        category="grammar",
        explanation="Why.",
    )


def _review_of(raw: str, corrected: str) -> CorrectionReview:
    """Return the review of each hunk of the diff from *raw* to *corrected*, one edit each."""
    return CorrectionReview(
        edits=tuple(
            _note(
                index,
                EditPart(
                    raw_start=hunk.raw_start,
                    raw_end=hunk.raw_end,
                    original=raw[hunk.raw_start : hunk.raw_end],
                    corrected=hunk.corrected,
                ),
            )
            for index, hunk in enumerate(word_diff(raw, corrected), start=1)
        )
    )


@given(pair=word_edits())
def test_a_review_of_the_diff_fits_the_text_it_was_taken_from(pair: tuple[str, str]) -> None:
    """
    Given  a raw text and a corrected text that differs from it by whole words
    When   the hunks of their diff become the edits of a review
    Then   the review fits the raw text, and is kept as it is
    """
    raw, corrected = pair
    review = _review_of(raw, corrected)
    assert fits(review, raw)
    assert fitted_review(review, raw) is review


def test_a_quote_that_is_not_the_text_drops_the_review() -> None:
    """
    Given  a review whose edit quotes one character more than its span holds
    When   it is checked against the raw text
    Then   it does not fit, and is dropped
    """
    raw = "Weil er geht."
    review = CorrectionReview(edits=(_note(1, EditPart(6, 10, "gehtx", "ging")),))
    assert not fits(review, raw)
    assert fitted_review(review, raw) is None
