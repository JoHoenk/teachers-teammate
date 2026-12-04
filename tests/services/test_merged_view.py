"""Unit tests for the merge that every reader of a stored document goes through."""

from __future__ import annotations

from dataclasses import replace
import logging
from pathlib import Path

import pytest

from teachers_teammate.application import merged_view as merged_view_module
from teachers_teammate.domain.document_view import to_view
from teachers_teammate.application.merged_view import merged_view
from teachers_teammate.domain.proofreading.edits import edits
from teachers_teammate.domain.proofreading.review import CorrectionReview, edit_note
from teachers_teammate.domain.document_state import DocumentState, document_texts_of
from teachers_teammate.domain.text import Text

RAW = "Der bunte Hund bellt laut."
CORRECTED = "Der braune Hund bellt laut."
SOURCE = Path("/tmp/Anna.png")


def _review() -> CorrectionReview:
    """Return the review of :data:`RAW` against :data:`CORRECTED`."""
    return CorrectionReview(
        edits=(edit_note(edits(RAW, CORRECTED)[0], category="word_choice", explanation="Farbe."),)
    )


def _state(review: CorrectionReview | None) -> DocumentState:
    """Return a stored document whose proofreading carries *review*."""
    return DocumentState(
        schema_version=2,
        source_path=str(SOURCE),
        source_hash="abc123",
        text_format="plain",
        reading=RAW,
        answer_text=CORRECTED,
        answer_review=None if review is None else review.to_dict(),
        ocr_done=True,
        correction_done=True,
    )


def _wrong() -> CorrectionReview:
    """Return the review with every quoted word replaced by one the text does not hold."""
    review = _review()
    return replace(
        review,
        edits=tuple(
            replace(note, parts=tuple(replace(part, original="grüne") for part in note.parts))
            for note in review.edits
        ),
    )


@pytest.fixture(autouse=True)
def _fresh_log_memory() -> None:
    """Let every test see the first warning of its document again."""
    merged_view_module._warn_dropped.cache_clear()


def _merge(state: DocumentState, work=None):
    """Return the view of *state* as every reader gets it."""
    texts = document_texts_of(state, work, Text.parse)
    return merged_view(to_view(SOURCE, state, source_id=str(SOURCE.resolve())), state, texts)


def test_a_review_that_fits_the_transcription_is_kept() -> None:
    """
    Given  a stored review that quotes the words it points at
    When   the document is merged
    Then   the view carries the review
    """
    assert _merge(_state(_review())).answer_review == _review()


@pytest.mark.rule("A_Review_That_Does_Not_Fit_Is_Dropped")
def test_a_review_that_does_not_fit_is_dropped_with_one_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """
    Given  a stored review whose words are not at the offsets it points at
    When   the document is read three times, as the queue and the Check tab do
    Then   the review is dropped every time and the log names the document once
    """
    state = _state(_wrong())

    with caplog.at_level(logging.WARNING):
        views = [_merge(state) for _ in range(3)]

    assert [view.answer_review for view in views] == [None, None, None]
    assert caplog.text.count("Dropped the review of Anna.png") == 1


def test_a_document_without_a_review_says_nothing(caplog: pytest.LogCaptureFixture) -> None:
    """
    Given  a stored document that was corrected without a review
    When   it is merged
    Then   it has no review and nothing is logged
    """
    with caplog.at_level(logging.WARNING):
        view = _merge(_state(None))

    assert view.answer_review is None
    assert caplog.text == ""


MARKDOWN = "Sie schrieb \\*wichtig\\* in die \\_\\_\\_\\_ Zeile \\#1."
"""A Markdown reading whose escapes are literal characters in its plain text."""
MARKDOWN_PLAIN = "Sie schrieb *wichtig* in die ____ Zeile #1."
MARKDOWN_CORRECTED = "Sie schrieb \\*wichtig\\* in die erste Zeile \\#1."
"""The answer, in the notation of the reading: only the blank is filled in."""


def _markdown_state() -> DocumentState:
    """Return a stored Markdown document whose review quotes the plain text it was made from."""
    review = CorrectionReview(
        edits=(
            edit_note(
                edits(MARKDOWN_PLAIN, MARKDOWN_CORRECTED)[0],
                category="word_choice",
                explanation="Das Wort fehlt.",
            ),
        )
    )
    return DocumentState(
        schema_version=2,
        source_path=str(SOURCE),
        source_hash="abc123",
        reading=MARKDOWN,
        text_format="markdown",
        answer_text=MARKDOWN_CORRECTED,
        answer_review=review.to_dict(),
        ocr_done=True,
        correction_done=True,
    )


def test_a_review_of_a_markdown_text_with_escaped_characters_is_kept(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """
    Given  a Markdown reading whose plain text holds ``*``, ``_`` and ``#`` as characters
    When   the document is merged
    Then   the review is kept and quotes the plain text it was made from
    """
    with caplog.at_level(logging.WARNING):
        view = _merge(_markdown_state())

    assert view.answer_review is not None
    assert caplog.text == ""
