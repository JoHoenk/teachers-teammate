"""The paragraphs the speed test proofreads: one per language, and the fallback.

The test's input is made up — no corpus text and no licence question — but it is a text a writing
model answers like a teacher's: about 150 words with the errors a class makes.
"""

from __future__ import annotations

from teachers_teammate.domain.speed_test_texts import (
    FALLBACK_LANGUAGE,
    TEST_PARAGRAPHS,
    sample_paragraph,
)

#: The languages the app writes for, as the settings name them.
LANGUAGES = ("English", "German", "French")


def test_every_language_the_app_writes_for_has_its_own_paragraph() -> None:
    """
    Given  the languages the app proofreads in
    When   the sample paragraph of each is asked for
    Then   each gives a paragraph of its own, in that language's own words
    """
    paragraphs = [sample_paragraph(language) for language in LANGUAGES]

    assert len(set(paragraphs)) == len(LANGUAGES)
    assert all(paragraph for paragraph in paragraphs)


def test_a_language_is_matched_without_regard_to_its_spelling() -> None:
    """
    Given  a language named in lower case and with spaces around it
    When   its sample paragraph is asked for
    Then   it is the same paragraph the settings' spelling gives
    """
    assert sample_paragraph("  german ") == sample_paragraph("German")


def test_a_language_without_a_paragraph_falls_back_to_english() -> None:
    """
    Given  a language the app has no test paragraph for, and no language at all
    When   both are asked for a sample paragraph
    Then   both give the fallback language's paragraph, so the test always has a text
    """
    fallback = TEST_PARAGRAPHS[FALLBACK_LANGUAGE]

    assert sample_paragraph("Klingon") == fallback
    assert sample_paragraph("") == fallback


def test_a_paragraph_is_a_text_with_words_to_correct() -> None:
    """
    Given  the English sample paragraph
    When   it is read as words
    Then   it is a paragraph of a teacher's length, so a writing model answers a full one
    """
    paragraph = sample_paragraph("English")

    assert 100 <= len(paragraph.split()) <= 200
    assert paragraph.count(".") >= 5
