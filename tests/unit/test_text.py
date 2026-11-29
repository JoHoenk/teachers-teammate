"""Unit tests for a text as one value (``domain/text.py``)."""

from __future__ import annotations

import pytest

from teachers_teammate.domain.proofreading.text_edits import TextEdit
from teachers_teammate.domain.text import Text
from teachers_teammate.infrastructure.ocr_formats import plain_text_of, text_of


@pytest.mark.unit
def test_a_plain_text_is_its_own_plain_form() -> None:
    """
    Given  a stored text in the plain notation
    When   it is read as one value
    Then   what is stored, the plain text and the notation say the same thing
    """
    text = text_of("Ich habe ein Hund gesehen.", "plain")

    assert text.source == "Ich habe ein Hund gesehen."
    assert text.plain == text.source
    assert text.format == "plain"
    assert text.document.blocks[0].text == text.source


@pytest.mark.unit
def test_a_markdown_text_says_where_its_offsets_are() -> None:
    """
    Given  a Markdown text with bold and crossed-out words
    When   it is read as one value
    Then   the plain form keeps the words and drops the marks, so an offset counts there
    """
    text = text_of("**Anna** schreibt ~~sch~~ schön", "markdown")

    assert text.source == "**Anna** schreibt ~~sch~~ schön"
    assert text.plain == "Anna schreibt sch schön"
    assert text.format == "markdown"


@pytest.mark.unit
def test_an_edit_of_a_plain_text_keeps_the_notation() -> None:
    """
    Given  a plain text
    When   a word is replaced through the value
    Then   the text and its plain form change, and it is still plain
    """
    text = text_of("Der Hund bellt.", "plain")

    edited = text.apply([TextEdit(4, 8, "Kater")])

    assert edited.source == "Der Kater bellt."
    assert edited.plain == "Der Kater bellt."
    assert edited.format == "plain"


@pytest.mark.unit
def test_a_replacement_in_bold_stays_bold() -> None:
    """
    Given  a Markdown text whose first word is bold
    When   that word is replaced through the value
    Then   the new word is bold too, and the rest of the line is untouched
    """
    text = text_of("**Anna** schreibt", "markdown")

    edited = text.apply([TextEdit(0, 4, "Erika")])

    assert edited.source == "**Erika** schreibt"
    assert edited.plain == "Erika schreibt"


@pytest.mark.unit
def test_an_insertion_between_two_marks_takes_no_style() -> None:
    """
    Given  a Markdown text with a bold word followed by an unstyled one
    When   a character is inserted between them
    Then   the character takes no style, and the two marks stay where they were
    """
    text = text_of("**Anna** schreibt", "markdown")

    edited = text.apply([TextEdit(4, 5, "")])

    assert edited.source == "**Anna**schreibt"


@pytest.mark.unit
def test_the_plain_form_of_an_edited_markdown_text_is_its_plain_text() -> None:
    """
    Given  a Markdown text with a table and a crossed-out word edited
    When   the edits are applied through the value
    Then   the plain form is what the parser makes of the new Markdown, so both agree
    """
    text = text_of("| a | b |\n| --- | --- |\n| ~~x~~ | y |", "markdown")

    edited = text.apply([TextEdit(0, 1, "A")])

    assert edited.plain == plain_text_of(edited.source, "markdown")
    assert "A" in edited.source
    assert edited.format == "markdown"


@pytest.mark.unit
def test_a_text_without_edits_is_the_same_text() -> None:
    """
    Given  a Markdown text
    When   an empty list of edits is applied
    Then   the value comes back unchanged
    """
    text = text_of("**Anna** schreibt", "markdown")

    assert text.apply([]) is text


@pytest.mark.unit
def test_applying_edits_twice_keeps_the_notation() -> None:
    """
    Given  a Markdown text edited once
    When   a second edit is made on the result
    Then   the notation is still there and the plain form follows the second edit
    """
    text = text_of("**Anna** schreibt ~~schön~~", "markdown")

    once = text.apply([TextEdit(0, 4, "Erika")])
    twice = once.apply([TextEdit(len("Erika schreibt "), len("Erika schreibt schön"), "")])

    assert twice.source.startswith("**Erika** schreibt")
    assert twice.plain == "Erika schreibt"
