"""The rule that turns a plain-position edit into an edit of a formatted document."""

from __future__ import annotations

import pytest

from teachers_teammate.domain.document_edits import apply_edits
from teachers_teammate.domain.formatted_text import Block, FormattedDocument, Span, Style
from teachers_teammate.domain.proofreading.text_edits import TextEdit


def _paragraph(*spans: Span) -> FormattedDocument:
    """Return a document of one paragraph made of *spans*."""
    return FormattedDocument((Block("paragraph", spans),))


def _spans(doc: FormattedDocument) -> list[tuple[str, str]]:
    """Return the runs of *doc*'s first block: their words and the name of their style."""
    return [(span.text, span.style.name) for span in doc.blocks[0].spans]


def test_a_replacement_takes_the_style_of_the_run_it_replaces() -> None:
    """
    Given  a paragraph with a bold run
    When   a word of that run is replaced
    Then   the new word is bold too
    """
    doc = _paragraph(Span("Eins "), Span("zwei", Style.BOLD), Span(" drei"))

    result = apply_edits(doc, [TextEdit(5, 9, "vier")])

    assert _spans(result) == [("Eins ", "NONE"), ("vier", "BOLD"), (" drei", "NONE")]


def test_a_replacement_across_two_styles_gets_none() -> None:
    """
    Given  a paragraph whose words carry different styles
    When   one edit replaces words of both
    Then   the new words are set in no style, as the shield's rule restores them
    """
    doc = _paragraph(Span("Eins "), Span("zwei", Style.BOLD), Span("drei", Style.ITALIC))

    result = apply_edits(doc, [TextEdit(5, 13, "vier")])

    assert _spans(result) == [("Eins vier", "NONE")]


def test_an_insertion_inside_a_run_takes_its_style() -> None:
    """
    Given  a bold word between two plain ones
    When   letters are inserted inside the bold word
    Then   they are bold, because both neighbours are the same run
    """
    doc = _paragraph(Span("Eins "), Span("zwei", Style.BOLD), Span(" drei"))

    result = apply_edits(doc, [TextEdit(7, 7, "und")])

    assert _spans(result) == [("Eins ", "NONE"), ("zwundei", "BOLD"), (" drei", "NONE")]


def test_an_insertion_at_the_edge_of_a_run_gets_none() -> None:
    """
    Given  a plain word followed by a bold one
    When   a word is inserted exactly between them
    Then   it is set in no style: the two neighbours do not share a run
    """
    doc = _paragraph(Span("Eins "), Span("zwei", Style.BOLD))

    result = apply_edits(doc, [TextEdit(5, 5, "und ")])

    assert _spans(result) == [("Eins und ", "NONE"), ("zwei", "BOLD")]


def test_a_deletion_takes_its_style_with_it() -> None:
    """
    Given  a crossed-out word between plain ones
    When   it is removed
    Then   nothing of its style is left behind
    """
    doc = _paragraph(Span("Eins "), Span("zwei", Style.STRIKE), Span(" drei"))

    result = apply_edits(doc, [TextEdit(5, 9, "")])

    assert _spans(result) == [("Eins  drei", "NONE")]


def test_an_edit_behind_the_last_word_of_a_block_stays_in_that_block() -> None:
    """
    Given  two paragraphs
    When   words are inserted at the plain offset where the first one ends
    Then   they belong to the first paragraph, not to the second
    """
    doc = FormattedDocument(
        (Block("paragraph", (Span("Eins"),)), Block("paragraph", (Span("Drei"),)))
    )

    result = apply_edits(doc, [TextEdit(4, 4, " zwei")])

    assert [block.text for block in result.blocks] == ["Eins zwei", "Drei"]


def _two_paragraphs() -> FormattedDocument:
    """Return two paragraphs, "Eins zwei" and "Drei vier"."""
    return FormattedDocument(
        (Block("paragraph", (Span("Eins zwei"),)), Block("paragraph", (Span("Drei vier"),)))
    )


def test_an_edit_over_a_gap_keeps_the_paragraphs() -> None:
    """
    Given  two paragraphs
    When   one edit covers the end of the first and the start of the second
    Then   the text goes into the first, and the words it covered in the second are gone
    """
    result = apply_edits(_two_paragraphs(), [TextEdit(4, 15, " drei")])

    assert [block.text for block in result.blocks] == ["Eins drei", " vier"]


def test_an_edit_that_carries_the_gap_writes_one_part_per_paragraph() -> None:
    """
    Given  two paragraphs
    When   one edit over both carries the blank line between them
    Then   each part lands in its own paragraph, so the two stay two
    """
    result = apply_edits(_two_paragraphs(), [TextEdit(4, 15, " drei\n\nund")])

    assert [block.text for block in result.blocks] == ["Eins drei", "und vier"]


def test_an_edit_over_two_list_items_keeps_both_items() -> None:
    """
    Given  a list of two items
    When   one edit covers the end of the first and the start of the second
    Then   the markers stay where they are, and the words covered are written again
    """
    doc = FormattedDocument(
        (Block("list_item", (Span("Eins"),)), Block("list_item", (Span("Zwei"),)))
    )

    result = apply_edits(doc, [TextEdit(3, 11, "ns")])

    assert [block.text for block in result.blocks] == ["Ens", "ei"]


def test_an_edit_over_a_table_separator_stays_in_the_first_cell() -> None:
    """
    Given  a table row of two cells
    When   one edit covers both cells
    Then   the text goes into the first cell, and the cell it covered is emptied
    """
    doc = FormattedDocument((Block("table", rows=(((Span("Hund"),), (Span("bellt"),)),)),))

    result = apply_edits(doc, [TextEdit(0, 12, " bellt")])

    cells = [[span.text for span in cell] for cell in result.blocks[0].rows[0]]
    assert cells == [[" bellt"], []]


def test_an_edit_of_a_list_marker_is_not_applied() -> None:
    """
    Given  a list item whose plain text starts with its marker
    When   an edit addresses the marker
    Then   the document is unchanged: a marker is layout, not a word
    """
    doc = FormattedDocument((Block("list_item", (Span("Eins"),)),))

    result = apply_edits(doc, [TextEdit(0, 2, "")])

    assert result == doc


def test_a_table_keeps_its_cells() -> None:
    """
    Given  a table with two rows of two cells
    When   a word of the lower left cell is replaced
    Then   the rows and cells stay as they were, with the new word inside
    """
    doc = FormattedDocument(
        (
            Block(
                "table",
                rows=(((Span("a"),), (Span("b"),)), ((Span("c"),), (Span("d"),))),
            ),
        )
    )

    result = apply_edits(doc, [TextEdit(6, 7, "z")])

    assert [[span.text for cell in row for span in cell] for row in result.blocks[0].rows] == [
        ["a", "b"],
        ["z", "d"],
    ]


def test_no_edits_keep_the_document_as_it_is() -> None:
    """
    Given  a document of one styled paragraph
    When   no edit is applied
    Then   the document is the one it was
    """
    doc = _paragraph(Span("Eins "), Span("zwei", Style.BOLD))

    assert apply_edits(doc, []) == doc


def test_an_edit_outside_the_text_is_ignored() -> None:
    """
    Given  a document of one paragraph
    When   an edit points past its end
    Then   the document is unchanged instead of the edit landing somewhere else
    """
    doc = _paragraph(Span("Eins"))

    assert apply_edits(doc, [TextEdit(90, 99, "zwei")]) == doc


@pytest.mark.parametrize(
    ("edit", "expected"),
    [
        (TextEdit(5, 9, "drei"), "Eins drei"),
        (TextEdit(4, 4, " und"), "Eins und zwei"),
        (TextEdit(0, 5, ""), "zwei"),
        (TextEdit(9, 9, "!"), "Eins zwei!"),
    ],
)
def test_the_words_come_out_as_a_plain_edit_would(edit: TextEdit, expected: str) -> None:
    """
    Given  a plain paragraph and an edit of it
    When   the edit is applied to the document and to the text itself
    Then   both give the same words
    """
    doc = _paragraph(Span("Eins zwei"))

    result = apply_edits(doc, [edit])

    assert result.blocks[0].text == expected


def test_a_removal_that_takes_the_space_of_a_marker_removes_the_word() -> None:
    """
    Given  a list whose first item is one word
    When   an edit removes that word together with the space of the marker in front of it
    Then   the word is gone and the marker stays, as the window applies the edit
    """
    doc = FormattedDocument(
        (Block("list_item", (Span("Eins"),)), Block("list_item", (Span("Zwei"),)))
    )

    result = apply_edits(doc, [TextEdit(1, 6, "")])

    assert [block.text for block in result.blocks] == ["", "Zwei"]
