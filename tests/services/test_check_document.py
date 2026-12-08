"""Unit tests for checking one document (``application/documents/_check.py``)."""

from __future__ import annotations

from pathlib import Path

import pytest

from teachers_teammate.application.documents import (
    CheckDocument,
    ItemKind,
    SentKind,
    mark_for_cursor,
    sent_view_of,
)
from teachers_teammate.application.documents import _merged
from teachers_teammate.application.documents._check import PreprocessInfo, check_document_of
from teachers_teammate.domain.data_location import SentRecord, SentStatus
from teachers_teammate.domain.page_layout import ScanBox, shade
from teachers_teammate.domain.proofreading.edits import edits
from teachers_teammate.domain.proofreading.review import CorrectionReview, align, edit_note
from teachers_teammate.domain.stages import Stage
from teachers_teammate.domain.document_view import DocumentStateView, to_view
from teachers_teammate.domain.document_state import DocumentState, document_texts_of
from teachers_teammate.domain.text import Text
from teachers_teammate.messages import detail

RAW = "Der bunte Hund bellt laut."
CORRECTED = "Der braune Hund bellt laut."
SENT = "Der <PERSON_1> bellt laut."
"""What the anonymizer made of :data:`RAW` when the proofreading went out."""
SENT_MAP = {"<PERSON_1>": "bunten Hund"}
PREVIEW = "Der <PERSON_2> bellt laut."
"""What the anonymizer makes of the transcription now, in another numbering."""


def _review() -> CorrectionReview:
    """Return the review of :data:`RAW` against :data:`CORRECTED`."""
    return CorrectionReview(
        edits=(edit_note(edits(RAW, CORRECTED)[0], category="word_choice", explanation="Farbe."),)
    )


def _view(**overrides: object) -> DocumentStateView:
    """Return a stored document with a proofreading, as the state store hands it over."""
    fields: dict[str, object] = {
        "source_id": "/tmp/Anna.png",
        "name": "Anna.png",
        "preview_img": "/tmp/Anna_prepared.png",
        "transcription": RAW,
        "corrected": CORRECTED,
        "evaluation_text": "",
        "ocr_done": True,
        "correction_done": True,
        "evaluation_done": False,
        "original_img": "/tmp/Anna_original.png",
        "preprocess_steps": ("grayscale",),
        "text_format": "plain",
        "answer_review": _review(),
        "answer_warnings": (),
        "sent": {},
        "page_images": ("/tmp/Anna_prepared.png",),
        "original_images": ("/tmp/Anna_original.png",),
    }
    fields.update(overrides)
    return DocumentStateView(**fields)  # ty: ignore[invalid-argument-type]


def test_a_stored_document_carries_its_texts_and_its_items() -> None:
    """
    Given  a stored document with a proofreading and its review
    When   the Check tab's data is built
    Then   it has both texts, both plain texts, the aligned review and its items
    """
    doc = check_document_of(_view())

    assert doc.source_id == "/tmp/Anna.png"
    assert doc.name == "Anna.png"
    assert doc.transcription == RAW
    assert doc.corrected == CORRECTED
    assert doc.raw_plain == RAW
    assert doc.corrected_plain == CORRECTED
    assert doc.aligned is not None
    assert [item.kind for item in doc.items] == [ItemKind.CORRECTION]
    assert doc.has_proofreading is True


SOURCE = Path("/tmp/Anna.png")
MARKDOWN = "Sie schrieb \\*wichtig\\* in die \\_\\_\\_\\_ Zeile \\#1."
"""A Markdown reading whose escapes are literal characters in its plain text."""
MARKDOWN_PLAIN = "Sie schrieb *wichtig* in die ____ Zeile #1."
MARKDOWN_CORRECTED = "Sie schrieb \\*wichtig\\* in die erste Zeile \\#1."
"""The answer, in the notation of the reading: only the blank is filled in."""


def test_a_review_of_a_markdown_text_with_escaped_characters_reaches_the_items() -> None:
    """
    Given  a stored Markdown reading whose plain text holds ``*``, ``_`` and ``#``
    When   the Check tab's data is built from the merged view
    Then   the review is there, and its change is an explained item
    """
    review = CorrectionReview(
        edits=(
            edit_note(
                edits(MARKDOWN_PLAIN, MARKDOWN_CORRECTED)[0],
                category="word_choice",
                explanation="Das Wort fehlt.",
            ),
        )
    )
    state = DocumentState(
        schema_version=3,
        source_path=str(SOURCE),
        source_hash="abc123",
        reading=MARKDOWN,
        text_format="markdown",
        answer_text=MARKDOWN_CORRECTED,
        answer_review=review.to_dict(),
        ocr_done=True,
        correction_done=True,
    )

    texts = document_texts_of(state, None, Text.parse)
    doc = check_document_of(
        _merged.merged_view(to_view(SOURCE, state, source_id=str(SOURCE.resolve())), state, texts)
    )

    assert doc.aligned is not None
    assert [item.kind for item in doc.items] == [ItemKind.CORRECTION]


def test_a_document_without_a_proofreading_has_no_aligned_review() -> None:
    """
    Given  a stored document that was only recognized
    When   the Check tab's data is built
    Then   there is no proofreading, no aligned review and no item
    """
    doc = check_document_of(_view(corrected="", answer_review=None))

    assert doc.has_proofreading is False
    assert doc.aligned is None
    assert doc.items == ()


def test_a_proofreading_without_a_review_still_has_items() -> None:
    """
    Given  a stored document whose proofreading has no review
    When   the Check tab's data is built
    Then   the changes are items without explanation, not the teacher's own
    """
    doc = check_document_of(_view(answer_review=None))

    assert doc.aligned is not None
    assert [item.kind for item in doc.items] == [ItemKind.UNEXPLAINED]


def test_a_warning_makes_unknown_hunks_unexplained() -> None:
    """
    Given  a stored document whose review was reported incomplete
    When   the Check tab's data is built
    Then   a change the review does not know is a correction without explanation
    """
    doc = check_document_of(_view(answer_warnings=(detail("Die Erklärungen fehlen."),)))

    assert [item.kind for item in doc.items] == [ItemKind.CORRECTION]


def test_the_pages_and_the_originals_are_carried_in_page_order() -> None:
    """
    Given  a stored document with three prepared pages and the original of the first
    When   the Check tab's data is built
    Then   the scan has three pages and only the first has an original
    """
    doc = check_document_of(_view(page_images=("/tmp/a.png", "/tmp/b.png", "/tmp/c.png")))

    assert doc.pages == (Path("/tmp/a.png"), Path("/tmp/b.png"), Path("/tmp/c.png"))
    assert doc.original_pages == (Path("/tmp/Anna_original.png"), None, None)


def test_every_original_is_carried_in_page_order() -> None:
    """
    Given  a stored document with three prepared pages and three originals
    When   the Check tab's data is built
    Then   each page has its own original
    """
    doc = check_document_of(
        _view(
            page_images=("/tmp/a.png", "/tmp/b.png", "/tmp/c.png"),
            original_images=("/tmp/a_o.png", "/tmp/b_o.png", "/tmp/c_o.png"),
        )
    )

    assert doc.original_pages == (Path("/tmp/a_o.png"), Path("/tmp/b_o.png"), Path("/tmp/c_o.png"))


def test_a_page_without_a_kept_original_has_none() -> None:
    """
    Given  a stored document whose originals stop after the second page
    When   the Check tab's data is built
    Then   the third page has no original
    """
    doc = check_document_of(
        _view(
            page_images=("/tmp/a.png", "/tmp/b.png", "/tmp/c.png"),
            original_images=("/tmp/a_o.png", "/tmp/b_o.png"),
        )
    )

    assert doc.original_pages == (Path("/tmp/a_o.png"), Path("/tmp/b_o.png"), None)


def test_a_document_without_pages_has_none() -> None:
    """
    Given  a stored document with no preview image at all
    When   the Check tab's data is built
    Then   the scan has no page and no original
    """
    doc = check_document_of(_view(preview_img="", page_images=(), original_img=""))

    assert doc.pages == ()
    assert doc.original_pages == ()


def test_the_preparation_and_the_content_review_are_carried() -> None:
    """
    Given  a stored document with preprocessing steps and a content review
    When   the Check tab's data is built
    Then   both are there, and how the result was sent
    """
    sent = {"correction": SentStatus(SentRecord(privacy="v2|online|Mistral||0|eu"))}

    doc = check_document_of(_view(evaluation_text="Gut geschrieben.", sent=sent))

    assert doc.preprocess == PreprocessInfo("/tmp/Anna_original.png", ("grayscale",))
    assert doc.content_review == "Gut geschrieben."
    assert doc.sent == sent


def test_a_change_the_teacher_typed_is_their_own_and_not_the_machines() -> None:
    """
    Given  a stored document whose texts the teacher typed over, with the machine's own text
           still what the store holds
    When   the Check tab's data is built
    Then   the explained change is the model's, and the one the teacher typed is their own
    """
    doc = check_document_of(
        _view(
            transcription="Der bunte Hund bellt laut. Er lauft.",
            corrected="Der braune Hund bellt laut. Er läuft.",
            answer_text=CORRECTED,
        )
    )

    assert doc.answer_text == CORRECTED
    assert [item.kind for item in doc.items] == [ItemKind.CORRECTION, ItemKind.OWN]


def test_a_correction_the_teacher_undid_is_a_taken_out_item() -> None:
    """
    Given  a stored document whose proofread text was typed back to what the teacher wants
    When   the Check tab's data is built
    Then   the correction the review explains is a taken-out item
    """
    doc = check_document_of(_view(corrected=RAW))

    assert [item.kind for item in doc.items] == [ItemKind.TAKEN_OUT]


def test_a_markdown_document_is_aligned_on_its_plain_text() -> None:
    """
    Given  a stored document in Markdown whose review is anchored on the plain text
    When   the Check tab's data is built
    Then   the plain texts are the ones without marks, and the item is found
    """
    raw = "Der **bunte** Hund bellt."
    corrected = "Der **braune** Hund bellt."
    review = CorrectionReview(
        edits=(
            edit_note(
                edits("Der bunte Hund bellt.", "Der braune Hund bellt.")[0],
                category="word_choice",
                explanation="Farbe.",
            ),
        )
    )

    doc = check_document_of(
        _view(
            transcription=raw,
            corrected=corrected,
            text_format="markdown",
            answer_review=review,
        )
    )

    assert doc.text_format == "markdown"
    assert doc.raw_plain == "Der bunte Hund bellt."
    assert doc.corrected_plain == "Der braune Hund bellt."
    assert [item.kind for item in doc.items] == [ItemKind.CORRECTION]


def test_aligning_the_same_texts_twice_gives_the_same_review() -> None:
    """
    Given  the same stored document read twice
    When   the Check tab's data is built for each read
    Then   the second answer is the first one, so reopening a document does not re-diff it
    """
    first = check_document_of(_view())
    second = check_document_of(_view())

    assert first.aligned is second.aligned
    assert first.aligned == align(RAW, CORRECTED, _review())


def test_the_original_of_a_page_that_was_not_kept_is_none() -> None:
    """
    Given  a stored document whose preparation changed nothing
    When   the Check tab's data is built
    Then   the page has no original, and the steps say none were applied
    """
    doc = check_document_of(_view(original_img="", original_images=(), preprocess_steps=()))

    assert doc.original_pages == (None,)
    assert doc.preprocess == PreprocessInfo("", ())


# ── What the box of *What was read* holds ─────────────────────────────────


def _sent_doc(
    *, proofread: bool = True, hiding_on: bool = True, sent_text: str = "", map: bool = True
) -> CheckDocument:
    """Return the tab's data for a stored document and how its proofreading was sent."""
    return check_document_of(
        _view(
            corrected=CORRECTED if proofread else "",
            answer_review=_review() if proofread else None,
            correction_done=proofread,
            sent_text=sent_text,
            sent_map=dict(SENT_MAP) if map and sent_text else {},
            sent={
                Stage.CORRECTION: SentStatus(
                    SentRecord(provider="ollama", names_hidden=1, hiding_on=hiding_on)
                )
            }
            if proofread
            else {},
        )
    )


def test_a_stored_sent_text_comes_with_the_map_of_its_placeholders() -> None:
    """
    Given  a stored proofreading that went out with a name replaced
    When   the Check tab's data is built
    Then   it carries the text that was sent and the map of its placeholder
    """
    doc = _sent_doc(sent_text=SENT)

    assert doc.sent_text == SENT
    assert dict(doc.sent_map) == SENT_MAP


def test_the_box_holds_the_stored_string_and_not_a_remasked_copy() -> None:
    """
    Given  a proofreading stored with the text it was sent as, where the model read the name
    differently from the transcription and so a re-masking would miss it
    When   the box of *What was read* is asked what it shows with names hidden
    Then   it holds exactly the stored string, with the name that was found behind its chip
    """
    doc = _sent_doc(sent_text=SENT)

    sent = sent_view_of(doc, available=True, run_hides=True, hiding=True)

    assert sent.kind is SentKind.SENT
    assert sent.text == SENT
    assert sent.placeholders == ("<PERSON_1>",)
    assert dict(sent.names) == SENT_MAP


def test_the_box_holds_what_was_sent_when_nothing_was_found_to_hide() -> None:
    """
    Given  a proofreading stored with the text it was sent as, though no name was found in it,
           and a transcription the teacher has fixed since
    When   the box of *What was read* is asked what it shows with names hidden
    Then   it holds the string that was sent, not the transcription as it reads now
    """
    doc = _sent_doc(sent_text="Der alte Text.", map=False)

    sent = sent_view_of(doc, available=True, run_hides=True, hiding=True)

    assert sent.kind is SentKind.SENT
    assert sent.text == "Der alte Text."
    assert sent.placeholders == ()


@pytest.mark.parametrize(
    "case",
    [
        {"proofread": True, "hiding": True, "sent": SENT, "kind": SentKind.SENT, "text": SENT},
        {"proofread": True, "preview": True, "kind": SentKind.SENT, "text": PREVIEW},
        {"proofread": True, "kind": SentKind.WORKING},
        {"proofread": True, "hiding": False, "sent": SENT, "kind": SentKind.NAMES_SHOWN},
        {
            "proofread": True,
            "hiding_on": False,
            "preview": True,
            "kind": SentKind.SENT_HIDDEN_HERE,
            "text": PREVIEW,
        },
        {"proofread": True, "hiding_on": False, "hiding": False, "kind": SentKind.AS_WRITTEN},
        {"proofread": False, "preview": True, "kind": SentKind.WILL_BE_SENT, "text": PREVIEW},
        {"proofread": False, "kind": SentKind.WORKING},
        {"proofread": False, "hiding": False, "kind": SentKind.NAMES_SHOWN},
        {"proofread": False, "available": False, "kind": SentKind.UNAVAILABLE},
        {
            "proofread": False,
            "run_hides": False,
            "preview": True,
            "kind": SentKind.HIDDEN_HERE,
            "text": PREVIEW,
        },
        {"proofread": False, "run_hides": False, "kind": SentKind.WORKING},
        {"proofread": False, "run_hides": False, "hiding": False, "kind": SentKind.AS_WRITTEN},
        {
            "proofread": False,
            "run_hides": False,
            "available": False,
            "kind": SentKind.AS_WRITTEN,
        },
        {
            "proofread": True,
            "run_hides": False,
            "hiding": True,
            "sent": SENT,
            "kind": SentKind.SENT,
            "text": SENT,
        },
    ],
    ids=[
        "sent-nothing-hidden",
        "sent-without-its-text",
        "sent-without-its-text-working",
        "sent-but-names-shown",
        "sent-as-written-screen-hides",
        "sent-as-written-screen-shows-names",
        "not-sent-yet-the-preview",
        "not-sent-yet-working",
        "names-shown-hiding-off",
        "names-cannot-be-hidden",
        "run-does-not-hide-screen-does",
        "run-does-not-hide-screen-working",
        "run-does-not-hide-screen-shows-names",
        "run-does-not-hide-without-the-add-on",
        "stored-proofreading-beats-todays-setting",
    ],
)
def test_the_box_of_what_was_read_follows_one_rule(case: dict) -> None:
    """
    Given  a stored document, and what the window knows about hiding, the run included
    When   the box of *What was read* is asked what it shows
    Then   it holds the one text and names the one reason the rule gives for it
    """
    doc = _sent_doc(
        proofread=case.get("proofread", True),
        hiding_on=case.get("hiding_on", True),
        sent_text=case.get("sent", ""),
    )
    preview = (PREVIEW, {"<PERSON_2>": "bunte Hund"}) if case.get("preview") else None

    sent = sent_view_of(
        doc,
        available=case.get("available", True),
        run_hides=case.get("run_hides", True),
        hiding=case.get("hiding", True),
        preview=preview,
    )

    assert sent.kind is case["kind"]
    assert sent.text == case.get("text", RAW)


# ── Where the scan marks ──────────────────────────────────────────────────────

READ = "Der bunte Hund bellt laut."
"""The transcription as the recognition read it."""
FIXED = "Der bunte Hund bellt sehr laut."
"""The same reading after the teacher inserted a word."""


def _corners() -> tuple[tuple[float, float], ...]:
    """Return the four corners of one line, as fractions of the page."""
    return ((0.1, 0.1), (0.9, 0.1), (0.9, 0.2), (0.1, 0.2))


def _place(start: int, end: int, confidence: float, page: int = 0) -> ScanBox:
    """Return one placed line of the scan, standing on *start*..*end* of the reading."""
    return ScanBox(page=page, start=start, end=end, confidence=confidence, boxes=(_corners(),))


def _placed(*, transcription: str, **overrides: object) -> CheckDocument:
    """Return the Check tab's data for a reading placed in two lines, the second one barely read."""
    places = (_place(0, 14, 0.9), _place(14, 26, 0.4))
    return check_document_of(
        _view(transcription=transcription, reading=READ, reading_layout=places, **overrides)
    )


def test_the_places_are_the_stored_ones_when_nothing_was_fixed() -> None:
    """
    Given  a stored reading with its places, and no fix of it
    When   the Check tab's data is built
    Then   the places are the stored ones, unchanged
    """
    doc = _placed(transcription=READ)

    assert [(box.start, box.end) for box in doc.scan_boxes] == [(0, 14), (14, 26)]


def test_the_places_move_with_the_teacher_s_fix() -> None:
    """
    Given  a stored reading with its places, and a fix that inserted a word before the last line
    When   the Check tab's data is built
    Then   the line after the fix moved with it, and the line before it did not
    """
    doc = _placed(transcription=FIXED)

    assert [(box.start, box.end) for box in doc.scan_boxes] == [(0, 14), (14, 31)]


def test_without_places_the_scan_marks_nothing() -> None:
    """
    Given  a stored document whose reading was never placed
    When   a mark is asked for the cursor
    Then   there is none, and the window shows the page
    """
    doc = check_document_of(_view(transcription=READ))

    assert doc.scan_boxes == ()
    assert mark_for_cursor(doc, 6) is None


def test_the_cursor_marks_the_sentence_it_stands_in() -> None:
    """
    Given  a document whose two lines are placed, one sure and one barely read
    When   the mark is asked for an offset inside its one sentence
    Then   the mark holds the corners of both lines, shaded by how hard they were to read
    """
    mark = mark_for_cursor(_placed(transcription=READ), 6)

    assert mark is not None
    assert len(mark.polygons) == 2
    assert mark.confidence == pytest.approx(0.65)
    assert mark.shade == shade(0.65)


def test_a_stretch_no_sentence_closes_is_marked_by_the_line_it_stands_on() -> None:
    """
    Given  a transcription ending in a stretch no sentence mark closes, over two lines
    When   the mark is asked for a cursor inside that stretch
    Then   only the line the cursor stands on is marked, not the whole stretch
    """
    reading = f"{READ} Und noch\netwas dazu"
    opening = reading.index("Und noch")
    second = reading.index("etwas")
    doc = check_document_of(
        _view(
            transcription=reading,
            reading=reading,
            corrected=reading,
            reading_layout=(
                _place(0, 14, 0.9),
                _place(14, 26, 0.4),
                _place(opening, second, 0.5),
                _place(second, len(reading), 0.2),
            ),
        )
    )

    mark = mark_for_cursor(doc, opening + 2)

    assert mark is not None
    assert len(mark.polygons) == 1
    assert mark.confidence == pytest.approx(0.5)


def test_the_corrected_cursor_marks_the_sentence_it_came_from() -> None:
    """
    Given  a proofreading that changed the words of the transcription's one sentence
    When   the mark is asked for an offset of the corrected text
    Then   the sentence of the transcription that change stands in is marked
    """
    doc = _placed(transcription=READ, corrected="Der braune Hund bellt sehr laut.")

    mark = mark_for_cursor(doc, 6, corrected=True)

    assert mark is not None
    assert len(mark.polygons) == 2
    assert mark.confidence == pytest.approx(0.65)


def test_the_sentence_is_the_corrected_text_s_where_the_transcription_has_none() -> None:
    """
    Given  a transcription without full stops over three lines, and a proofreading that set them
    When   the mark is asked for a cursor on the last line, in either text
    Then   the corrected text's second sentence is marked, over the lines it stands on
    """
    raw = "der hund bellt die\nkatze mauzt und\ndie maus läuft"
    fixed = "Der Hund bellt. Die\nKatze mauzt und\ndie Maus läuft."
    second, third = raw.index("katze"), raw.index("die maus")
    doc = check_document_of(
        _view(
            transcription=raw,
            reading=raw,
            corrected=fixed,
            reading_layout=(
                _place(0, second - 1, 0.9),
                _place(second, third - 1, 0.9),
                _place(third, len(raw), 0.9),
            ),
        )
    )

    in_raw = mark_for_cursor(doc, raw.index("maus"))
    in_fixed = mark_for_cursor(doc, fixed.index("Maus"), corrected=True)

    assert in_raw is not None
    assert in_fixed is not None
    assert len(in_raw.polygons) == 3
    assert in_fixed.polygons == in_raw.polygons


def test_the_reading_is_rendered_in_its_own_format() -> None:
    """
    Given  a reading stored as Markdown, and the teacher's transcription of it stored as plain text
    When   the Check tab's data is built
    Then   the places stand where they were made: the reading's plain text is its own
    """
    doc = check_document_of(
        _view(
            transcription=READ,
            text_format="plain",
            reading=f"**Der** {READ[4:]}",
            reading_format="markdown",
            reading_layout=(_place(0, 14, 0.9), _place(14, 26, 0.4)),
        )
    )

    assert [(box.start, box.end) for box in doc.scan_boxes] == [(0, 14), (14, 26)]
