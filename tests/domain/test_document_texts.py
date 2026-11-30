"""Unit tests for the texts one document has (``domain/document_texts.py``)."""

from __future__ import annotations

from dataclasses import replace

import pytest

from teachers_teammate.domain.document_texts import (
    DocumentTexts,
    answered,
    check,
    document_texts,
    edit,
    fix_reading,
    keep,
    look_at,
    read,
)
from teachers_teammate.domain.formatted_text import TextFormat
from teachers_teammate.domain.proofreading.carry import ReadingFix
from teachers_teammate.domain.proofreading.edits import edits as word_edits
from teachers_teammate.domain.proofreading.review import CorrectionReview, edit_note
from teachers_teammate.domain.text import Text
from teachers_teammate.domain.teacher_work import (
    CorrectionsWork,
    TeacherWork,
    TranscriptionWork,
    text_identity,
)

READING = "Ich habe ein grosse Hund gesehen."
ANSWER = "Ich habe einen großen Hund gesehen."
REVIEW = {"edits": [{"id": 1, "parts": []}]}


def _plain_text(source: str, text_format: TextFormat = "plain") -> Text:
    """Return *source* as one value: these tests are about documents in the plain notation."""
    assert text_format == "plain", "the tests of the plain notation ask for a plain text"
    return Text.plain_text(source)


def _work(**kwargs) -> TeacherWork:
    """Return the work of the sample essay, with *kwargs* as its parts."""
    return TeacherWork(source_hash="hash", name="essay.png", **kwargs)


def _texts(
    *,
    answer: str = ANSWER,
    review: dict | None = REVIEW,
    source: str = "",
    work=None,
    reading: str = READING,
) -> DocumentTexts:
    """Return the sample document: its reading, its answer and *work*."""
    return document_texts(
        reading=reading,
        text_format="plain",
        text_of=_plain_text,
        answer_text=answer,
        answer_review=review,
        answer_source=source,
        work=_work() if work is None else work,
    )


def _with_corrections(**kwargs) -> DocumentTexts:
    """Return the sample document with corrections written on the answer it has."""
    return _texts(
        work=_work(corrections=CorrectionsWork(bound_to=_texts().proofreading_id, **kwargs))
    )


def test_a_document_shows_the_machines_texts() -> None:
    """
    Given  a document the teacher did nothing to
    When   its texts are made from the cache alone
    Then   its transcription is the reading and its corrected text the answer
    """
    texts = document_texts(
        reading=READING,
        text_format="plain",
        text_of=_plain_text,
        answer_text=ANSWER,
        answer_review=REVIEW,
    )

    assert texts.transcription.source == READING
    assert texts.corrected == ANSWER
    assert texts.work is None
    assert texts.proofreading_id


def test_the_transcription_is_the_teachers_where_there_is_one() -> None:
    """
    Given  a transcription the teacher fixed
    When   the document's texts are made
    Then   their transcription is the teacher's, not the reading
    """
    fixed = TranscriptionWork(text="Ich habe einen großen Hund gesehen.", text_format="plain")

    texts = _texts(work=_work(transcription=fixed))

    assert texts.transcription.source == fixed.text
    assert texts.reading.source == READING


def test_without_an_answer_there_is_nothing_to_bind_to() -> None:
    """
    Given  a document without a proofreading
    When   its texts are made
    Then   it has no proofreading identity and no corrected text
    """
    texts = _texts(answer="", review=None)

    assert texts.proofreading_id == ""
    assert texts.corrected == ""
    assert texts.answer is None


def test_an_answer_made_from_another_text_is_not_current() -> None:
    """
    Given  an answer made from a transcription the document no longer has
    When   the texts are made with that transcription and without it
    Then   the answer is current only for the text it answered
    """
    edited = "Ich habe einen großen Hund gesehen."
    work = _work(transcription=TranscriptionWork(text=edited, text_format="plain"))

    with_work = _texts(source=text_identity(edited), work=work)
    without_work = _texts(source=text_identity(edited))

    assert with_work.proofreading_id
    assert without_work.proofreading_id == ""
    # The text of an answer that is not current is not shown either: it would be diffed
    # against a transcription it was not made from.
    assert without_work.corrected == ""


def test_a_part_bound_to_the_stored_answer_is_the_corrected_text() -> None:
    """
    Given  corrections written on the stored answer
    When   the document's texts are made
    Then   they are the corrected text, and the answer's own text is still there
    """
    texts = _with_corrections(text="Ich habe einen großen Hund gesehen!")

    assert texts.corrected == "Ich habe einen großen Hund gesehen!"
    assert texts.answer is not None
    assert texts.answer.corrected == ANSWER


def test_a_part_bound_to_another_answer_does_not_apply() -> None:
    """
    Given  corrections written on an answer the store no longer has
    When   the document's texts are made
    Then   the part is dropped and the answer's text stands
    """
    work = _work(corrections=CorrectionsWork(bound_to="another answer", text="Etwas anderes"))

    texts = _texts(work=work)

    assert texts.corrected == ANSWER
    assert texts.corrections is None


#: A proofread text with an explanation per correction, for the tests of a carrying fix.
READ = "Der bunte Hund bellt laut."
PROOFREAD = "Der braune Hund bellt laut."
#: The teacher's fix of ``READ``: a word the proofreading did not change.
FIXED_READ = "Der bunte Hund bellt leise."
#: The teacher's own corrected text: the answer's, with a word of their own in it.
TEACHERS = "Der braune Hund bellt sehr laut."


def _review(raw: str, corrected: str) -> dict:
    """Return the stored review of a proofreading from *raw* to *corrected*."""
    return CorrectionReview(
        edits=tuple(
            edit_note(edit, category="word_choice", explanation="Wortwahl.")
            for edit in word_edits(raw, corrected)
        )
    ).to_dict()


def _proofread_texts(**part) -> DocumentTexts:
    """Return the proofread document, with *part* as the corrections of the answer it has."""
    review = _review(READ, PROOFREAD)
    answer = _texts(reading=READ, answer=PROOFREAD, review=review).proofreading_id
    work = _work(corrections=CorrectionsWork(bound_to=answer, **part))
    texts = _texts(reading=READ, answer=PROOFREAD, review=review, work=work)
    assert texts.corrections is not None
    return texts


def test_fix_reading_drops_a_copy_of_the_reading() -> None:
    """
    Given  a document nobody worked on
    When   the reading's own text is stored as the transcription
    Then   no work is left behind
    """
    texts = fix_reading(_texts(), _plain_text(READING)).texts

    assert texts.work is not None
    assert texts.work.transcription is None
    assert texts.work.empty


def test_fix_reading_keeps_a_checked_copy_of_the_reading() -> None:
    """
    Given  a checked transcription that is the reading's own text
    When   that text is stored again
    Then   the copy and its check stay
    """
    checked = _work(
        transcription=TranscriptionWork(text=READING, text_format="plain", checked=True)
    )

    texts = fix_reading(_texts(work=checked), _plain_text(READING)).texts

    assert texts.work is not None
    assert texts.work.transcription is not None
    assert texts.work.transcription.checked


def test_fix_reading_drops_the_corrections_of_an_answer() -> None:
    """
    Given  a document with an answer and corrections written on it
    When   the teacher fixes the transcription in a word the answer changed
    Then   the corrections go with the answer
    """
    texts = fix_reading(_with_corrections(text="Anders"), _plain_text("Ein anderer Text.")).texts

    assert texts.answer is None
    assert texts.corrections is None
    assert texts.work is not None
    assert texts.work.corrections is None


def test_fix_reading_keeps_a_part_that_never_applied() -> None:
    """
    Given  corrections of an answer the document does not have
    When   the teacher fixes the transcription
    Then   that part stays where it is: there is no answer to lose
    """
    work = _work(corrections=CorrectionsWork(bound_to="answer", text="Anders"))

    texts = fix_reading(_texts(answer="", review=None, work=work), _plain_text("Ein anderer Text."))

    assert texts.texts.work is not None
    assert texts.texts.work.corrections is not None


def test_fix_reading_carries_the_answer_over_a_fix_away_from_it() -> None:
    """
    Given  a proofread document whose corrections the teacher typed
    When   the teacher fixes a word the proofreading did not change
    Then   the answer stands with the fix in it, and the part is bound to it and unchecked
    """
    fixed = fix_reading(_proofread_texts(text=TEACHERS), _plain_text(FIXED_READ))

    assert fixed.reading_fix is ReadingFix.CARRIED
    answer = fixed.texts.answer
    assert answer is not None and answer.corrected == PROOFREAD.replace("laut", "leise")
    part = fixed.texts.corrections
    assert part is not None
    assert part.bound_to == answer.identity
    assert part.text == TEACHERS.replace("laut", "leise")
    assert not part.checked


def test_fix_reading_drops_a_part_of_another_answer_when_it_carries_one() -> None:
    """
    Given  corrections written on an answer that is not the one the fix carries
    When   the teacher fixes a word the proofreading did not change
    Then   the part is dropped: its items are not the ones the carried answer has
    """
    work = _work(corrections=CorrectionsWork(bound_to="another answer", text="Anders"))

    fixed = fix_reading(
        _texts(reading=READ, answer=PROOFREAD, review=_review(READ, PROOFREAD), work=work),
        _plain_text(FIXED_READ),
    )

    assert fixed.reading_fix is ReadingFix.CARRIED
    assert fixed.texts.corrections is None


def test_fixing_back_to_the_reading_keeps_the_rebound_corrections() -> None:
    """
    Given  corrections rebound to the answer a fix carried over
    When   the teacher fixes the reading's own words back in
    Then   the part comes with that fix too: it is the answer they were written on
    """
    first = fix_reading(_proofread_texts(text=TEACHERS), _plain_text(FIXED_READ)).texts
    assert first.corrections is not None

    back = fix_reading(first, _plain_text(READ))

    assert back.reading_fix is ReadingFix.CARRIED
    assert back.texts.corrections is not None
    assert back.texts.corrections.bound_to == back.texts.proofreading_id
    assert back.texts.corrections.text == TEACHERS


def test_fix_reading_drops_the_corrections_of_a_stale_answer() -> None:
    """
    Given  a cache that holds an answer made from a text the document no longer has
    When   the teacher fixes the transcription without a carried answer
    Then   the corrections go too: the next answer is not the one they were written on
    """
    work = _work(corrections=CorrectionsWork(bound_to="an earlier answer", text="Anders"))
    texts = _texts(source=text_identity("Ein früherer Text."), work=work)
    assert texts.answer is None

    fixed = fix_reading(texts, _plain_text("Ein anderer Text.")).texts

    assert fixed.work is not None
    assert fixed.work.corrections is None


def test_a_reading_again_keeps_the_teachers_fix() -> None:
    """
    Given  a transcription the teacher fixed
    When   the pages are read again
    Then   the teacher's text stays the transcription
    """
    fixed = TranscriptionWork(text="Ein anderer Text.", text_format="plain")

    texts = read(_texts(work=_work(transcription=fixed)), _plain_text("Was neu gelesen wurde."))

    assert texts.reading.source == "Was neu gelesen wurde."
    assert texts.transcription.source == "Ein anderer Text."


def test_a_reading_again_drops_the_answer() -> None:
    """
    Given  a document with an answer and corrections written on it
    When   the pages are read again
    Then   neither the answer nor the part applies to the document any more
    """
    texts = read(_with_corrections(text="Anders"), _plain_text("Was neu gelesen wurde."))

    assert texts.answer is None
    assert texts.corrections is None


def test_a_new_answer_drops_the_teachers_corrections() -> None:
    """
    Given  corrections written on the answer the document had
    When   a new answer is stored
    Then   they no longer apply, while the stored part stays: a run writes no teacher's work
    """
    texts = answered(_with_corrections(text="Anders"), corrected="Ein neuer Text.", review={})

    assert texts.answer is not None
    assert texts.answer.corrected == "Ein neuer Text."
    assert texts.corrected == "Ein neuer Text."
    assert texts.corrections is None
    assert texts.work is not None
    assert texts.work.corrections is not None


def test_a_new_answer_is_current_for_the_transcription_it_answered() -> None:
    """
    Given  a transcription the teacher fixed
    When   the machine answers it
    Then   the answer is current for that text
    """
    fixed = TranscriptionWork(text="Ein anderer Text.", text_format="plain")

    texts = answered(_texts(work=_work(transcription=fixed)), corrected="Neu", review=None)

    assert texts.answer is not None
    assert texts.answer.made_from == texts.source_identity
    assert texts.proofreading_id


def test_an_edit_binds_to_the_current_answer() -> None:
    """
    Given  a proofread document
    When   the teacher edits the corrected text
    Then   the text is stored against the answer it was made on
    """
    texts = edit(_texts(), "Ein neuer Text.")

    assert texts.corrections is not None
    assert texts.corrections.bound_to == texts.proofreading_id
    assert texts.corrections.text == "Ein neuer Text."


def test_an_edit_back_to_the_answers_text_drops_the_copy() -> None:
    """
    Given  a corrected text the teacher changed
    When   they type the answer's own text back
    Then   the copy goes and the checked mark and the items looked at stay
    """
    edited = check(edit(_texts(), "Ein neuer Text."), True)

    texts = edit(edited, ANSWER)

    assert texts.corrections is not None
    assert texts.corrections.text is None
    assert texts.corrections.checked


def test_an_edit_replaces_a_part_bound_to_another_answer() -> None:
    """
    Given  corrections written on another answer, with items looked at and a check
    When   the teacher edits the corrected text
    Then   that part is replaced, and its items and check with it
    """
    work = _work(
        corrections=CorrectionsWork(
            bound_to="another answer", text="Alt", checked=True, looked_at=frozenset({"edit:1"})
        )
    )

    texts = edit(_texts(work=work), "Ein neuer Text.")

    assert texts.corrections is not None
    assert texts.corrections.bound_to == texts.proofreading_id
    assert texts.corrections.looked_at == frozenset()
    assert not texts.corrections.checked


def test_an_edit_without_an_answer_changes_nothing() -> None:
    """
    Given  a document without an answer
    When   the teacher edits the corrected text
    Then   nothing is stored: there is no answer to bind the text to
    """
    texts = edit(_texts(answer="", review=None), "Ein neuer Text.")

    assert texts.corrections is None
    assert texts.work is not None
    assert texts.work.corrections is None


def test_a_check_marks_the_answers_part() -> None:
    """
    Given  a proofread document
    When   the teacher marks it as checked
    Then   the check is stored in the corrections part of the answer
    """
    texts = check(_texts(), True)

    assert texts.corrections is not None
    assert texts.corrections.checked
    assert texts.work is not None
    assert texts.work.transcription is None


def test_a_check_stores_a_copy_of_the_transcription() -> None:
    """
    Given  a document without an answer
    When   the teacher marks it as checked
    Then   the transcription it was given is stored with its check
    """
    texts = check(_texts(answer="", review=None), True)

    assert texts.work is not None
    assert texts.work.transcription is not None
    assert texts.work.transcription.text == READING
    assert texts.work.transcription.checked


def test_an_unchecked_copy_of_the_reading_leaves_no_work() -> None:
    """
    Given  a document whose own reading the teacher checked
    When   they take the check back
    Then   no work is left behind
    """
    checked = check(_texts(answer="", review=None), True)

    texts = check(checked, False)

    assert texts.work is not None
    assert texts.work.transcription is None
    assert texts.work.empty


def test_an_unchecked_fixed_transcription_stays_stored() -> None:
    """
    Given  a transcription the teacher fixed and checked
    When   they take the check back
    Then   the text stays stored, without its check
    """
    fixed = _work(transcription=TranscriptionWork(text="Ein anderer Text.", text_format="plain"))
    checked = check(_texts(answer="", review=None, work=fixed), True)

    texts = check(checked, False)

    assert texts.work is not None
    assert texts.work.transcription is not None
    assert not texts.work.transcription.checked


def test_looking_at_items_adds_them_to_the_answers_part() -> None:
    """
    Given  a proofread document
    When   the teacher looks at two items and then at a third
    Then   all three are stored in the corrections part of the answer
    """
    once = look_at(_texts(), ["edit:1", "unclear:2"])

    texts = look_at(once, ["minor"])

    assert texts.corrections is not None
    assert texts.corrections.looked_at == frozenset({"edit:1", "unclear:2", "minor"})


def test_looking_at_an_item_without_an_answer_changes_nothing() -> None:
    """
    Given  a document without an answer
    When   the teacher looks at an item
    Then   nothing is stored: there is no answer whose item it is
    """
    texts = look_at(_texts(answer="", review=None), ["edit:1"])

    assert texts.corrections is None
    assert texts.work is not None
    assert texts.work.corrections is None


def test_keeping_the_answer_records_the_settings() -> None:
    """
    Given  corrections the teacher wrote on the stored answer
    When   they keep their changes over new proofreading settings
    Then   the settings are recorded with the part, so they do not ask again
    """
    texts = keep(_with_corrections(text="Anders"), "correction-hash")

    assert texts.work is not None
    assert texts.work.corrections is not None
    assert texts.work.corrections.kept_under == "correction-hash"
    assert texts.corrections is not None
    assert texts.corrections.kept_under == "correction-hash"


def test_keeping_without_corrections_changes_nothing() -> None:
    """
    Given  a document the teacher wrote no corrections for
    When   they keep their changes over new settings
    Then   nothing is stored
    """
    texts = keep(_texts(), "correction-hash")

    assert texts.work is not None
    assert texts.work.corrections is None


def test_keeping_leaves_a_part_of_another_answer_alone() -> None:
    """
    Given  corrections written on an answer the document does not have
    When   the teacher keeps their changes over new settings
    Then   that part is not stamped: it is not what they kept
    """
    work = _work(corrections=CorrectionsWork(bound_to="another-answer", text="Anders"))

    texts = keep(_texts(work=work), "correction-hash")

    assert texts.work is not None
    assert texts.work.corrections is not None
    assert texts.work.corrections.kept_under == ""


def test_the_status_reads_what_the_teacher_changed_and_decided() -> None:
    """
    Given  a fixed transcription and corrections with a check and an item looked at
    When   the document's status is read
    Then   it names both texts, the check and the item
    """
    fixed = TranscriptionWork(text="Ein anderer Text.", text_format="plain")
    source = text_identity(fixed.text)
    answer = _texts(source=source, work=_work(transcription=fixed)).proofreading_id
    work = _work(
        transcription=fixed,
        corrections=CorrectionsWork(
            bound_to=answer, text="Anders", checked=True, looked_at=frozenset({"edit:1"})
        ),
    )

    status = _texts(source=source, work=work).status(kept_over_settings=True)

    assert status.transcription_changed is True
    assert status.transcription_checked is False
    assert status.corrections_changed is True
    assert status.corrections_checked is True
    assert status.looked_at == frozenset({"edit:1"})
    assert status.kept_over_settings is True
    assert status.proofreading_id


def test_texts_without_work_cannot_store_anything() -> None:
    """
    Given  texts made from the cache alone
    When   an event needs the teacher's work to store its result in
    Then   it says so instead of writing nothing
    """
    texts = document_texts(
        reading=READING, text_format="plain", text_of=_plain_text, answer_text=ANSWER
    )

    with pytest.raises(ValueError, match="no work"):
        fix_reading(texts, _plain_text("Ein anderer Text."))
