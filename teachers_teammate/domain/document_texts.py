"""The texts one document has, and what each event does to them.

A document has one reading, one transcription, at most one answer and the corrected text that
follows from them.  :func:`document_texts` is the one place that says what a document has now: the
teacher's transcription where they fixed one, else the reading, and the machine's answer only
while it was made from the transcription the document has.  Each event that changes a document —
a fix of the reading, an edit or a typed text, a check, an item looked at, an answer kept over
changed settings — is a function here that takes the texts and returns the texts, so a run, the
window and the CLI make the same change in the same way.

Pure: no I/O.  The cache and the teacher's work store keep the parts; this is what they make.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace

from .formatted_text import PLAIN, TextFormat, normalize_text_format
from .proofreading.carry import (
    ReadingFix,
    carry_reading_fix,
    retarget_words,
    touches_a_correction,
)
from .proofreading.review import CorrectionReview
from .stages import Stage, normalize_stage
from .teacher_work import (
    CarriedAnswer,
    CorrectionsWork,
    TeacherWork,
    TranscriptionWork,
    WorkStatus,
    proofreading_id,
    text_identity,
    with_not_task,
    without_corrections,
    without_not_task,
    without_work_for_reading,
)
from .text import Text


@dataclass(frozen=True)
class Answer:
    """The machine's proofreading of one transcription: its text, its explanations, its source.

    *made_from* is the :func:`~.teacher_work.text_identity` of the transcription the answer was
    made from, resolved: it names the text itself, so an answer whose source text changed is
    stale.  The answer is not edited: a carried answer is a new one, made from the new text.
    """

    corrected: str
    review: Mapping | None = None
    made_from: str = ""

    @property
    def identity(self) -> str:
        """Return the identity of this answer: the key the teacher's corrections bind to."""
        return proofreading_id(self.made_from, self.corrected, self.review)


@dataclass(frozen=True)
class Decisions:
    """What the teacher decided about a document's texts."""

    transcription_checked: bool = False
    checked: bool = False
    """The answer is checked: the teacher read it."""
    looked_at: frozenset[str] = frozenset()
    """Keys of the items the teacher has seen (``"edit:3"``, ``"unclear:2"``)."""
    kept: frozenset[str] = frozenset()
    """Items the teacher decided to leave as they are; empty until the app offers that."""
    kept_under: str = ""
    """The correction config hash the teacher kept the answer over, so these settings do not
    ask again."""

    @classmethod
    def of(cls, work: TeacherWork | None, corrections: CorrectionsWork | None) -> Decisions:
        """Return the decisions *work* holds about the answer *corrections* applies to."""
        transcription = work.transcription if work is not None else None
        if corrections is None:
            return cls(transcription_checked=transcription is not None and transcription.checked)
        return cls(
            transcription_checked=transcription is not None and transcription.checked,
            checked=corrections.checked,
            looked_at=corrections.looked_at,
            kept=corrections.kept,
            kept_under=corrections.kept_under,
        )


@dataclass(frozen=True)
class DocumentTexts:
    """The texts of one document, and the teacher's work they were merged from.

    *answer* is the machine's proofreading only while it was made from :attr:`transcription`:
    stale or absent, the document has none, so no corrected text of a text it was not made from
    is shown and no corrections bind to it.
    """

    reading: Text
    """The document's first text: what the reader read, cleaned and parsed."""
    transcription: Text
    """The document's text now: the teacher's fix, else the reading."""
    answer: Answer | None = None
    work: TeacherWork | None = None
    """The teacher's work, as the store holds it: :meth:`DocumentTexts.work` of an event is what
    the store writes."""
    corrections: CorrectionsWork | None = None
    """The teacher's corrections, when they apply to :attr:`answer`."""
    holds_answer: bool = False
    """The cache holds an answer, current or not: what a reading fix that carries nothing does
    to the teacher's corrections."""

    @property
    def format(self) -> TextFormat:
        """The notation of every text of the document, fixed at reading and held once."""
        return self.transcription.format

    @property
    def corrected(self) -> str:
        """The corrected text now: the teacher's, else the answer's, else empty."""
        if self.corrections is not None and self.corrections.text is not None:
            return self.corrections.text
        return self.answer.corrected if self.answer is not None else ""

    @property
    def proofreading_id(self) -> str:
        """The identity of the current answer; ``""`` without one."""
        return self.answer.identity if self.answer is not None else ""

    @property
    def source_identity(self) -> str:
        """The identity of :attr:`transcription`: what an answer must be made from."""
        return text_identity(self.transcription.source)

    def work_or_raise(self) -> TeacherWork:
        """Return the teacher's work, or raise when the texts were built without one.

        An event that stores the teacher's doing needs the work it is stored in; a reading pass
        that only merges the two stores does not.
        """
        if self.work is None:
            raise ValueError("the document texts carry no work")
        return self.work

    @property
    def decisions(self) -> Decisions:
        """What the teacher decided about these texts."""
        return Decisions.of(self.work, self.corrections)

    def status(self, *, kept_over_settings: bool = False) -> WorkStatus:
        """Return what the teacher changed and decided, as the window reads it."""
        transcription = self.work.transcription if self.work is not None else None
        corrections = self.corrections
        return WorkStatus(
            transcription_changed=(
                transcription is not None and transcription.text != self.reading.source
            ),
            transcription_checked=transcription is not None and transcription.checked,
            corrections_changed=corrections is not None and corrections.text is not None,
            corrections_checked=corrections is not None and corrections.checked,
            looked_at=corrections.looked_at if corrections is not None else frozenset(),
            kept_over_settings=kept_over_settings,
            proofreading_id=self.proofreading_id,
        )


@dataclass(frozen=True)
class DocumentChange:
    """What an event left: the document's texts, and what it did to its proofreading.

    Every event of this module returns the texts; a fix of the reading also says what became of
    the answer (:class:`~.proofreading.carry.ReadingFix`), which is what the window words.  An
    event that leaves the answer alone says ``NONE``.
    """

    texts: DocumentTexts
    reading_fix: ReadingFix = ReadingFix.NONE


def document_texts(
    *,
    reading: str,
    text_format: TextFormat,
    text_of: Callable[[str, TextFormat], Text],
    answer_text: str = "",
    answer_review: Mapping | None = None,
    answer_source: str = "",
    work: TeacherWork | None = None,
) -> DocumentTexts:
    """Return the texts a stored document and the teacher's work make together.

    The transcription is the teacher's copy where there is one, else what the recognition read,
    in the notation it was written in.  The answer is current while it was made from that
    transcription (``answer_source`` names it; ``""`` means the reading) and it has a text;
    otherwise the document has none, which is what makes its text disappear from the window and
    its corrections stop applying.  *text_of* turns a stored text into a
    :class:`~.text.Text`: parsing is not the domain's, so the reader that has the parser passes
    it in.
    """
    held = work.transcription if work is not None else None
    notation = normalize_text_format(held.text_format if held is not None else text_format)
    transcription = text_of(held.text if held is not None else reading, notation)
    answer = _current_answer(
        reading, transcription.source, answer_text, answer_review, answer_source
    )
    corrections = work.corrections if work is not None else None
    applied = (
        corrections
        if corrections is not None
        and answer is not None
        and corrections.bound_to == answer.identity
        else None
    )
    return DocumentTexts(
        reading=text_of(reading, text_format),
        transcription=transcription,
        answer=answer,
        work=work,
        corrections=applied,
        holds_answer=bool(answer_text.strip()),
    )


def _current_answer(
    reading: str,
    transcription: str,
    answer_text: str,
    review: Mapping | None,
    source: str,
) -> Answer | None:
    """Return the answer the document has now, or ``None`` when it has none or it is stale."""
    if not answer_text.strip():
        return None
    made_from = source or text_identity(reading)
    if made_from != text_identity(transcription):
        return None
    return Answer(corrected=answer_text, review=review, made_from=made_from)


# ── The events ────────────────────────────────────────────────────────────────


def read(texts: DocumentTexts, reading: Text) -> DocumentTexts:
    """Return *texts* with *reading* as the document's reading: its pages were read again.

    The teacher's fix stays the transcription, so their text keeps winning over a new reading of
    the same pages.  The answer was made from the text the document had, so it is not current any
    more: a new answer is asked for, unless the caller carries the old one over
    (:func:`fix_reading`).  The teacher's stored work is not touched — a run reads it, never
    writes it — so a part bound to the old answer stays until the window or a reset drops it.
    """
    held = texts.work.transcription if texts.work is not None else None
    return replace(
        texts,
        reading=reading,
        transcription=texts.transcription if held is not None else reading,
        answer=None,
        corrections=None,
        holds_answer=False,
    )


def fix_reading(texts: DocumentTexts, transcription: Text) -> DocumentChange:
    """Return *texts* fixed to *transcription*, and what that did to the proofreading.

    A copy of the reading itself that the teacher did not check is no work at all, so the part is
    dropped.  The answer was made from the transcription, so it stops being current: a fix that
    touches no word the answer changed is carried over (:func:`~.proofreading.carry.
    carry_reading_fix`), and the corrections written on that answer are rebound to it, keep
    everything the teacher looked at and decided, and take the fix in their own corrected text; a
    part written on another answer is dropped.  With nothing carried, the corrections follow the
    cache's answer, not the transcription: they are dropped only when the cache holds one, which
    the next proofreading replaces.  The text changed either way, so the document is not checked
    any more.
    """
    work = texts.work_or_raise()
    answer, outcome, carried = _answer_after_fix(texts, transcription)
    corrections = _corrections_after_fix(texts, work, carried)
    checked = work.transcription.checked if work.transcription is not None else False
    part = (
        None
        if transcription.source == texts.reading.source and not checked
        else TranscriptionWork(
            text=transcription.source, text_format=transcription.format, checked=checked
        )
    )
    return DocumentChange(
        texts=replace(
            texts,
            transcription=transcription,
            answer=answer,
            corrections=corrections,
            work=replace(work, transcription=part, corrections=corrections),
            holds_answer=answer is not None,
        ),
        reading_fix=outcome,
    )


def _answer_after_fix(
    texts: DocumentTexts, transcription: Text
) -> tuple[Answer | None, ReadingFix, CarriedAnswer | None]:
    """Return the answer a fix leaves standing, what it did, and how a part binds to it.

    The answer falls back when the document has no current one, when its text is Markdown (whose
    plain offsets are mapped through the marks, which the carry does not do), when a word change
    touches a correction, or when the fix cannot be placed in the teacher's own corrected text.
    """
    answer = texts.answer
    if answer is None:
        return None, ReadingFix.NONE, None
    if texts.format != PLAIN or transcription.format != PLAIN:
        return None, ReadingFix.NOT_CARRIED, None
    parsed = CorrectionReview.from_dict(answer.review)
    review = parsed or CorrectionReview()
    read, fixed = texts.transcription.plain, transcription.source
    carried = carry_reading_fix(read, fixed, answer.corrected, review)
    if carried is None:
        touched = touches_a_correction(read, fixed, answer.corrected, review)
        outcome = ReadingFix.TOUCHED_CORRECTION if touched else ReadingFix.NOT_CARRIED
        return None, outcome, None
    teacher_corrected: str | None = None
    part = texts.corrections
    if part is not None and part.text is not None:
        teacher_corrected = retarget_words(part.text, carried.fixes)
        if teacher_corrected is None:
            return None, ReadingFix.NOT_CARRIED, None
    stored = carried.review.to_dict() if parsed is not None else None
    made_from = text_identity(transcription.source)
    return (
        Answer(corrected=carried.corrected, review=stored, made_from=made_from),
        ReadingFix.CARRIED,
        CarriedAnswer(
            bound_to=proofreading_id(made_from, carried.corrected, stored),
            was_bound_to=texts.proofreading_id,
            teacher_corrected=teacher_corrected,
        ),
    )


def _corrections_after_fix(
    texts: DocumentTexts, work: TeacherWork, carried: CarriedAnswer | None
) -> CorrectionsWork | None:
    """Return the corrections part after a reading fix: rebound to the carried answer, or gone."""
    if work.corrections is None:
        return None
    if carried is not None:
        if work.corrections.bound_to != carried.was_bound_to:
            return None
        return replace(
            work.corrections,
            bound_to=carried.bound_to,
            text=carried.teacher_corrected,
            checked=False,
        )
    # No answer was carried: a part written on an answer the cache was emptied of is dropped,
    # while a part that never applied is left where it is.
    return None if texts.holds_answer else work.corrections


def answered(
    texts: DocumentTexts, *, corrected: str, review: Mapping | None = None, made_from: str = ""
) -> DocumentTexts:
    """Return *texts* with *corrected* as the machine's new answer to the transcription.

    The teacher's corrections were written on the answer the document had, so they do not apply
    to this one: a text edited from another answer would be over words that are no longer there.
    The stored part is left where it is — a run writes the cache, never the teacher's work — and
    is ignored on every read, because it is bound to an answer the document no longer has.
    *made_from* names the transcription the answer was made from; ``""`` is
    :attr:`DocumentTexts.transcription` itself.
    """
    return replace(
        texts,
        answer=Answer(
            corrected=corrected, review=review, made_from=made_from or texts.source_identity
        ),
        corrections=None,
    )


def edit(texts: DocumentTexts, text: str) -> DocumentTexts:
    """Return *texts* with *text* as the corrected text: the teacher typed or replaced words.

    A text that is the machine's own again drops the copy but keeps the part: *Checked* and the
    items looked at still belong to this answer.  A part bound to another answer is replaced — its
    items are not the ones this text has.
    """
    if not texts.proofreading_id:
        return texts
    work = texts.work_or_raise()
    base = _part_for(texts, work)
    corrections = replace(base, text=None if text == _machine_corrected(texts) else text)
    return replace(texts, corrections=corrections, work=replace(work, corrections=corrections))


def check(texts: DocumentTexts, checked: bool) -> DocumentTexts:
    """Return *texts* with the document marked as checked, or the mark taken back.

    *Checked* marks what the document has now: with an answer it is the answer that is checked,
    and a new answer starts unchecked; without one it is the transcription, which is stored as a
    copy — the check names the exact text it was given.
    """
    work = texts.work_or_raise()
    if texts.proofreading_id:
        corrections = replace(_part_for(texts, work), checked=checked)
        return replace(texts, corrections=corrections, work=replace(work, corrections=corrections))
    part = work.transcription
    if part is None:
        if not checked:
            return texts
        part = TranscriptionWork(
            text=texts.transcription.source,
            text_format=texts.transcription.format,
            checked=True,
        )
    else:
        part = replace(part, checked=checked)
    if not part.checked and part.text == texts.reading.source:
        part = None
    return replace(texts, work=replace(work, transcription=part))


def look_at(texts: DocumentTexts, keys: Iterable[str]) -> DocumentTexts:
    """Return *texts* with *keys* marked as looked at, in the part of the current answer.

    Looking at an item is stored at once and never undone; it is not work a run has to keep, so it
    does not make the answer one to keep.
    """
    if not texts.proofreading_id:
        return texts
    work = texts.work_or_raise()
    base = _part_for(texts, work)
    corrections = replace(base, looked_at=base.looked_at | frozenset(keys))
    return replace(texts, corrections=corrections, work=replace(work, corrections=corrections))


def keep(texts: DocumentTexts, correction_hash: str) -> DocumentTexts:
    """Return *texts* with the answer kept over *correction_hash*: these settings do not ask again.

    Only a part that applies to the current answer is stamped; one bound to another answer is not
    what the teacher kept.
    """
    work = texts.work_or_raise()
    if texts.corrections is None or work.corrections is None:
        return texts
    corrections = replace(work.corrections, kept_under=correction_hash)
    return replace(
        texts,
        work=replace(work, corrections=corrections),
        corrections=corrections,
    )


def proofread_as_student(texts: DocumentTexts, lines: Sequence[str]) -> DocumentTexts:
    """Return *texts* with *lines* proofread after all, as the teacher's "not task" entries.

    The marks of the document stay: the teacher's entry is what wins over them, and a line they
    add enters the document's proofreading key.
    """
    work = texts.work_or_raise()
    return replace(texts, work=with_not_task(work, lines))


def forget_not_task(texts: DocumentTexts) -> DocumentTexts:
    """Return *texts* without the teacher's "not task" entries: the marks hold again."""
    work = texts.work_or_raise()
    return replace(texts, work=without_not_task(work))


def drop_unbound_corrections(texts: DocumentTexts) -> DocumentTexts:
    """Return *texts* without corrections that belong to no stored proofreading.

    A part that does apply is left alone: it is the teacher's text on the answer the document
    has, and nothing said a new proofreading would replace it.
    """
    if texts.corrections is not None:
        return texts
    work = texts.work_or_raise()
    return replace(texts, work=without_corrections(work))


#: The stages whose explicit re-run takes a part of the teacher's work (:func:`forget_from_stage`).
STAGES_WITH_WORK = frozenset({Stage.OCR, Stage.CORRECTION})


def forget_from_stage(texts: DocumentTexts, stage: Stage | str) -> DocumentTexts:
    """Return *texts* without the teacher's work an explicit re-run of *stage* replaces.

    Reading the pages again takes the transcription they fixed and its check; a new proofreading
    takes their corrections and what they decided about the answer.  The teacher confirmed
    losing it, so the part is dropped without asking which answer it was written on.
    """
    name = normalize_stage(stage)
    work = texts.work_or_raise()
    if name is Stage.OCR:
        return replace(texts, work=without_work_for_reading(work))
    if name is Stage.CORRECTION:
        return replace(texts, work=without_corrections(work))
    return texts


def _part_for(texts: DocumentTexts, work: TeacherWork) -> CorrectionsWork:
    """Return the corrections part of the current answer, an empty one when there is none."""
    existing = work.corrections
    if existing is not None and existing.bound_to == texts.proofreading_id:
        return existing
    return CorrectionsWork(bound_to=texts.proofreading_id)


def _machine_corrected(texts: DocumentTexts) -> str:
    """Return the answer's own text: what the corrected text is when the teacher changed none."""
    return texts.answer.corrected if texts.answer is not None else ""
