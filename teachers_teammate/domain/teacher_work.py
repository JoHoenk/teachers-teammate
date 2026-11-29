"""What a teacher does to a document: the edits of a card action, and the work they leave.

Two halves, one subject.  The first turns a card action in the Check tab — *Take out*, *Put
back*, *Use suggestion* — into the :class:`TextEdit` values that make it, in character offsets of
the *plain* text (``TextFormatter.plain_text``), so the caller can apply them to the document it
shows and let the normal commit path store the result.

The second is the model of the teacher's own texts: :class:`TeacherWork`, kept apart from the
machine results in the cache.  The machine texts stay untouched; the teacher's texts win where
they exist, and ``domain.document_texts`` is what puts the two together.  A transcription part is
bound to nothing (it is what the student wrote); a corrections part is bound to one machine answer
(:func:`proofreading_id`), so a new answer makes it not apply rather than laying it over a text it
was not written for.

Pure: no I/O, no Qt, no Markdown.  The offsets are those of the text ``align()`` saw.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
import hashlib
import json

from .formatted_text import TextFormat, normalize_text_format
from .proofreading.quotes import map_forward
from .proofreading.review import AlignedChange, AlignedReview, AlignedUnclear, EditNote, UnclearNote
from .proofreading.text_edits import TextEdit, fit_gap
from .proofreading.word_diff import Hunk


def take_out(
    change_group: Sequence[AlignedChange], raw_plain: str, corrected_plain: str
) -> tuple[TextEdit, ...]:
    """Return the edits that undo one item of the review: the student's words come back.

    Every hunk of the item is undone: a replacement gets the student's words back, a deletion
    puts them back where they were, and an insertion is removed.  The edits are in text order
    and disjoint, so the caller applies them last to first.
    """
    hunks = [change.hunk for change in change_group]
    edits: list[TextEdit] = []
    for index, hunk in enumerate(hunks):
        # A removal may take one adjacent space; it must not take the neighbour hunk's.
        low = hunks[index - 1].corrected_end if index else 0
        high = hunks[index + 1].corrected_start if index + 1 < len(hunks) else len(corrected_plain)
        words = raw_plain[hunk.raw_start : hunk.raw_end] if hunk.original else ""
        edits.append(
            fit_gap(
                corrected_plain,
                hunk.corrected_start,
                hunk.corrected_end,
                words,
                low=low,
                high=high,
            )
        )
    return tuple(edits)


def put_back(
    note: EditNote, aligned: AlignedReview, raw_plain: str, corrected_plain: str
) -> tuple[TextEdit, ...]:
    """Return the edits that put a taken-out edit back into the corrected text.

    The words the edit changed are found by carrying its span of the student's text forward
    through the current diff, and replaced by the model's wording.  ``()`` when a part of the
    edit cannot be put back: its words are no longer where the note says they are, or the
    teacher's own change stands there now — the card then says so and offers no button.
    """
    hunks = [change.hunk for change in aligned.changes]
    teacher = [change.hunk for change in aligned.changes if change.by_teacher]
    edits: list[TextEdit] = []
    for part in note.parts:
        if raw_plain[part.raw_start : part.raw_end] != part.original:
            return ()
        start, end = map_forward((part.raw_start, part.raw_end), hunks)
        if any(_touches(hunk, start, end) for hunk in teacher):
            return ()
        edits.append(fit_gap(corrected_plain, start, end, part.corrected))
    return tuple(edits)


def use_suggestion(
    item: AlignedUnclear, aligned: AlignedReview, raw_plain: str, corrected_plain: str
) -> tuple[TextEdit, ...]:
    """Return the edits that replace an unclear expression by the model's suggestion.

    The expression's span is carried forward through the current diff, so a suggestion on words
    the model also changed lands on the corrected wording.  ``()`` when the expression was not
    found in the text: there is nothing to replace.
    """
    if not item.anchored or item.start is None or item.end is None:
        return ()
    if not 0 <= item.start <= item.end <= len(raw_plain):
        return ()
    hunks = [change.hunk for change in aligned.changes]
    start, end = map_forward((item.start, item.end), hunks)
    return (fit_gap(corrected_plain, start, end, item.note.recommendation),)


def replace_words(
    corrected_spans: Sequence[tuple[int, int]],
    raw_span: tuple[int, int],
    aligned: AlignedReview,
    corrected_plain: str,
    text: str,
) -> tuple[TextEdit, ...]:
    """Return the edit that puts *text* in place of the words an item has in the corrected text.

    The words are the ones the item stands on now: its spans in the corrected text, so an
    insertion is replaced and not added to.  An item with no such span (a stretch the model left
    out) has the student's words there, which *raw_span* carries forward through the current
    diff.  ``()`` when the words are not in the text.
    """
    if corrected_spans:
        first = min(start for start, _end in corrected_spans)
        last = max(end for _start, end in corrected_spans)
    else:
        start, end = raw_span
        if not 0 <= start <= end:
            return ()
        first, last = map_forward((start, end), [change.hunk for change in aligned.changes])
    if not 0 <= first <= last <= len(corrected_plain):
        return ()
    return (fit_gap(corrected_plain, first, last, text),)


def suggestion_is_wording(note: UnclearNote) -> bool:
    """Whether the note's recommendation is a wording to use, not a question to ask.

    Step ③ answers with one string: either a clearer wording or the question to put to the
    student.  A question ends with ``?``; anything else is offered as *Use suggestion*.
    """
    text = note.recommendation.strip()
    return bool(text) and not text.endswith("?")


def _touches(hunk: Hunk, start: int, end: int) -> bool:
    """Whether the corrected span *start*..*end* touches *hunk* (a teacher's own change)."""
    if start == end:
        return hunk.corrected_start <= start <= hunk.corrected_end
    return start < hunk.corrected_end and hunk.corrected_start < end


# ── The teacher's work ────────────────────────────────────────────────────────

#: Version of a stored work file.  A file of a newer version is never read or overwritten.
WORK_VERSION = 2

#: The version a work file without "not task" entries is written as: an older app reads it whole.
_PLAIN_WORK_VERSION = 1


class WorkTooNewError(Exception):
    """A work file was written by a newer version of the app, so it is left alone."""


@dataclass(frozen=True)
class TranscriptionWork:
    """The teacher's transcription: what the student wrote, as they read it.

    Bound to nothing — it is the text of the document itself, checked against the scan.  It
    exists when the teacher fixed or checked the transcription, so *Checked* names the exact
    text it was given.
    """

    text: str
    text_format: TextFormat
    checked: bool = False


@dataclass(frozen=True)
class CorrectionsWork:
    """The teacher's corrections of one machine answer, and what they decided about it.

    *bound_to* is the :func:`proofreading_id` of the answer this was written on.  A new answer —
    other settings, a re-run, the same settings after the cache was emptied — has another id,
    and this part no longer applies: it is ignored on read and replaced on the next write.
    """

    bound_to: str
    text: str | None = None
    """The corrected text; ``None`` while it is the machine's own."""
    checked: bool = False
    looked_at: frozenset[str] = frozenset()
    """Keys of the items the teacher has seen (``"edit:3"``, ``"unclear:2"``)."""
    kept: frozenset[str] = frozenset()
    """Items the teacher decided to leave as they are; empty until the app offers that."""
    kept_under: str = ""
    """The correction config hash the teacher kept this answer over, so these settings do not
    ask again."""

    @property
    def worked_on(self) -> bool:
        """Whether the teacher put work into this answer that a new one would throw away.

        Looking at an item is not work: it is cheap to lose, and a run that proofreads again
        would otherwise never be able to.
        """
        return self.text is not None or self.checked or bool(self.kept)


@dataclass(frozen=True)
class CarriedAnswer:
    """The answer a reading fix left standing, as the corrections part binds to it.

    The window's commands build it from
    :func:`~teachers_teammate.domain.proofreading.carry.carry_reading_fix`: *bound_to* is the
    :func:`proofreading_id` of the carried answer, and *teacher_corrected* is the teacher's own
    corrected text with the same word changes made — ``None`` while it is the machine's own.
    *was_bound_to* is the :func:`proofreading_id` of the answer before the fix: only a part
    written on that answer is carried over with it.
    """

    bound_to: str
    was_bound_to: str
    teacher_corrected: str | None = None


@dataclass(frozen=True)
class TeacherWork:
    """Everything the teacher did to one document, keyed by the document's content."""

    source_hash: str
    """``compute_file_hash`` of the document: one essay has one work, whatever it is called."""
    name: str
    """The file name at the last write; for people looking at the folder, never a key."""
    transcription: TranscriptionWork | None = None
    corrections: CorrectionsWork | None = None
    not_task: tuple[str, ...] = ()
    """The lines of printed text the teacher proofreads after all, although a mark covers them."""

    @property
    def empty(self) -> bool:
        """Whether there is nothing left to store: the file is deleted."""
        return self.transcription is None and self.corrections is None and not self.not_task

    def to_dict(self) -> dict:
        """Return the stored shape of this work, ``version`` first.

        Only a work with "not task" entries is written as :data:`WORK_VERSION`: an older app
        would drop them on its next write, so it must leave such a file alone.
        """
        stored: dict = {
            "version": WORK_VERSION if self.not_task else _PLAIN_WORK_VERSION,
            "source_hash": self.source_hash,
            "name": self.name,
            "transcription": (
                None
                if self.transcription is None
                else {
                    "text": self.transcription.text,
                    "text_format": self.transcription.text_format,
                    "checked": self.transcription.checked,
                }
            ),
            "corrections": (
                None
                if self.corrections is None
                else {
                    "bound_to": self.corrections.bound_to,
                    "text": self.corrections.text,
                    "checked": self.corrections.checked,
                    "looked_at": sorted(self.corrections.looked_at),
                    "kept": sorted(self.corrections.kept),
                    "kept_under": self.corrections.kept_under,
                }
            ),
        }
        if self.not_task:
            stored["not_task"] = list(self.not_task)
        return stored

    @classmethod
    def from_dict(cls, raw: Mapping) -> TeacherWork:
        """Return the work stored in *raw*.

        Raises:
            WorkTooNewError: the file was written by a newer version of the app.
            ValueError: the file is not a work file.
        """
        version = raw.get("version")
        if not isinstance(version, int) or isinstance(version, bool):
            raise ValueError("work file without a version")
        if version > WORK_VERSION:
            raise WorkTooNewError(f"work file version {version} is newer than {WORK_VERSION}")
        source_hash = raw.get("source_hash")
        if not isinstance(source_hash, str) or not source_hash:
            raise ValueError("work file without a source hash")
        return cls(
            source_hash=source_hash,
            name=str(raw.get("name") or ""),
            transcription=_transcription_from(raw.get("transcription")),
            corrections=_corrections_from(raw.get("corrections")),
            not_task=tuple(str(line) for line in raw.get("not_task") or ()),
        )


def _transcription_from(raw: object) -> TranscriptionWork | None:
    """Return the transcription part stored in *raw*, or ``None`` when there is none."""
    if not isinstance(raw, Mapping):
        return None
    text = raw.get("text")
    if not isinstance(text, str):
        raise ValueError("transcription without a text")
    return TranscriptionWork(
        text=text,
        text_format=normalize_text_format(raw.get("text_format")),
        checked=bool(raw.get("checked", False)),
    )


def _corrections_from(raw: object) -> CorrectionsWork | None:
    """Return the corrections part stored in *raw*, or ``None`` when there is none."""
    if not isinstance(raw, Mapping):
        return None
    bound_to = raw.get("bound_to")
    if not isinstance(bound_to, str) or not bound_to:
        raise ValueError("corrections without the answer they were made on")
    text = raw.get("text")
    if text is not None and not isinstance(text, str):
        raise ValueError("the corrections text is not a text")
    return CorrectionsWork(
        bound_to=bound_to,
        text=text,
        checked=bool(raw.get("checked", False)),
        looked_at=frozenset(str(key) for key in raw.get("looked_at") or ()),
        kept=frozenset(str(key) for key in raw.get("kept") or ()),
        kept_under=str(raw.get("kept_under") or ""),
    )


def text_identity(text: str) -> str:
    """Return the identity of *text*: its SHA-256, so two equal texts are one text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def proofreading_id(source_identity: str, corrected: str, review: Mapping | None) -> str:
    """Return the identity of one machine answer: its source, its text and its review.

    The answer itself, not the settings that asked for it: two runs with identical settings
    answer differently (sampling), and the teacher's corrections belong to the answer they were
    written on.  The review is hashed with sorted keys, so its order does not matter.
    """
    payload = json.dumps(
        {"source": source_identity, "corrected": corrected, "review": review},
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class WorkStatus:
    """What the teacher changed and decided about one document, as a reader shows it.

    A summary of the work for the window: which texts they changed, what they checked, which
    items they looked at.  The texts themselves are in
    :class:`~.document_texts.DocumentTexts`; this says what to mark, so the queue and the Check
    tab do not read the parts themselves.
    """

    transcription_changed: bool = False
    transcription_checked: bool = False
    corrections_changed: bool = False
    corrections_checked: bool = False
    looked_at: frozenset[str] = frozenset()
    kept_over_settings: bool = False
    """The stored answer is stale only by its settings and was kept because they worked on it."""
    proofreading_id: str = ""
    """The identity of the stored answer; ``""`` without one that is current."""

    @property
    def checked_label(self) -> str:
        """``"checked"``, ``"text"`` or ``""`` — the wording itself is the window's."""
        if self.corrections_checked:
            return "checked"
        if self.transcription_checked:
            return "text"
        return ""


def with_not_task(work: TeacherWork, lines: Iterable[str]) -> TeacherWork:
    """Return *work* with *lines* proofread after all, although a mark covers them."""
    return replace(work, not_task=tuple(dict.fromkeys((*work.not_task, *lines))))


def without_not_task(work: TeacherWork) -> TeacherWork:
    """Return *work* with no line proofread after all: the marks hold again."""
    return replace(work, not_task=())


def without_corrections(work: TeacherWork) -> TeacherWork:
    """Return *work* without the corrections part: the answer it was written on is gone."""
    return replace(work, corrections=None)


def without_work_for_reading(work: TeacherWork) -> TeacherWork:
    """Return *work* without either part: the document is read again from its pages."""
    return replace(work, transcription=None, corrections=None)


def looked_at_progress(keys: Sequence[str], looked_at: Iterable[str]) -> tuple[int, int]:
    """Return ``(looked at, countable)`` over *keys*, the items the list counts.

    Only the keys the list has now count: an item that is gone (a correction taken out, a
    proofreading replaced) is not a thing the teacher still has to look at.
    """
    seen = set(looked_at)
    return sum(1 for key in keys if key in seen), len(keys)
