"""Per-file processing state persistence.

The JSON-backed key-value store that tracks what has been computed for each source document: it
loads, validates, saves and invalidates the records, and turns them into JSON and back.

What this module does NOT do
-----------------------------
- It does not define what a record holds — that is ``domain/document_state.py``.
- It does not decide *when* to invalidate stages — that is `domain/freshness.py`.
- It does not manage preview image paths — that is `PreviewImageStore`.
- It does not select the storage root directory — that is `storage_root.py`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import dataclasses
from dataclasses import asdict
import hashlib
import logging
from pathlib import Path
import threading

from ..domain.data_location import SentRecord
from ..domain.document_state import (
    CorrectionRecord,
    DocumentState,
    OcrResult,
    PreviewRecord,
    cleared_fields,
    cleared_preview_fields,
    reset_fields,
)
from ..domain.formatted_text import PLAIN
from ..domain.freshness import should_invalidate_preview_artifact
from ..domain.page_layout import LAYOUT_VERSION, ScanBox
from ..domain.stages import Stage, normalize_stage
from ..domain.teacher_work import text_identity
from ..messages import Message, detail, kind_of, message_from_record, message_record
from .json_record_file import JsonRecordFile, RecordPolicy
from .storage_root import document_identity, document_stem, source_path_of

_logger = logging.getLogger(__name__)


def compute_file_hash(path: Path) -> str:
    """Return SHA-256 hash for *path* using chunked reads."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


#: The hash of a file that did not change, by what ``stat`` says about it.  The window asks
#: for the hash of the open document on every card it shows and every mark it sets; reading
#: the file each time would be work for the GUI thread to do over and over.
_HASH_MEMO: dict[tuple[str, int, int, int], str] = {}
_HASH_MEMO_LIMIT = 512
_HASH_MEMO_LOCK = threading.Lock()


def compute_file_hash_cached(path: Path) -> str:
    """Return :func:`compute_file_hash` of *path*, read again only when the file changed.

    "Changed" is the file's size, modification time and identity: a file replaced by one of
    the same size within the clock's resolution is not noticed, which is why a run (the code
    that decides what a result belongs to) always reads the file with
    :func:`compute_file_hash`.
    """
    info = path.stat()
    key = (source_path_of(path), info.st_size, info.st_mtime_ns, info.st_ino)
    with _HASH_MEMO_LOCK:
        known = _HASH_MEMO.get(key)
    if known is not None:
        return known
    digest = compute_file_hash(path)
    with _HASH_MEMO_LOCK:
        if len(_HASH_MEMO) >= _HASH_MEMO_LIMIT:
            _HASH_MEMO.clear()
        _HASH_MEMO[key] = digest
    return digest


def _layout_rows(layout: Sequence[ScanBox]) -> list[dict]:
    """Return *layout* as the cache stores it."""
    return [box.to_dict() for box in layout]


def _inconsistent(state: DocumentState) -> bool:
    """Return whether *state* contradicts itself, so it must not be served as a result.

    A stage marked done without its text, or a downstream stage done without its prerequisite:
    each means the file has to be read (and sent) again rather than shown as finished.  A
    record of what was sent without its result is *not* in this list: it is only dropped
    (:func:`_without_orphan_sent`), because the expensive text recognition is still good.
    """
    if state.ocr_done and not state.reading:
        return True
    if state.correction_done and not state.answer_text:
        return True
    if state.evaluation_done and not state.evaluation_text:
        return True
    # Downstream stages cannot be done if their prerequisite isn't.
    return (state.correction_done or state.evaluation_done) and not state.ocr_done


def _is_current(state: DocumentState, input_file: Path) -> bool:
    """Return whether *state* was stored for exactly this file, as it is now."""
    if state.source_path != document_identity(input_file):
        return False
    try:
        return state.source_hash == compute_file_hash_cached(input_file)
    except OSError as exc:
        _logger.debug("Cannot hash %s, no state matches it: %s", input_file, kind_of(exc))
        return False


def _repaired_paths(state: DocumentState) -> DocumentState:
    """Return *state* with the previews that are no longer on disk dropped.

    The pages, the source image and the originals describe the preview: a path that is gone
    says nothing, so it is dropped, and *state* itself comes back when every path is there.
    """
    pages = _pages_still_there(state.page_images)
    source = _source_still_there(state.source_image, pages)
    # The originals are only worth listing for a preview that is there to compare them with.
    originals = _pages_still_there(state.original_images) if pages else []
    steps = state.preprocess_steps if pages else None
    if (pages, source, originals, steps) == (
        state.page_images,
        state.source_image,
        state.original_images,
        state.preprocess_steps,
    ):
        return state
    return dataclasses.replace(
        state,
        page_images=pages,
        source_image=source,
        original_images=originals,
        preprocess_steps=steps,
    )


def _pages_still_there(pages: Sequence[str]) -> list[str]:
    """Return the pages a teacher can still see: all of them, the first one, or none."""
    if pages and all(Path(page).exists() for page in pages):
        return list(pages)
    if pages and Path(pages[0]).exists():
        return [pages[0]]
    return []


def _source_still_there(source: str, pages: list[str]) -> str:
    """Return what the preview shows: the source image when it is there, else the first page."""
    if source and Path(source).exists():
        return source
    return pages[0] if pages else ""


def _without_orphan_sent(state: DocumentState) -> DocumentState:
    """Return *state* without the sent text and records whose result is not stored.

    The text that was sent and the record of how it was sent belong to their result.  Without
    it they say nothing true, so they are dropped on load; the recognised text next to them
    stays valid and is not read (or sent) again.
    """
    updates: dict[str, object] = {}
    if not state.correction_done:
        if state.sent_text:
            updates["sent_text"] = ""
        if state.sent_map is not None:
            updates["sent_map"] = None
        if state.sent is not None:
            updates["sent"] = None
    if not state.evaluation_done and state.evaluation_sent is not None:
        updates["evaluation_sent"] = None
    return dataclasses.replace(state, **updates) if updates else state


#: The record version this app writes.
SCHEMA_VERSION = 5

#: The record version whose remarks were sentences instead of messages.
_SENTENCE_REMARK_VERSION = 4

#: The record version before the texts were renamed, and the names it wrote them under.
PREVIOUS_SCHEMA_VERSION = 3

#: The names the record used for its texts before, and the names this version reads them under.
_UPGRADED_FIELDS: Mapping[str, str] = {
    "raw_text": "reading",
    "raw_text_format": "text_format",
    "raw_layout": "reading_layout",
    "correction_text": "answer_text",
    "correction_review": "answer_review",
    "correction_warning": "answer_warning",
    "correction_sent_text": "sent_text",
    "correction_sent_map": "sent_map",
    "correction_sent": "sent",
    "correction_source_hash": "answer_source_hash",
}


def _upgraded(raw: dict) -> dict:
    """Return *raw* under the names this version reads, one version at a time.

    A known older record is read as it is, not dropped: what a run took from it — the reading,
    the answer, the layout, what was sent — is worth more than the reading again.
    """
    if raw.get("schema_version") == PREVIOUS_SCHEMA_VERSION:
        raw = _renamed(raw)
    if raw.get("schema_version") == _SENTENCE_REMARK_VERSION:
        raw = _remarks_as_messages(raw)
    return raw


def _renamed(raw: dict) -> dict:
    """Return *raw* under the names this version reads, still holding sentence remarks."""
    renamed = {now: raw[was] for was, now in _UPGRADED_FIELDS.items() if was in raw}
    return {**raw, **renamed, "schema_version": _SENTENCE_REMARK_VERSION}


def _remarks_as_messages(raw: dict) -> dict:
    """Return *raw* with each stored sentence of a remark read as the message that says it."""
    for was, now in _SENTENCE_REMARK_FIELDS.items():
        said = raw.get(was, "")
        raw = {key: value for key, value in raw.items() if key != was}
        raw[now] = [message_record(detail(said))] if said else []
    return {**raw, "schema_version": SCHEMA_VERSION}


#: The remark fields an older record kept as one sentence, and the message lists they read as.
_SENTENCE_REMARK_FIELDS: Mapping[str, str] = {
    "answer_warning": "answer_warnings",
    "evaluation_warning": "evaluation_warnings",
}


#: The bytes of a stored record: two indented levels, its own key order, the version as a field of
#: the record itself.  A record of another version — or one that cannot be read — is skipped with a
#: log: what a run did is made again, and a log line never holds the document's text.
_POLICY = RecordPolicy(
    version_key="schema_version",
    versions=(SCHEMA_VERSION,),
    upgrade=_upgraded,
)


#: One lock per document, taken by every write of its record.  The window and a run write the
#: same record, and a write that was decided on an answer must not overwrite a newer one.
_ANSWER_LOCKS: dict[str, threading.RLock] = {}
_ANSWER_LOCKS_LOCK = threading.Lock()


def _answer_lock(input_file: Path) -> threading.RLock:
    """Return the lock that guards the record of *input_file*."""
    key = source_path_of(input_file)
    with _ANSWER_LOCKS_LOCK:
        return _ANSWER_LOCKS.setdefault(key, threading.RLock())


def _answer_of(state: DocumentState) -> tuple[str, str]:
    """Return what a decision about a document's answer was made on: its text and its source."""
    return (state.answer_text, state.answer_source_hash)


def _remarks_of(records: object) -> tuple[Message, ...]:
    """Return the remarks *records* holds: one this version cannot word is left out."""
    if not isinstance(records, list):
        return ()
    said = (message_from_record(record) for record in records)
    return tuple(message for message in said if message is not None)


def _record_of(state: DocumentState) -> dict:
    """Return *state* as the dict this store writes, its remarks as records."""
    quiet = dataclasses.replace(state, answer_warnings=(), evaluation_warnings=())
    data = asdict(quiet)
    data["answer_warnings"] = [message_record(m) for m in state.answer_warnings]
    data["evaluation_warnings"] = [message_record(m) for m in state.evaluation_warnings]
    return data


class StateRepository:
    """Persistence service for loading, validating, and invalidating state records."""

    def __init__(self, state_root: Path) -> None:
        # Created by the first write, so a reader over an output folder writes nothing.
        self._state_root = state_root

    def state_path_for_input(self, input_file: Path) -> Path:
        return self._state_root / f"{document_stem(input_file)}.json"

    def create(self, input_file: Path, source_hash: str) -> DocumentState:
        """Create a new empty state record for *input_file*."""
        return DocumentState(
            schema_version=SCHEMA_VERSION,
            source_path=document_identity(input_file),
            source_hash=source_hash,
            text_format=PLAIN,
        )

    def load_or_create(self, input_file: Path, source_hash: str) -> DocumentState:
        """Return a valid state for *input_file* or a fresh empty record."""
        state = self.load_valid(input_file)
        return state if state is not None else self.create(input_file, source_hash)

    def load(self, input_file: Path) -> DocumentState | None:
        path = self.state_path_for_input(input_file)
        raw = JsonRecordFile(path, _POLICY).read().data
        if raw is None:  # nothing stored for the document, or nothing this version reads
            return None
        try:
            known = {field.name for field in dataclasses.fields(DocumentState)}
            # Fields dropped by newer versions are ignored rather than discarding the cache.
            values = {key: value for key, value in raw.items() if key in known}
            # A record written before notations were tracked holds plain-looking text: this is
            # the one place the storage rule lives, so no field of the record guesses it.
            values.setdefault("text_format", PLAIN)
            for name in _SENTENCE_REMARK_FIELDS.values():
                values[name] = _remarks_of(raw.get(name, []))
            state = DocumentState(**values)
            # A record written before the app kept every page has one page and one original:
            # fold them into the lists the rest of the app reads.
            if not state.page_images and raw.get("preview_img"):
                state = dataclasses.replace(state, page_images=[raw["preview_img"]])
            if not state.original_images and raw.get("original_img"):
                state = dataclasses.replace(state, original_images=[raw["original_img"]])
        except (OSError, TypeError, ValueError) as exc:
            _logger.warning(
                "Cannot read %s, the document is processed from scratch: %s", path, kind_of(exc)
            )
            return None
        if "text_format" not in raw and self._is_unrecognised_markup(state.reading):
            # Written before notations were tracked: this OCR text is raw model markup that
            # would be shown (and corrected) as literal text.  Treat it as missing so the
            # document is re-processed; plain-looking legacy text stays valid.
            return None
        return state

    @staticmethod
    def _is_unrecognised_markup(
        reading: str,
    ) -> bool:
        if not reading:
            return False
        from .ocr_formats import looks_like_markup  # noqa: PLC0415

        return looks_like_markup(reading)

    def save(self, input_file: Path, state: DocumentState) -> None:
        with _answer_lock(input_file):
            JsonRecordFile(self.state_path_for_input(input_file), _POLICY).write(_record_of(state))

    def locked(self, input_file: Path) -> threading.RLock:
        """Return the lock every write of *input_file*'s record takes.

        Held around a read, a decision and its writes, it keeps a run from storing an answer in
        between.
        """
        return _answer_lock(input_file)

    def record_preview_artifact(
        self, input_file: Path, state: DocumentState, record: PreviewRecord
    ) -> DocumentState:
        """Persist preview artifact paths without changing downstream stage data.

        The record's ``preview_img`` is the first of its ``page_images``: the two cannot
        disagree.  Without them only ``preview_img`` is stored as a page.
        """
        pages = list(record.page_images) or ([record.preview_img] if record.preview_img else [])
        new_state = dataclasses.replace(
            state,
            source_image=record.source_image,
            preview_config_hash=record.preview_config_hash,
            preprocess_steps=(
                None if record.preprocess_steps is None else list(record.preprocess_steps)
            ),
            page_images=pages,
            original_images=list(record.original_images),
        )
        self.save(input_file, new_state)
        return new_state

    def record_ocr_result(
        self,
        input_file: Path,
        state: DocumentState,
        record: OcrResult,
    ) -> DocumentState:
        """Persist OCR output and invalidate downstream stages."""
        pages = list(state.page_images)
        if record.preview_img:
            if pages:
                pages[0] = record.preview_img
            else:
                pages = [record.preview_img]
        new_state = dataclasses.replace(
            state,
            source_hash=record.source_hash,
            source_image=record.source_image,
            reading=record.reading,
            text_format=record.text_format,
            reading_layout=_layout_rows(record.layout),
            layout_version=LAYOUT_VERSION if record.layout else 0,
            layout_source=text_identity(record.reading) if record.layout else "",
            ocr_done=bool(record.reading),
            ocr_config_hash=record.ocr_config_hash,
            preview_config_hash=record.preview_config_hash,
            page_images=pages,
            **cleared_fields(Stage.CORRECTION),
            **cleared_fields(Stage.EVALUATION),
        )
        self.save(input_file, new_state)
        return new_state

    def record_correction_result(
        self, input_file: Path, state: DocumentState, record: CorrectionRecord
    ) -> DocumentState:
        """Persist correction output and invalidate evaluation output.

        The corrector answers in the notation of the text it was given, so the correction
        shares the state's ``text_format``.  The record's ``answer_review`` is the review
        payload of a structured proofreading answer, or ``None`` in corrections-only mode;
        its ``answer_warnings`` say why a file has no review or an incomplete one.  Its
        ``sent_text`` and ``sent_map`` are the text the proofreading was made from and its
        placeholder map (only when names were hidden), and its ``sent`` says how it was sent;
        its ``source_hash`` is the ``text_identity`` of that transcription, so a proofreading
        made from a text the document no longer has is stale.
        """
        new_state = dataclasses.replace(
            state,
            correction_done=bool(record.answer_text),
            answer_text=record.answer_text,
            answer_review=record.answer_review,
            answer_warnings=record.answer_warnings,
            sent_text=record.sent_text,
            sent_map=record.sent_map,
            sent=record.sent.to_dict() if record.sent is not None else None,
            correction_config_hash=record.correction_config_hash,
            answer_source_hash=record.source_hash,
            **cleared_fields(Stage.EVALUATION),
        )
        self.save(input_file, new_state)
        return new_state

    def add_task_passages(self, input_file: Path, passages: Sequence[str]) -> bool:
        """Store *passages* with *input_file* as its printed text; return whether any was new.

        A mark is only ever added: the marks the document has stay.  What the marks cover enters
        the document's proofreading key, so a stored proofreading that was made without them is
        out of date (the queue sees that on its own).
        """
        state = self.load_valid(input_file)
        if state is None:
            return False
        known = set(state.task_marks)
        added = [passage for passage in passages if passage not in known]
        if not added:
            return False
        self.save(
            input_file,
            dataclasses.replace(state, task_passages=[*state.task_passages, *added]),
        )
        return True

    def carry_correction(
        self,
        input_file: Path,
        state: DocumentState,
        *,
        corrected: str,
        review: dict | None,
        source_hash: str,
    ) -> DocumentState | None:
        """Persist a proofreading that a reading fix carried over to the new transcription.

        *corrected* and *review* are the answered text and its explanations with the fix made, and
        *source_hash* is the ``text_identity`` of the transcription they were carried into, so the
        proofreading is current again.  The settings, the text that was sent and the warning stay:
        they describe this answer.  The content review was made from the old text, so it is one
        model call to redo and is cleared.

        Returns:
            The stored state, or ``None`` when another answer was stored since *state* was read.
        """
        return self._save_unless_answered(
            input_file,
            state,
            lambda current: dataclasses.replace(
                current,
                correction_done=bool(corrected),
                answer_text=corrected,
                answer_review=review,
                answer_source_hash=source_hash,
                **cleared_fields(Stage.EVALUATION),
            ),
        )

    def reset_correction(self, input_file: Path, state: DocumentState) -> DocumentState | None:
        """Reset the stored proofreading, as a fix that carried it over nothing leaves it.

        Returns:
            The stored state, or ``None`` when another answer was stored since *state* was read.
        """
        return self._save_unless_answered(
            input_file,
            state,
            lambda current: dataclasses.replace(current, **reset_fields(Stage.CORRECTION)),
        )

    def _save_unless_answered(
        self,
        input_file: Path,
        state: DocumentState,
        change: Callable[[DocumentState], DocumentState],
    ) -> DocumentState | None:
        """Store *change* of the record, unless its answer is another one than *state* has.

        The answer is what a write of the teacher's side is decided on, so a run that stored a new
        one meanwhile is not overwritten.  The check and the write run under the document's lock,
        which every write of the record takes, on the record as it is on disk.
        """
        with _answer_lock(input_file):
            current = self.load(input_file)
            if current is None or _answer_of(current) != _answer_of(state):
                return None
            new_state = change(current)
            self.save(input_file, new_state)
            return new_state

    def record_evaluation_result(
        self,
        input_file: Path,
        state: DocumentState,
        *,
        evaluation_text: str,
        eval_config_hash: str,
        evaluation_warnings: tuple[Message, ...] = (),
        sent: SentRecord | None = None,
    ) -> DocumentState:
        """Persist evaluation output without changing earlier stages.

        *sent* says how the reviewed text was sent; it is stored with the result.
        """
        new_state = dataclasses.replace(
            state,
            evaluation_done=bool(evaluation_text),
            evaluation_text=evaluation_text,
            evaluation_warnings=evaluation_warnings,
            evaluation_sent=sent.to_dict() if sent is not None else None,
            eval_config_hash=eval_config_hash,
        )
        self.save(input_file, new_state)
        return new_state

    def reconcile(
        self,
        input_file: Path,
        state: DocumentState,
        *,
        source_hash: str,
        stale_stage: Stage | None,
        preview_config_hash: str,
    ) -> DocumentState:
        """Apply the freshness verdict to *state* and save it once.

        *stale_stage* is the earliest stage the current settings read again
        (:func:`~teachers_teammate.domain.freshness.first_stale_stage_for_hashes`), worked out
        by the caller from the teacher's work; *preview_config_hash* is the hash the current
        image preparation asks for.  Both are applied in memory, so one reconcile writes the
        file once.
        """
        updates: dict[str, object] = {"source_hash": source_hash}
        if stale_stage is not None:
            updates.update(reset_fields(stale_stage))
        if should_invalidate_preview_artifact(
            current_preview_config_hash=state.preview_config_hash,
            expected_preview_config_hash=preview_config_hash,
            has_preview_artifact=bool(state.preview_img or state.source_image),
        ):
            updates.update(cleared_preview_fields())
        updates["preview_config_hash"] = preview_config_hash
        new_state = dataclasses.replace(state, **updates)
        self.save(input_file, new_state)
        return new_state

    def reset_from_stage(
        self,
        input_file: Path,
        state: DocumentState,
        stage: Stage | str,
    ) -> DocumentState:
        """Reset a loaded state from *stage* onward and persist the change.

        Note: artifact files on disk are *not* deleted here.  Callers that hold
        a :class:`~infrastructure.preview_image_store.PreviewImageStore` must
        call :meth:`~PreviewImageStore.delete_preview_artifacts` themselves when
        ``policy.clear_preview_artifacts`` is ``True``.
        """
        new_state = dataclasses.replace(state, **reset_fields(normalize_stage(stage)))
        self.save(input_file, new_state)
        return new_state

    def load_valid(self, input_file: Path) -> DocumentState | None:
        """Return the stored state of *input_file*, or ``None`` when it does not describe it."""
        state = self.load(input_file)
        if state is None or not _is_current(state, input_file):
            return None
        if _inconsistent(state):
            return None
        return _repaired_paths(_without_orphan_sent(state))

    def invalidate_from_stage(self, input_file: Path, stage: str) -> DocumentState | None:
        state = self.load_valid(input_file)
        if state is None:
            return None
        return self.reset_from_stage(input_file, state, stage)
