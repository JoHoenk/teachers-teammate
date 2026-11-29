"""Unit tests for the one door to a document's texts (``infrastructure/document_store.py``)."""

from __future__ import annotations

import json
from pathlib import Path
import threading
from unittest.mock import patch

import pytest

from dataclasses import replace

from teachers_teammate.domain.document_texts import (
    check,
    drop_unbound_corrections,
    fix_reading,
    look_at,
)
from teachers_teammate.domain.proofreading.carry import ReadingFix
from teachers_teammate.domain.proofreading.review import CorrectionReview
from teachers_teammate.domain.teacher_work import (
    WORK_VERSION,
    CorrectionsWork,
    TranscriptionWork,
    WorkTooNewError,
    text_identity,
)
from teachers_teammate.infrastructure.document_store import FileDocumentStore
from teachers_teammate.infrastructure.ocr_formats import text_of
from teachers_teammate.infrastructure.state_repository import (
    OcrResultRecord,
    StateRepository,
    compute_file_hash,
)
from teachers_teammate.infrastructure.teacher_work_store import TeacherWorkStore

READING = "Ich habe ein grosse Hund gesehen."
ANSWER = "Ich habe einen großen Hund gesehen."


def _document(tmp_path: Path, *, corrected: str = "") -> tuple[FileDocumentStore, Path]:
    """Return the store of one document under *tmp_path*, and the file it belongs to."""
    _, store, source = _with_cache(tmp_path, corrected=corrected)
    return store, source


def _with_cache(
    tmp_path: Path, *, corrected: str = ""
) -> tuple[StateRepository, FileDocumentStore, Path]:
    """Return the cache, the store and the file of one document under *tmp_path*."""
    source = tmp_path / "input" / "essay.txt"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text(READING)
    repo = StateRepository(tmp_path / "state")
    state = repo.record_ocr_result(
        source,
        repo.load_or_create(source, compute_file_hash(source)),
        OcrResultRecord(
            source_hash=compute_file_hash(source),
            reading=READING,
            preview_img="",
            source_image="",
            ocr_config_hash="ocr",
            preview_config_hash="",
            text_format="plain",
        ),
    )
    if corrected:
        repo.record_correction_result(
            source,
            state,
            answer_text=corrected,
            correction_config_hash="corr",
            answer_review=None,
            source_hash=text_identity(READING),
        )
    return repo, FileDocumentStore(repo, TeacherWorkStore(tmp_path / "work")), source


@pytest.mark.unit
def test_a_document_neither_store_knows_is_nothing(tmp_path: Path) -> None:
    """
    Given  a cache without a result for the file and no work either
    When   the store loads it
    Then   it says there is nothing
    """
    store = FileDocumentStore(
        StateRepository(tmp_path / "state"), TeacherWorkStore(tmp_path / "work")
    )
    source = tmp_path / "essay.txt"
    source.write_text(READING)

    assert store.load(source) is None


@pytest.mark.unit
def test_an_event_of_a_document_the_cache_does_not_hold_runs_on_its_work(tmp_path: Path) -> None:
    """
    Given  a document the cache holds no result for, whose corrections the teacher worked on
    When   the corrections that belong to no answer are dropped through the store
    Then   the work is what changed, and nothing of the cache is written
    """
    store = FileDocumentStore(
        StateRepository(tmp_path / "state"), TeacherWorkStore(tmp_path / "work")
    )
    source = tmp_path / "essay.txt"
    source.write_text(READING)
    TeacherWorkStore(tmp_path / "work").update(
        compute_file_hash(source),
        source.name,
        lambda work: replace(
            work,
            transcription=TranscriptionWork(text=READING, text_format="plain"),
            corrections=CorrectionsWork(bound_to="never stored", text="Neu"),
        ),
    )

    changed = store.change(source, drop_unbound_corrections)

    assert changed is not None
    assert changed.texts.work_or_raise().corrections is None
    stored = store.load(source)
    assert stored is not None and stored.state is None
    assert stored.work is not None and stored.work.transcription is not None


@pytest.mark.unit
def test_the_texts_are_the_reading_and_the_answering_text(tmp_path: Path) -> None:
    """
    Given  a document the machine read and proofread
    When   the store loads it
    Then   its transcription is the reading and its corrected text the answer
    """
    store, source = _document(tmp_path, corrected=ANSWER)

    stored = store.load(source)

    assert stored is not None and stored.state is not None and stored.texts is not None
    assert stored.texts.transcription.source == READING
    assert stored.texts.corrected == ANSWER
    assert stored.texts.proofreading_id


@pytest.mark.unit
def test_a_change_is_stored_and_read_back(tmp_path: Path) -> None:
    """
    Given  a document the teacher fixed the transcription of
    When   the store runs the fix and then loads the document again
    Then   the teacher's text is what the document has
    """
    store, source = _document(tmp_path)

    changed = store.change(
        source, lambda texts: fix_reading(texts, text_of("Ein anderer Text.", "plain"))
    )
    loaded = store.load(source)

    assert changed is not None
    assert loaded is not None and loaded.texts is not None
    assert loaded.texts.transcription.source == "Ein anderer Text."
    assert loaded.texts.reading.source == READING


@pytest.mark.unit
def test_a_change_runs_on_the_work_the_store_holds(tmp_path: Path) -> None:
    """
    Given  a document with one item looked at
    When   another item is looked at through the store
    Then   both are stored: the change saw the work the store holds, not an empty one
    """
    store, source = _document(tmp_path, corrected=ANSWER)

    store.change(source, lambda texts: look_at(texts, ["edit:1"]))
    changed = store.change(source, lambda texts: look_at(texts, ["unclear:2"]))

    assert changed is not None
    corrections = changed.texts.corrections
    assert corrections is not None
    assert corrections.looked_at == frozenset({"edit:1", "unclear:2"})


@pytest.mark.unit
def test_a_change_that_leaves_the_answer_alone_keeps_it(tmp_path: Path) -> None:
    """
    Given  a proofread document marked as checked
    When   the store loads it again
    Then   the answer, its check and its review are all there
    """
    store, source = _document(tmp_path, corrected=ANSWER)

    store.change(source, lambda texts: check(texts, True))

    stored = store.load(source)
    assert stored is not None and stored.texts is not None
    assert stored.texts.answer is not None
    assert stored.texts.answer.review is None
    assert stored.texts.corrections is not None
    assert stored.texts.corrections.checked


@pytest.mark.unit
def test_an_unchecked_document_is_read_back_unchecked(tmp_path: Path) -> None:
    """
    Given  a document whose text the teacher checked
    When   they take the check back through the store
    Then   nothing of it is left: the work file is gone and the reading is all the document has
    """
    store, source = _document(tmp_path)
    changed = store.change(source, lambda texts: check(texts, True))
    assert changed is not None and changed.texts.work is not None
    assert not changed.texts.work.empty

    store.change(source, lambda texts: check(texts, False))

    stored = store.load(source)
    assert stored is not None and stored.texts is not None
    assert stored.texts.work is None
    assert stored.texts.transcription.source == READING
    assert not list((tmp_path / "work").glob("*.json"))


@pytest.mark.unit
def test_a_work_file_of_a_newer_version_is_left_alone(tmp_path: Path) -> None:
    """
    Given  a work file written by a newer version of the app
    When   the store is asked to change the document
    Then   it refuses, and what the newer version wrote is still there
    """
    store, source = _document(tmp_path)
    path = (tmp_path / "work") / f"{compute_file_hash(source)}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    newer = {"version": WORK_VERSION + 1, "source_hash": compute_file_hash(source)}
    path.write_text(json.dumps(newer))
    store.load(source)

    with pytest.raises(WorkTooNewError):
        store.change(
            source, lambda texts: fix_reading(texts, text_of("Ein anderer Text.", "plain"))
        )

    assert json.loads(path.read_text()) == newer


@pytest.mark.unit
def test_the_review_of_a_stored_answer_is_read_back(tmp_path: Path) -> None:
    """
    Given  a proofread document whose review the machine wrote
    When   the store loads it
    Then   the review is part of the answer, so its offsets stay usable
    """
    source = tmp_path / "input" / "essay.txt"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text(READING)
    repo = StateRepository(tmp_path / "state")
    state = repo.record_ocr_result(
        source,
        repo.load_or_create(source, compute_file_hash(source)),
        OcrResultRecord(
            source_hash=compute_file_hash(source),
            reading=READING,
            preview_img="",
            source_image="",
            ocr_config_hash="ocr",
            preview_config_hash="",
            text_format="plain",
        ),
    )
    review = CorrectionReview().to_dict()
    repo.record_correction_result(
        source,
        state,
        answer_text=ANSWER,
        correction_config_hash="corr",
        answer_review=review,
        source_hash=text_identity(READING),
    )

    stored = FileDocumentStore(repo, TeacherWorkStore(tmp_path / "work")).load(source)

    assert stored is not None and stored.texts is not None
    assert stored.texts.answer is not None
    assert stored.texts.answer.review == review


#: The reading with one character of layout changed: a fix no correction touches.
REFORMATTED = "Ich habe ein grosse Hund gesehen!"


@pytest.mark.unit
def test_a_carried_fix_is_stored_in_the_cache(tmp_path: Path) -> None:
    """
    Given  a proofread document
    When   the teacher fixes a character the proofreading did not change
    Then   the store says it carried the answer, and the cache holds it over the new text
    """
    repo, store, source = _with_cache(tmp_path, corrected=ANSWER)

    changed = store.change(source, lambda texts: fix_reading(texts, text_of(REFORMATTED, "plain")))

    state = repo.load_valid(source)
    assert changed is not None and changed.reading_fix is ReadingFix.CARRIED
    assert state is not None
    assert (state.answer_text, state.answer_source_hash) == (
        ANSWER.replace("gesehen.", "gesehen!"),
        text_identity(REFORMATTED),
    )


@pytest.mark.unit
def test_a_fix_in_a_correction_clears_the_stored_answer(tmp_path: Path) -> None:
    """
    Given  a proofread document
    When   the teacher fixes a word the proofreading changed
    Then   the store says the fix touched a correction, and the cache holds no answer any more
    """
    repo, store, source = _with_cache(tmp_path, corrected=ANSWER)

    changed = store.change(
        source,
        lambda texts: fix_reading(texts, text_of("Ich habe ein grosser Hund gesehen.", "plain")),
    )

    state = repo.load_valid(source)
    assert changed is not None and changed.reading_fix is ReadingFix.TOUCHED_CORRECTION
    assert state is not None and state.correction_done is False


@pytest.mark.unit
def test_an_answer_stored_meanwhile_is_not_overwritten(tmp_path: Path) -> None:
    """
    Given  a proofread document a run is answering while the teacher fixes the reading
    When   the fix's answer reaches the cache
    Then   the run's answer stands, and the fix says its own was not carried
    """
    repo, store, source = _with_cache(tmp_path, corrected=ANSWER)
    carry = repo.carry_correction

    def answered_meanwhile(*args, **kwargs):
        """Store another answer first: that is the one the document has now."""
        state = repo.load_valid(source)
        assert state is not None
        repo.record_correction_result(
            source,
            state,
            answer_text="Ein neuer Text.",
            correction_config_hash="corr",
            source_hash=text_identity(READING),
        )
        return carry(*args, **kwargs)

    with patch.object(repo, "carry_correction", side_effect=answered_meanwhile):
        changed = store.change(
            source, lambda texts: fix_reading(texts, text_of(REFORMATTED, "plain"))
        )

    state = repo.load_valid(source)
    assert changed is not None and changed.reading_fix is ReadingFix.NOT_CARRIED
    assert state is not None and state.answer_text == "Ein neuer Text."


@pytest.mark.unit
def test_a_cache_write_that_fails_leaves_the_stored_answer_and_says_so(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """
    Given  a proofread document whose cache cannot be written
    When   the teacher fixes a character the proofreading did not change
    Then   the stored answer stays as it was, the failure is logged once, and nothing is carried
    """
    repo, store, source = _with_cache(tmp_path, corrected=ANSWER)

    with (
        caplog.at_level("WARNING"),
        patch.object(repo, "carry_correction", side_effect=OSError("read-only")),
    ):
        changed = store.change(
            source, lambda texts: fix_reading(texts, text_of(REFORMATTED, "plain"))
        )

    state = repo.load_valid(source)
    assert changed is not None and changed.reading_fix is ReadingFix.NOT_CARRIED
    assert state is not None
    assert (state.answer_text, state.answer_source_hash) == (ANSWER, text_identity(READING))
    warnings = [record for record in caplog.records if "essay.txt" in record.getMessage()]
    assert len(warnings) == 1


@pytest.mark.unit
def test_a_rerun_of_the_content_review_does_not_open_the_work(tmp_path: Path) -> None:
    """
    Given  a proofread document whose work file was written by a newer version of the app
    When   the content review is dropped for a re-run
    Then   the cache is reset, and the work file is neither needed nor touched
    """
    repo, store, source = _with_cache(tmp_path, corrected=ANSWER)
    path = (tmp_path / "work") / f"{compute_file_hash(source)}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    newer = {"version": WORK_VERSION + 1, "source_hash": compute_file_hash(source)}
    path.write_text(json.dumps(newer))

    assert store.forget_from_stage(source, "evaluation") is True

    assert json.loads(path.read_text()) == newer
    state = repo.load_valid(source)
    assert state is not None and state.correction_done


@pytest.mark.unit
def test_an_event_on_the_decisions_leaves_a_stale_answer_stored(tmp_path: Path) -> None:
    """
    Given  a proofread document whose stored answer was made from another transcription
    When   the teacher marks the document as checked
    Then   the stored answer and what was sent stay: the check did not make it stale
    """
    repo, store, source = _with_cache(tmp_path, corrected=ANSWER)
    state = repo.load_valid(source)
    assert state is not None
    repo.save(source, replace(state, answer_source_hash=text_identity("Ein anderer Text.")))

    store.change(source, lambda texts: check(texts, True))

    state = repo.load_valid(source)
    assert state is not None and state.answer_text == ANSWER


@pytest.mark.unit
def test_a_run_waits_for_a_change_in_progress(tmp_path: Path) -> None:
    """
    Given  the record of a document held by a change of the window
    When   a run stores its answer meanwhile
    Then   the run's write waits until the change is done, so it is not lost under it
    """
    repo, _store, source = _with_cache(tmp_path, corrected=ANSWER)
    state = repo.load_valid(source)
    assert state is not None

    def run_answers() -> None:
        """Store the run's answer, as a run thread does."""
        repo.record_correction_result(
            source, state, answer_text="Ein neuer Text.", correction_config_hash="corr"
        )

    with repo.locked(source):
        run = threading.Thread(target=run_answers)
        run.start()
        run.join(timeout=0.2)
        waited = run.is_alive()
    run.join()

    stored = repo.load_valid(source)
    assert waited
    assert stored is not None and stored.answer_text == "Ein neuer Text."


@pytest.mark.unit
def test_a_reader_that_needs_a_result_does_not_look_for_work(tmp_path: Path) -> None:
    """
    Given  a document the cache holds no result for
    When   it is loaded for a reader that needs a result
    Then   there is nothing, and the file is not read for its hash
    """
    store = FileDocumentStore(
        StateRepository(tmp_path / "state"), TeacherWorkStore(tmp_path / "work")
    )
    source = tmp_path / "essay.txt"
    source.write_text(READING)

    with patch(
        "teachers_teammate.infrastructure.document_store.compute_file_hash_cached"
    ) as hashed:
        assert store.load(source, results_only=True) is None

    hashed.assert_not_called()
