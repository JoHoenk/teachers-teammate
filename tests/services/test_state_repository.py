"""Unit tests for teachers_teammate.infrastructure.state_repository."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import dataclasses

from teachers_teammate.domain.proofreading.edits import EditPart
from teachers_teammate.domain.proofreading.review import CorrectionReview, EditNote
from teachers_teammate.domain.data_location import SentRecord
from teachers_teammate.domain.document_view import to_view
from teachers_teammate.domain.freshness import StageHashes, first_stale_stage_for_hashes
from teachers_teammate.domain.stages import STAGE_ORDER, Stage
from teachers_teammate.domain.document_state import (
    CorrectionRecord,
    DocumentState,
    OcrResult,
    PreviewRecord,
    document_texts_of,
    stored_layout,
)
from teachers_teammate.domain.page_layout import LAYOUT_VERSION, ScanBox
from teachers_teammate.domain.teacher_work import (
    CorrectionsWork,
    TeacherWork,
    proofreading_id,
    text_identity,
)
from teachers_teammate.domain.freshness import compute_config_hash
from teachers_teammate.infrastructure.state_repository import (
    SCHEMA_VERSION,
    StateRepository,
    compute_file_hash,
)
from teachers_teammate.infrastructure import storage_root
from teachers_teammate.domain.text import text_of
from teachers_teammate.infrastructure.storage_root import document_stem
from teachers_teammate.messages import detail, message_record


# ── Helpers ────────────────────────────────────────────────────────────────


def _repo(tmp_path: Path) -> StateRepository:
    return StateRepository(tmp_path / "state")


def _source_file(tmp_path: Path, name: str = "doc.txt", content: str = "content") -> Path:
    path = tmp_path / name
    path.write_text(content, encoding="utf-8")
    return path


def _sent(provider: str = "ollama", names_hidden: int = 2) -> SentRecord:
    return SentRecord(
        provider=provider,
        model="qwen3.5:9b",
        endpoint="http://127.0.0.1:11434",
        names_hidden=names_hidden,
        hiding_on=names_hidden > 0,
        privacy="privacy-hash",
    )


def _processed_state(repo: StateRepository, source: Path, source_hash: str) -> DocumentState:
    """Return a state with both text stages done and a sent record for each."""
    return dataclasses.replace(
        repo.create(source, source_hash),
        ocr_done=True,
        reading="raw",
        correction_done=True,
        answer_text="corrected",
        sent_text="raw with <PERSON_1>",
        sent_map={"<PERSON_1>": "Anna"},
        sent=_sent().to_dict(),
        evaluation_done=True,
        evaluation_text="evaluated",
        evaluation_sent=_sent(names_hidden=0).to_dict(),
    )


# ── compute_file_hash ──────────────────────────────────────────────────────


def test_compute_file_hash_returns_hex_string(tmp_path: Path) -> None:
    """
    Given  a file with known content
    When   compute_file_hash() is called
    Then   a non-empty hex string is returned
    """
    f = _source_file(tmp_path, content="hello")
    h = compute_file_hash(f)
    assert len(h) == 64  # SHA-256 hex digest
    assert all(c in "0123456789abcdef" for c in h)


def test_compute_file_hash_is_deterministic(tmp_path: Path) -> None:
    """
    Given  the same file read twice
    When   compute_file_hash() is called both times
    Then   both results are identical
    """
    f = _source_file(tmp_path, content="deterministic")
    assert compute_file_hash(f) == compute_file_hash(f)


def test_compute_file_hash_differs_for_different_content(tmp_path: Path) -> None:
    """
    Given  two files with different content
    When   compute_file_hash() is called on each
    Then   the hashes are different
    """
    f1 = _source_file(tmp_path, "a.txt", "alpha")
    f2 = _source_file(tmp_path, "b.txt", "beta")
    assert compute_file_hash(f1) != compute_file_hash(f2)


# ── compute_config_hash ────────────────────────────────────────────────────


def test_compute_config_hash_order_matters() -> None:
    """
    Given  two calls with the same parts in different order
    When   compute_config_hash() is called
    Then   the results differ
    """
    h1 = compute_config_hash("a", "b")
    h2 = compute_config_hash("b", "a")
    assert h1 != h2


# ── load_or_create ─────────────────────────────────────────────────────────


def test_load_or_create_creates_new_state_when_none_exists(tmp_path: Path) -> None:
    """
    Given  a source file with no prior state on disk
    When   load_or_create() is called
    Then   a fresh DocumentState is returned with ocr_done=False
    """
    source = _source_file(tmp_path)
    repo = _repo(tmp_path)
    state = repo.load_or_create(source, "somehash")
    assert state.ocr_done is False
    assert state.reading == ""


@pytest.mark.use_case("Config_Aware_Cache_Reuse")
def test_load_or_create_returns_existing_state_after_save(tmp_path: Path) -> None:
    """
    Given  a state has been persisted via record_ocr_result
    When   load_or_create() is called again with the same source
    Then   the persisted state (with reading) is returned
    """
    source = _source_file(tmp_path)
    source_hash = compute_file_hash(source)
    repo = _repo(tmp_path)
    state = repo.create(source, source_hash)
    repo.record_ocr_result(
        source,
        state,
        OcrResult(
            source_hash=source_hash,
            reading="hello world",
            preview_img="",
            source_image="",
            ocr_config_hash="h1",
            preview_config_hash="",
            text_format="plain",
        ),
    )
    loaded = repo.load_or_create(source, source_hash)
    assert loaded.reading == "hello world"
    assert loaded.ocr_done is True


def test_a_state_is_found_through_another_spelling_of_the_folder(
    monkeypatch, tmp_path: Path
) -> None:
    """
    Given  a file system that ignores case, so two spellings of a folder hold one document
    When   the state stored through one spelling is loaded through the other
    Then   it is the same document's state, with its text
    """
    monkeypatch.setattr(storage_root, "_spelled_as_stored", str.lower)
    (tmp_path / "in").mkdir()
    first = _source_file(tmp_path / "in", "doc.txt")
    other = tmp_path / "IN"
    other.mkdir(exist_ok=True)
    (other / "doc.txt").write_bytes(first.read_bytes())
    repo = _repo(tmp_path)
    source_hash = compute_file_hash(first)
    repo.record_ocr_result(
        first,
        repo.create(first, source_hash),
        OcrResult(
            source_hash=source_hash,
            reading="hello world",
            preview_img="",
            source_image="",
            ocr_config_hash="h1",
            preview_config_hash="",
            text_format="plain",
        ),
    )

    loaded = repo.load_valid(other / "doc.txt")

    assert loaded is not None
    assert loaded.reading == "hello world"


# ── record_ocr_result ─────────────────────────────────────────────────────


def test_record_ocr_result_sets_ocr_done_and_persists(tmp_path: Path) -> None:
    """
    Given  a new state and a source file
    When   record_ocr_result() is called with reading
    Then   ocr_done is True, correction_done is False, and the state is persisted to disk
    """
    source = _source_file(tmp_path)
    source_hash = compute_file_hash(source)
    repo = _repo(tmp_path)
    state = repo.create(source, source_hash)

    repo.record_ocr_result(
        source,
        state,
        OcrResult(
            source_hash=source_hash,
            reading="extracted text",
            preview_img="",
            source_image="",
            ocr_config_hash="ocr-hash",
            preview_config_hash="",
            text_format="plain",
        ),
    )

    loaded = repo.load(source)
    assert loaded is not None
    assert loaded.ocr_done is True
    assert loaded.reading == "extracted text"
    assert loaded.correction_done is False


@pytest.mark.use_case("Stage_Specific_Rerun")
def test_record_ocr_result_clears_correction_and_evaluation(tmp_path: Path) -> None:
    """
    Given  a state with correction_done=True and evaluation_done=True
    When   record_ocr_result() is called with new OCR text
    Then   correction_done and evaluation_done are both reset to False
    """
    source = _source_file(tmp_path)
    source_hash = compute_file_hash(source)
    repo = _repo(tmp_path)
    state = dataclasses.replace(
        repo.create(source, source_hash),
        correction_done=True,
        evaluation_done=True,
        answer_text="old correction",
        evaluation_text="old eval",
    )

    repo.record_ocr_result(
        source,
        state,
        OcrResult(
            source_hash=source_hash,
            reading="new ocr",
            preview_img="",
            source_image="",
            ocr_config_hash="",
            preview_config_hash="",
            text_format="plain",
        ),
    )

    loaded = repo.load(source)
    assert loaded is not None
    assert loaded.correction_done is False
    assert loaded.evaluation_done is False
    assert loaded.answer_text == ""
    assert loaded.evaluation_text == ""


# ── record_correction_result ──────────────────────────────────────────────


def test_record_correction_result_sets_correction_done(tmp_path: Path) -> None:
    """
    Given  a state with ocr_done=True
    When   record_correction_result() is called with non-empty answer_text
    Then   correction_done is True and the text is persisted
    """
    source = _source_file(tmp_path)
    source_hash = compute_file_hash(source)
    repo = _repo(tmp_path)
    state = dataclasses.replace(repo.create(source, source_hash), ocr_done=True, reading="raw")

    repo.record_correction_result(
        source,
        state,
        CorrectionRecord(answer_text="corrected text", correction_config_hash="c-hash"),
    )

    loaded = repo.load(source)
    assert loaded is not None
    assert loaded.correction_done is True
    assert loaded.answer_text == "corrected text"
    assert loaded.evaluation_done is False


# ── invalidate_from_stage ─────────────────────────────────────────────────


@pytest.mark.use_case("Stage_Specific_Rerun")
def test_invalidate_from_stage_correction_clears_correction_and_eval(tmp_path: Path) -> None:
    """
    Given  a state with all three stages done
    When   invalidate_from_stage('correction') is called
    Then   correction and evaluation are cleared but OCR data is preserved
    """
    source = _source_file(tmp_path)
    source_hash = compute_file_hash(source)
    repo = _repo(tmp_path)
    state = dataclasses.replace(
        repo.create(source, source_hash),
        ocr_done=True,
        reading="raw",
        ocr_config_hash="ocr-h",
        correction_done=True,
        answer_text="corrected",
        correction_config_hash="corr-h",
        evaluation_done=True,
        evaluation_text="evaluated",
        eval_config_hash="eval-h",
    )
    repo.save(source, state)

    repo.invalidate_from_stage(source, "correction")

    loaded = repo.load(source)
    assert loaded is not None
    assert loaded.ocr_done is True
    assert loaded.reading == "raw"
    assert loaded.correction_done is False
    assert loaded.answer_text == ""
    assert loaded.evaluation_done is False
    assert loaded.evaluation_text == ""


@pytest.mark.use_case("Stage_Specific_Rerun")
def test_invalidate_from_stage_ocr_clears_all_stages(tmp_path: Path) -> None:
    """
    Given  a fully processed state
    When   invalidate_from_stage('ocr') is called
    Then   OCR, correction, and evaluation data are all cleared
    """
    source = _source_file(tmp_path)
    source_hash = compute_file_hash(source)
    repo = _repo(tmp_path)
    state = dataclasses.replace(
        repo.create(source, source_hash),
        ocr_done=True,
        reading="raw",
        correction_done=True,
        answer_text="corrected",
        evaluation_done=True,
        evaluation_text="evaluated",
    )
    repo.save(source, state)

    repo.invalidate_from_stage(source, "ocr")

    loaded = repo.load(source)
    assert loaded is not None
    assert loaded.ocr_done is False
    assert loaded.reading == ""
    assert loaded.correction_done is False
    assert loaded.evaluation_done is False


def test_invalidate_from_stage_returns_none_when_no_state(tmp_path: Path) -> None:
    """
    Given  a source file with no persisted state
    When   invalidate_from_stage() is called
    Then   None is returned without raising
    """
    source = _source_file(tmp_path)
    repo = _repo(tmp_path)
    result = repo.invalidate_from_stage(source, "ocr")
    assert result is None


# ── load_valid ────────────────────────────────────────────────────────────


def test_load_valid_returns_none_when_no_state_file(tmp_path: Path) -> None:
    """
    Given  a source file with no state persisted to disk
    When   load_valid() is called
    Then   None is returned
    """
    source = _source_file(tmp_path)
    repo = _repo(tmp_path)
    assert repo.load_valid(source) is None


@pytest.mark.use_case("Config_Aware_Cache_Reuse")
def test_load_valid_returns_state_matching_current_file_hash(tmp_path: Path) -> None:
    """
    Given  a state saved with the current file hash
    When   load_valid() is called
    Then   the state is returned
    """
    source = _source_file(tmp_path)
    source_hash = compute_file_hash(source)
    repo = _repo(tmp_path)
    state = dataclasses.replace(
        repo.create(source, source_hash), ocr_done=True, reading="hello", ocr_config_hash="h1"
    )
    repo.save(source, state)

    loaded = repo.load_valid(source)
    assert loaded is not None
    assert loaded.reading == "hello"


@pytest.mark.use_case("Config_Aware_Cache_Reuse")
def test_load_valid_returns_none_when_file_content_changed(tmp_path: Path) -> None:
    """
    Given  a state saved with an old file hash and the source file modified afterward
    When   load_valid() is called
    Then   None is returned (hash mismatch)
    """
    source = _source_file(tmp_path, content="original")
    source_hash = compute_file_hash(source)
    repo = _repo(tmp_path)
    state = repo.create(source, source_hash)
    repo.save(source, state)

    source.write_text("modified content", encoding="utf-8")

    assert repo.load_valid(source) is None


# ── reconcile ─────────────────────────────────────────────────────────────


@pytest.mark.use_case("Config_Aware_Cache_Reuse")
def test_reconcile_marks_stale_when_ocr_hash_changes(tmp_path: Path) -> None:
    """
    Given  a state with ocr_done=True and a stored ocr_config_hash
    When   reconcile() is called with a stale reading
    Then   ocr_done is reset to False (the OCR stage is stale)
    """
    source = _source_file(tmp_path)
    source_hash = compute_file_hash(source)
    repo = _repo(tmp_path)
    state = dataclasses.replace(
        repo.create(source, source_hash), ocr_done=True, reading="raw", ocr_config_hash="old-hash"
    )

    reconciled = _reconcile(repo, source, state, expected_ocr_config_hash="new-hash")

    assert reconciled.ocr_done is False


def test_reconcile_clears_every_stage_after_the_stale_one(tmp_path: Path) -> None:
    """
    Given  a state with all three stages stored and a stale reading
    When   reconcile() is called
    Then   the proofreading and the review go with the reading: no later stage outlives it
    """
    source = _source_file(tmp_path)
    repo = _repo(tmp_path)
    state = _processed_state(repo, source, compute_file_hash(source))
    state = dataclasses.replace(state, ocr_config_hash="old-hash", eval_config_hash="eval-h")

    reconciled = _reconcile(repo, source, state, expected_ocr_config_hash="new-hash")

    assert not reconciled.ocr_done
    assert not reconciled.correction_done
    assert reconciled.answer_text == ""
    assert not reconciled.evaluation_done
    assert reconciled.evaluation_text == ""
    assert reconciled.evaluation_sent is None


@pytest.mark.use_case("Config_Aware_Cache_Reuse")
def test_reconcile_leaves_state_unchanged_when_hashes_match(tmp_path: Path) -> None:
    """
    Given  a state with all stages done and matching config hashes
    When   reconcile() is called with nothing stale
    Then   all stages remain done (no stale detection triggered)
    """
    source = _source_file(tmp_path)
    source_hash = compute_file_hash(source)
    repo = _repo(tmp_path)
    state = dataclasses.replace(
        repo.create(source, source_hash),
        ocr_done=True,
        reading="raw",
        ocr_config_hash="ocr-h",
        correction_done=True,
        answer_text="corrected",
        correction_config_hash="corr-h",
        evaluation_done=True,
        evaluation_text="eval",
        eval_config_hash="eval-h",
    )

    reconciled = _reconcile(repo, source, state)

    assert reconciled.ocr_done is True
    assert reconciled.correction_done is True
    assert reconciled.evaluation_done is True


# ── invalidate_from_stage (evaluation) ────────────────────────────────────


@pytest.mark.use_case("Stage_Specific_Rerun")
def test_invalidate_from_stage_evaluation_clears_only_eval(tmp_path: Path) -> None:
    """
    Given  a fully processed state with all three stages done
    When   invalidate_from_stage('evaluation') is called
    Then   evaluation_done=False but ocr_done and correction_done remain True
    """
    source = _source_file(tmp_path)
    source_hash = compute_file_hash(source)
    repo = _repo(tmp_path)
    state = dataclasses.replace(
        repo.create(source, source_hash),
        ocr_done=True,
        reading="raw",
        ocr_config_hash="ocr-h",
        correction_done=True,
        answer_text="corrected",
        correction_config_hash="corr-h",
        evaluation_done=True,
        evaluation_text="evaluated",
        eval_config_hash="eval-h",
    )
    repo.save(source, state)

    repo.invalidate_from_stage(source, "evaluation")

    loaded = repo.load(source)
    assert loaded is not None
    assert loaded.ocr_done is True
    assert loaded.reading == "raw"
    assert loaded.correction_done is True
    assert loaded.answer_text == "corrected"
    assert loaded.evaluation_done is False
    assert loaded.evaluation_text == ""


def test_invalidate_from_stage_invalid_stage_raises_value_error(tmp_path: Path) -> None:
    """
    Given  a persisted state
    When   invalidate_from_stage() is called with an unrecognised stage name
    Then   ValueError is raised
    """
    source = _source_file(tmp_path)
    source_hash = compute_file_hash(source)
    repo = _repo(tmp_path)
    state = dataclasses.replace(repo.create(source, source_hash), ocr_done=True, reading="raw")
    repo.save(source, state)

    with pytest.raises(ValueError, match="Invalid stage"):
        repo.invalidate_from_stage(source, "nonexistent")


@pytest.mark.use_case("Manual_Evaluation_On_Demand")
def test_invalidate_from_stage_evaluation_preserves_ocr_and_correction_text(tmp_path: Path) -> None:
    """
    Given  a state with reading="ocr" and answer_text="fixed" and all stages done
    When   invalidate_from_stage('evaluation') is called
    Then   reading and answer_text are unchanged after invalidation
    """
    source = _source_file(tmp_path)
    source_hash = compute_file_hash(source)
    repo = _repo(tmp_path)
    state = dataclasses.replace(
        repo.create(source, source_hash),
        ocr_done=True,
        reading="ocr",
        ocr_config_hash="ocr-h",
        correction_done=True,
        answer_text="fixed",
        correction_config_hash="corr-h",
        evaluation_done=True,
        evaluation_text="evaluated",
        eval_config_hash="eval-h",
    )
    repo.save(source, state)

    repo.invalidate_from_stage(source, "evaluation")

    loaded = repo.load(source)
    assert loaded is not None
    assert loaded.reading == "ocr"
    assert loaded.answer_text == "fixed"


# ── How a stored result was sent ──────────────────────────────────────────


def test_record_correction_result_stores_the_text_that_was_sent(tmp_path: Path) -> None:
    """
    Given  a state whose text was recognised
    When   record_correction_result() is called with the sent text, its map and the record
    Then   all three are stored with the proofreading and the view reports how it was sent
    """
    source = _source_file(tmp_path)
    source_hash = compute_file_hash(source)
    repo = _repo(tmp_path)
    state = dataclasses.replace(repo.create(source, source_hash), ocr_done=True, reading="raw")

    repo.record_correction_result(
        source,
        state,
        CorrectionRecord(
            answer_text="corrected",
            correction_config_hash="c-hash",
            sent_text="raw with <PERSON_1>",
            sent_map={"<PERSON_1>": "Anna"},
            sent=_sent(),
        ),
    )

    loaded = repo.load(source)
    assert loaded is not None
    assert loaded.sent_text == "raw with <PERSON_1>"
    assert loaded.sent_map == {"<PERSON_1>": "Anna"}
    assert loaded.sent == _sent().to_dict()

    view = to_view(source, loaded, source_id=str(source.resolve()))
    assert view is not None
    assert view.sent[Stage.CORRECTION].record == _sent()
    assert view.sent[Stage.CORRECTION].other_privacy_settings is False


def test_record_evaluation_result_stores_how_it_was_sent(tmp_path: Path) -> None:
    """
    Given  a corrected state
    When   record_evaluation_result() is called with a sent record
    Then   the record is stored with the review and the view reports it
    """
    source = _source_file(tmp_path)
    source_hash = compute_file_hash(source)
    repo = _repo(tmp_path)
    state = dataclasses.replace(
        repo.create(source, source_hash),
        ocr_done=True,
        reading="raw",
        correction_done=True,
        answer_text="corrected",
    )

    repo.record_evaluation_result(
        source,
        state,
        evaluation_text="evaluated",
        eval_config_hash="e-hash",
        sent=_sent(names_hidden=0),
    )

    loaded = repo.load(source)
    assert loaded is not None
    assert loaded.evaluation_sent == _sent(names_hidden=0).to_dict()

    view = to_view(source, loaded, source_id=str(source.resolve()))
    assert view is not None
    assert view.sent[Stage.EVALUATION].record == _sent(names_hidden=0)


def test_a_state_without_a_sent_record_reports_none(tmp_path: Path) -> None:
    """
    Given  a state whose results were stored before the record existed
    When   the view is built
    Then   it reports no sent status for either stage, so the window says nothing
    """
    source = _source_file(tmp_path)
    source_hash = compute_file_hash(source)
    repo = _repo(tmp_path)
    state = dataclasses.replace(
        repo.create(source, source_hash),
        ocr_done=True,
        reading="raw",
        correction_done=True,
        answer_text="corrected",
    )

    view = to_view(source, state, source_id=str(source.resolve()))

    assert view is not None
    assert view.sent == {}


@pytest.mark.use_case("Stage_Specific_Rerun")
def test_record_ocr_result_clears_the_sent_records(tmp_path: Path) -> None:
    """
    Given  a fully processed state with a sent record for both text stages
    When   record_ocr_result() is called with new OCR text
    Then   the sent text, its map and both records are gone with the results
    """
    source = _source_file(tmp_path)
    source_hash = compute_file_hash(source)
    repo = _repo(tmp_path)
    state = _processed_state(repo, source, source_hash)

    repo.record_ocr_result(
        source,
        state,
        OcrResult(
            source_hash=source_hash,
            reading="new ocr",
            preview_img="",
            source_image="",
            ocr_config_hash="",
            preview_config_hash="",
            text_format="plain",
        ),
    )

    loaded = repo.load(source)
    assert loaded is not None
    assert loaded.sent_text == ""
    assert loaded.sent_map is None
    assert loaded.sent is None
    assert loaded.evaluation_sent is None


@pytest.mark.use_case("Stage_Specific_Rerun")
def test_invalidate_from_stage_correction_clears_the_sent_records(tmp_path: Path) -> None:
    """
    Given  a fully processed state with a sent record for both text stages
    When   invalidate_from_stage('correction') is called
    Then   the sent text, its map and both records are gone with the results
    """
    source = _source_file(tmp_path)
    source_hash = compute_file_hash(source)
    repo = _repo(tmp_path)
    repo.save(source, _processed_state(repo, source, source_hash))

    repo.invalidate_from_stage(source, "correction")

    loaded = repo.load(source)
    assert loaded is not None
    assert loaded.sent_text == ""
    assert loaded.sent_map is None
    assert loaded.sent is None
    assert loaded.evaluation_sent is None


def test_record_correction_result_clears_the_review_sent_record(tmp_path: Path) -> None:
    """
    Given  a fully processed state with a sent record for both text stages
    When   a new proofreading result is recorded
    Then   the review's record is gone with the review, and the new one is stored
    """
    source = _source_file(tmp_path)
    source_hash = compute_file_hash(source)
    repo = _repo(tmp_path)
    state = _processed_state(repo, source, source_hash)

    repo.record_correction_result(
        source,
        state,
        CorrectionRecord(
            answer_text="corrected again",
            correction_config_hash="c-hash",
            sent=_sent(names_hidden=0),
        ),
    )

    loaded = repo.load(source)
    assert loaded is not None
    assert loaded.sent == _sent(names_hidden=0).to_dict()
    assert loaded.evaluation_sent is None


@pytest.mark.parametrize(
    "field",
    ["sent", "evaluation_sent"],
    ids=["proofreading", "review"],
)
def test_load_valid_drops_a_sent_record_without_its_result_and_keeps_the_rest(
    tmp_path: Path, field: str
) -> None:
    """
    Given  a state that carries a sent record for a stage whose result is missing, next to
           recognised text
    When   load_valid() is called
    Then   the state is still served (the recognised text is not read again) without the
           orphan record
    """
    source = _source_file(tmp_path)
    source_hash = compute_file_hash(source)
    repo = _repo(tmp_path)
    state = dataclasses.replace(
        repo.create(source, source_hash),
        ocr_done=True,
        reading="raw",
        **{field: _sent().to_dict()},
    )
    repo.save(source, state)

    loaded = repo.load_valid(source)

    assert loaded is not None
    assert loaded.ocr_done is True
    assert loaded.reading == "raw"
    assert getattr(loaded, field) is None


def test_load_valid_drops_the_sent_text_without_its_result_and_keeps_the_rest(
    tmp_path: Path,
) -> None:
    """
    Given  a state that carries the text a proofreading was made from, but no proofreading
    When   load_valid() is called
    Then   the text and its map are dropped, because they belong to a result that is not
           there, and the recognised text stays
    """
    source = _source_file(tmp_path)
    source_hash = compute_file_hash(source)
    repo = _repo(tmp_path)
    state = dataclasses.replace(
        repo.create(source, source_hash),
        ocr_done=True,
        reading="raw",
        sent_text="raw with <PERSON_1>",
        sent_map={"<PERSON_1>": "Anna"},
    )
    repo.save(source, state)

    loaded = repo.load_valid(source)

    assert loaded is not None
    assert loaded.reading == "raw"
    assert loaded.sent_text == ""
    assert loaded.sent_map is None


def test_the_view_has_no_sent_line_for_a_stage_that_is_not_done(tmp_path: Path) -> None:
    """
    Given  a state with both results and records, of which the caller marks the review stale
           (evaluation_done turned off on top of the loaded state)
    When   to_view() is called
    Then   the proofreading keeps its line and the review, which has no result now, has none
    """
    source = _source_file(tmp_path)
    repo = _repo(tmp_path)
    state = _processed_state(repo, source, compute_file_hash(source))

    view = to_view(
        source, dataclasses.replace(state, evaluation_done=False), source_id=str(source.resolve())
    )

    assert set(view.sent) == {Stage.CORRECTION}


def test_a_saved_state_is_written_in_the_bytes_of_before(tmp_path: Path) -> None:
    """
    Given  a fresh state of a document, as the repository makes it
    When   it is saved
    Then   the file holds exactly the bytes this app has always written: two indented levels, the
           version first, and every field of the record in its own order
    """
    source = _source_file(tmp_path, "scan.png")
    repo = _repo(tmp_path)
    state = dataclasses.replace(repo.create(source, "hash-1"), source_path="/essays/scan.png")

    repo.save(source, state)

    assert (
        repo.state_path_for_input(source).read_text(encoding="utf-8")
        == """{
  "schema_version": 5,
  "source_path": "/essays/scan.png",
  "source_hash": "hash-1",
  "source_image": "",
  "reading": "",
  "answer_text": "",
  "answer_review": null,
  "answer_warnings": [],
  "sent_text": "",
  "sent_map": null,
  "sent": null,
  "evaluation_text": "",
  "evaluation_warnings": [],
  "evaluation_sent": null,
  "text_format": "plain",
  "reading_layout": [],
  "layout_version": 0,
  "layout_source": "",
  "task_passages": [],
  "ocr_done": false,
  "correction_done": false,
  "evaluation_done": false,
  "ocr_config_hash": "",
  "correction_config_hash": "",
  "answer_source_hash": "",
  "eval_config_hash": "",
  "preview_config_hash": "",
  "page_images": [],
  "original_images": [],
  "preprocess_steps": null
}"""
    )


def test_a_damaged_state_file_is_left_where_it_is_and_read_as_none(tmp_path: Path) -> None:
    """
    Given  a state file that is no JSON at all
    When   the state of that document is loaded, and a fresh one is loaded for it
    Then   there is none and a fresh one is made, and the file is left where it is
    """
    source = _source_file(tmp_path)
    repo = _repo(tmp_path)
    path = repo.state_path_for_input(source)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{not json", encoding="utf-8")

    assert repo.load(source) is None
    assert repo.load_or_create(source, "some-hash").ocr_done is False

    assert path.read_text(encoding="utf-8") == "{not json"


# ── schema version ────────────────────────────────────────────────────────


def test_load_returns_none_when_schema_version_mismatches(tmp_path: Path) -> None:
    """
    Given  a JSON state file on disk with schema_version=1 (outdated)
    When   load() is called
    Then   None is returned (version mismatch)
    """
    source = _source_file(tmp_path)
    repo = _repo(tmp_path)
    stale = {
        "schema_version": 1,
        "source_path": str(source.resolve()),
        "source_hash": "some-hash",
    }
    repo.state_path_for_input(source).parent.mkdir(parents=True, exist_ok=True)
    repo.state_path_for_input(source).write_text(json.dumps(stale), encoding="utf-8")

    assert repo.load(source) is None


def test_a_state_of_the_previous_schema_loads_as_none(tmp_path: Path) -> None:
    """
    Given  a JSON state file on disk with schema_version=2, the one before the stored review
           changed its offsets
    When   load() is called
    Then   None is returned, so the document is read again instead of showing a review whose
           offsets belong to another text
    """
    source = _source_file(tmp_path)
    repo = _repo(tmp_path)
    stale = {
        "schema_version": 2,
        "source_path": str(source.resolve()),
        "source_hash": "some-hash",
        "ocr_done": True,
        "reading": "stale ocr text",
    }
    repo.state_path_for_input(source).parent.mkdir(parents=True, exist_ok=True)
    repo.state_path_for_input(source).write_text(json.dumps(stale), encoding="utf-8")

    assert repo.load(source) is None


LEGACY_READING = "Der bunte Hund bellt laut."
LEGACY_ANSWER = "Der braune Hund bellt laut."


def _legacy_v3_record(source: Path) -> dict:
    """Return a version-3 state as the app wrote it before the texts were renamed."""
    return {
        "schema_version": 3,
        "source_path": str(source.resolve()),
        "source_hash": compute_file_hash(source),
        "raw_text": LEGACY_READING,
        "raw_text_format": "markdown",
        "raw_layout": [ScanBox(0, 0, 12, 0.9, (((0.1, 0.2), (0.9, 0.2)),)).to_dict()],
        "layout_version": LAYOUT_VERSION,
        "layout_source": text_identity(LEGACY_READING),
        "correction_text": LEGACY_ANSWER,
        "correction_review": CorrectionReview().to_dict(),
        "correction_warning": "Die Erklärungen fehlen.",
        "correction_sent_text": "Der <PERSON_1> bellt laut.",
        "correction_sent_map": {"<PERSON_1>": "braune Hund"},
        "correction_sent": _sent().to_dict(),
        "correction_source_hash": text_identity(LEGACY_READING),
        "task_passages": ["Gymnasium Musterstadt"],
        "ocr_done": True,
        "correction_done": True,
        "ocr_config_hash": "ocr",
        "correction_config_hash": "corr",
    }


def test_a_record_of_the_previous_schema_is_upgraded_on_load(tmp_path: Path) -> None:
    """
    Given  a version-3 state file, written before the texts were renamed
    When   load() is called
    Then   every value is under its new name, and the record says the version this app writes
    """
    source = _source_file(tmp_path)
    repo = _repo(tmp_path)
    legacy = _legacy_v3_record(source)
    repo.state_path_for_input(source).parent.mkdir(parents=True, exist_ok=True)
    repo.state_path_for_input(source).write_text(json.dumps(legacy), encoding="utf-8")

    state = repo.load(source)

    assert state is not None
    assert state.schema_version == SCHEMA_VERSION
    assert state.reading == LEGACY_READING
    assert state.text_format == "markdown"
    assert state.answer_text == LEGACY_ANSWER
    assert state.answer_review == CorrectionReview().to_dict()
    assert state.answer_warnings == (detail("Die Erklärungen fehlen."),)
    assert state.sent_text == "Der <PERSON_1> bellt laut."
    assert state.sent_map == {"<PERSON_1>": "braune Hund"}
    assert state.sent == _sent().to_dict()
    assert state.answer_source_hash == text_identity(LEGACY_READING)
    assert state.task_passages == ["Gymnasium Musterstadt"]
    assert stored_layout(state)


def test_a_record_of_the_sentence_schema_reads_its_remark_as_that_sentence(
    tmp_path: Path,
) -> None:
    """
    Given  a version-4 state file, written while a remark was still one English sentence
    When   load() is called
    Then   the remark is the message that says it, in the same words a teacher read before
    """
    source = _source_file(tmp_path)
    repo = _repo(tmp_path)
    record = _legacy_v4_record(source)
    record["answer_warning"] = "Die Erklärungen fehlen."
    record["evaluation_warning"] = "Personennamen blieben verborgen."
    repo.state_path_for_input(source).parent.mkdir(parents=True, exist_ok=True)
    repo.state_path_for_input(source).write_text(json.dumps(record), encoding="utf-8")

    state = repo.load(source)

    assert state is not None
    assert state.schema_version == SCHEMA_VERSION
    assert state.answer_warnings == (detail("Die Erklärungen fehlen."),)
    assert state.evaluation_warnings == (detail("Personennamen blieben verborgen."),)


def test_a_record_of_the_sentence_schema_without_a_remark_has_none(tmp_path: Path) -> None:
    """
    Given  a version-4 state file whose two remark fields are empty
    When   load() is called
    Then   the remarks are empty lists of messages
    """
    source = _source_file(tmp_path)
    repo = _repo(tmp_path)
    record = _legacy_v4_record(source)
    repo.state_path_for_input(source).parent.mkdir(parents=True, exist_ok=True)
    repo.state_path_for_input(source).write_text(json.dumps(record), encoding="utf-8")

    state = repo.load(source)

    assert state is not None
    assert state.answer_warnings == ()
    assert state.evaluation_warnings == ()


def _legacy_v4_record(source: Path) -> dict:
    """Return a state record as version 4 wrote it: its remarks as one sentence each."""
    return {
        "schema_version": 4,
        "source_path": str(source.resolve()),
        "source_hash": compute_file_hash(source),
        "reading": LEGACY_READING,
        "text_format": "markdown",
        "answer_text": LEGACY_ANSWER,
        "answer_review": CorrectionReview().to_dict(),
        "answer_warning": "",
        "evaluation_text": "",
        "evaluation_warning": "",
        "ocr_done": True,
        "correction_done": True,
        "evaluation_done": False,
        "ocr_config_hash": "ocr",
        "correction_config_hash": "corr",
    }


def test_the_corrections_of_an_upgraded_record_still_apply(tmp_path: Path) -> None:
    """
    Given  a version-3 record with corrections the teacher wrote on its answer
    When   it is upgraded and its texts are made with that work
    Then   the corrections apply: the upgrade keeps the identity the answer had
    """
    source = _source_file(tmp_path)
    repo = _repo(tmp_path)
    legacy = _legacy_v3_record(source)
    repo.state_path_for_input(source).parent.mkdir(parents=True, exist_ok=True)
    repo.state_path_for_input(source).write_text(json.dumps(legacy), encoding="utf-8")
    state = repo.load(source)
    assert state is not None
    work = TeacherWork(
        source_hash=state.source_hash,
        name=source.name,
        corrections=CorrectionsWork(
            bound_to=proofreading_id(
                text_identity(LEGACY_READING), LEGACY_ANSWER, CorrectionReview().to_dict()
            ),
            text="Der braune Hund bellt laut!",
        ),
    )

    texts = document_texts_of(state, work, text_of)

    assert texts.corrections is not None
    assert texts.corrected == "Der braune Hund bellt laut!"


def test_load_or_create_returns_fresh_state_on_schema_version_mismatch(tmp_path: Path) -> None:
    """
    Given  a state file with an outdated schema_version on disk
    When   load_or_create() is called
    Then   a fresh DocumentState (ocr_done=False) is returned rather than the stale one
    """
    source = _source_file(tmp_path)
    source_hash = compute_file_hash(source)
    repo = _repo(tmp_path)
    stale = {
        "schema_version": 1,
        "source_path": str(source.resolve()),
        "source_hash": source_hash,
        "reading": "stale ocr text",
        "ocr_done": True,
    }
    repo.state_path_for_input(source).parent.mkdir(parents=True, exist_ok=True)
    repo.state_path_for_input(source).write_text(json.dumps(stale), encoding="utf-8")

    state = repo.load_or_create(source, source_hash)

    assert state.ocr_done is False
    assert state.reading == ""


# ── original image + preprocessing steps ───────────────────────────────────


def test_record_preview_artifact_persists_original_and_steps(tmp_path: Path) -> None:
    """
    Given  a repository and a fresh state
    When   record_preview_artifact stores an original image and steps
    Then   they survive a save/load round trip and appear on the UI view
    """
    repo = _repo(tmp_path)
    src = _source_file(tmp_path)
    preview = tmp_path / "doc_preprocessed.png"
    original = tmp_path / "doc_original.png"
    preview.write_bytes(b"p")
    original.write_bytes(b"o")
    state = repo.create(src, compute_file_hash(src))

    repo.record_preview_artifact(
        src,
        state,
        PreviewRecord(
            preview_img=str(preview),
            source_image=str(preview),
            preview_config_hash="ph",
            original_images=[str(original)],
            preprocess_steps=["grayscale", "deskew"],
        ),
    )

    loaded = repo.load_valid(src)
    assert loaded is not None
    assert loaded.original_img == str(original)
    assert loaded.preprocess_steps == ["grayscale", "deskew"]
    view = to_view(src, loaded, source_id=str(src.resolve()))
    assert view.original_img == str(original)
    assert view.preprocess_steps == ("grayscale", "deskew")


def test_state_without_preprocess_info_loads_with_unknown_steps(tmp_path: Path) -> None:
    """
    Given  a state file written before the original pages and the steps existed
    When   it is loaded
    Then   there are no originals and preprocess_steps is None (unknown, not "none applied")
    """
    repo = _repo(tmp_path)
    src = _source_file(tmp_path)
    state = repo.create(src, compute_file_hash(src))
    data = dataclasses.asdict(state)
    del data["original_images"]
    del data["preprocess_steps"]
    repo.state_path_for_input(src).parent.mkdir(parents=True, exist_ok=True)
    repo.state_path_for_input(src).write_text(json.dumps(data), encoding="utf-8")

    loaded = repo.load_valid(src)

    assert loaded is not None
    assert loaded.original_img == ""
    assert loaded.preprocess_steps is None
    assert to_view(src, loaded, source_id=str(src.resolve())).preprocess_steps is None


def test_invalidate_from_stage_ocr_clears_original_and_steps(tmp_path: Path) -> None:
    """
    Given  a state with OCR text, an original image and steps
    When   invalidate_from_stage("ocr") runs
    Then   original_img and preprocess_steps are cleared
    """
    repo = _repo(tmp_path)
    src = _source_file(tmp_path)
    repo.save(
        src,
        dataclasses.replace(
            repo.create(src, compute_file_hash(src)),
            reading="text",
            ocr_done=True,
            original_images=["o.png"],
            preprocess_steps=["grayscale"],
        ),
    )

    cleared = repo.invalidate_from_stage(src, "ocr")

    assert cleared is not None
    assert cleared.original_img == ""
    assert cleared.preprocess_steps is None


def test_load_valid_drops_original_image_missing_on_disk(tmp_path: Path) -> None:
    """
    Given  a saved state with an existing preview whose original_img file no longer exists
    When   load_valid is called
    Then   original_img is reset to "" while the steps are kept
    """
    repo = _repo(tmp_path)
    src = _source_file(tmp_path)
    preview = tmp_path / "doc_preprocessed.png"
    preview.write_bytes(b"png")
    repo.save(
        src,
        dataclasses.replace(
            repo.create(src, compute_file_hash(src)),
            page_images=[str(preview)],
            original_images=[str(tmp_path / "gone.png")],
            preprocess_steps=["grayscale"],
        ),
    )

    loaded = repo.load_valid(src)

    assert loaded is not None
    assert loaded.original_img == ""
    assert loaded.preprocess_steps == ["grayscale"]


def test_load_valid_drops_original_and_steps_when_preview_missing(tmp_path: Path) -> None:
    """
    Given  a saved state whose preview image is gone but original_img and steps are recorded
    When   load_valid is called
    Then   original_img and preprocess_steps are cleared together with preview_img
    """
    repo = _repo(tmp_path)
    src = _source_file(tmp_path)
    original = tmp_path / "doc_original.png"
    original.write_bytes(b"png")
    repo.save(
        src,
        dataclasses.replace(
            repo.create(src, compute_file_hash(src)),
            page_images=[str(tmp_path / "gone_preprocessed.png")],
            original_images=[str(original)],
            preprocess_steps=["grayscale"],
        ),
    )

    loaded = repo.load_valid(src)

    assert loaded is not None
    assert loaded.preview_img == ""
    assert loaded.original_img == ""
    assert loaded.preprocess_steps is None


# ── every prepared page (page_images) ─────────────────────────────────────


def _pages(tmp_path: Path, count: int = 3) -> list[Path]:
    """Write *count* page files and return their paths."""
    pages = []
    for number in range(1, count + 1):
        page = tmp_path / ("doc_preprocessed.png" if number == 1 else f"doc_p{number}.png")
        page.write_bytes(b"png")
        pages.append(page)
    return pages


def test_record_preview_artifact_persists_every_page(tmp_path: Path) -> None:
    """
    Given  a repository and a fresh state
    When   record_preview_artifact stores three pages
    Then   they survive a save/load round trip and appear on the UI view in order
    """
    repo = _repo(tmp_path)
    src = _source_file(tmp_path)
    pages = _pages(tmp_path)
    state = repo.create(src, compute_file_hash(src))

    repo.record_preview_artifact(
        src,
        state,
        PreviewRecord(
            preview_img=str(pages[0]),
            source_image=str(pages[0]),
            preview_config_hash="ph",
            page_images=[str(page) for page in pages],
        ),
    )

    loaded = repo.load_valid(src)
    assert loaded is not None
    assert loaded.page_images == [str(page) for page in pages]
    assert loaded.pages == tuple(str(page) for page in pages)
    assert to_view(src, loaded, source_id=str(src.resolve())).page_images == tuple(
        str(page) for page in pages
    )


def test_record_preview_artifact_without_pages_replaces_the_stored_pages(tmp_path: Path) -> None:
    """
    Given  a document with three stored pages
    When   record_preview_artifact is called with a preview image and no page list
    Then   the document has that one page, not the new one on top of two old ones
    """
    repo = _repo(tmp_path)
    src = _source_file(tmp_path)
    pages = _pages(tmp_path)
    state = dataclasses.replace(
        repo.create(src, compute_file_hash(src)), page_images=[str(page) for page in pages]
    )

    new_state = repo.record_preview_artifact(
        src,
        state,
        PreviewRecord(preview_img="new.png", source_image="new.png", preview_config_hash="ph"),
    )

    assert new_state.page_images == ["new.png"]


def test_a_record_with_only_a_preview_shows_its_page(tmp_path: Path) -> None:
    """
    Given  a state file written before the app kept every page: one preview_img, no page list
    When   it is loaded
    Then   the document has the one page and the one original it had
    """
    repo = _repo(tmp_path)
    src = _source_file(tmp_path)
    preview = tmp_path / "doc_preprocessed.png"
    preview.write_bytes(b"png")
    data = dataclasses.asdict(repo.create(src, compute_file_hash(src)))
    data["preview_img"] = str(preview)
    data["original_img"] = str(preview)
    repo.state_path_for_input(src).parent.mkdir(parents=True, exist_ok=True)
    repo.state_path_for_input(src).write_text(json.dumps(data), encoding="utf-8")

    loaded = repo.load_valid(src)

    assert loaded is not None
    assert loaded.page_images == [str(preview)]
    assert loaded.pages == (str(preview),)
    assert loaded.original_images == [str(preview)]
    assert to_view(src, loaded, source_id=str(src.resolve())).page_images == (str(preview),)


def test_a_page_missing_on_disk_leaves_the_one_page_it_had(tmp_path: Path) -> None:
    """
    Given  a state whose second page file is gone
    When   load_valid is called
    Then   the pages are dropped and the document has its first page
    """
    repo = _repo(tmp_path)
    src = _source_file(tmp_path)
    pages = _pages(tmp_path)
    repo.save(
        src,
        dataclasses.replace(
            repo.create(src, compute_file_hash(src)),
            page_images=[str(page) for page in pages],
        ),
    )
    pages[1].unlink()

    loaded = repo.load_valid(src)

    assert loaded is not None
    assert loaded.page_images == [str(pages[0])]
    assert loaded.pages == (str(pages[0]),)


def test_a_missing_preview_leaves_no_pages(tmp_path: Path) -> None:
    """
    Given  a state whose preview image is gone
    When   load_valid is called
    Then   pages is empty
    """
    repo = _repo(tmp_path)
    src = _source_file(tmp_path)
    pages = _pages(tmp_path)
    repo.save(
        src,
        dataclasses.replace(
            repo.create(src, compute_file_hash(src)),
            page_images=[str(page) for page in pages],
        ),
    )
    pages[0].unlink()

    loaded = repo.load_valid(src)

    assert loaded is not None
    assert loaded.pages == ()


def test_resetting_from_ocr_clears_the_pages(tmp_path: Path) -> None:
    """
    Given  a state with OCR text and three pages
    When   invalidate_from_stage("ocr") runs
    Then   the pages are cleared with the preview paths
    """
    repo = _repo(tmp_path)
    src = _source_file(tmp_path)
    pages = _pages(tmp_path)
    repo.save(
        src,
        dataclasses.replace(
            repo.create(src, compute_file_hash(src)),
            reading="text",
            ocr_done=True,
            page_images=[str(page) for page in pages],
        ),
    )

    cleared = repo.invalidate_from_stage(src, "ocr")

    assert cleared is not None
    assert cleared.page_images == []


def test_a_new_ocr_result_keeps_the_pages(tmp_path: Path) -> None:
    """
    Given  a state with three pages
    When   record_ocr_result stores the text of the same pages
    Then   the pages are kept
    """
    repo = _repo(tmp_path)
    src = _source_file(tmp_path)
    pages = _pages(tmp_path)
    state = dataclasses.replace(
        repo.create(src, compute_file_hash(src)),
        page_images=[str(page) for page in pages],
    )

    recorded = repo.record_ocr_result(
        src,
        state,
        OcrResult(
            source_hash=compute_file_hash(src),
            reading="text",
            preview_img=str(pages[0]),
            source_image=str(pages[0]),
            ocr_config_hash="ocr-hash",
            preview_config_hash="ph",
            text_format="plain",
        ),
    )

    assert recorded.page_images == [str(page) for page in pages]


# ── the original of every page (original_images) ──────────────────────────


def _originals(tmp_path: Path, count: int = 3) -> list[Path]:
    """Write *count* original page files and return their paths."""
    originals = []
    for number in range(1, count + 1):
        name = "doc_original.png" if number == 1 else f"doc_o{number}.png"
        original = tmp_path / name
        original.write_bytes(b"png")
        originals.append(original)
    return originals


def test_record_preview_artifact_persists_every_original(tmp_path: Path) -> None:
    """
    Given  a repository and a fresh state
    When   record_preview_artifact stores three originals
    Then   they survive a save/load round trip and appear on the UI view in order
    """
    repo = _repo(tmp_path)
    src = _source_file(tmp_path)
    pages = _pages(tmp_path)
    originals = _originals(tmp_path)
    state = repo.create(src, compute_file_hash(src))

    repo.record_preview_artifact(
        src,
        state,
        PreviewRecord(
            preview_img=str(pages[0]),
            source_image=str(pages[0]),
            preview_config_hash="ph",
            page_images=[str(page) for page in pages],
            original_images=[str(page) for page in originals],
        ),
    )

    loaded = repo.load_valid(src)
    assert loaded is not None
    assert loaded.original_images == [str(page) for page in originals]
    assert loaded.originals == tuple(str(page) for page in originals)
    assert to_view(src, loaded, source_id=str(src.resolve())).original_images == tuple(
        str(page) for page in originals
    )


def test_state_without_originals_has_the_one_original_it_had(tmp_path: Path) -> None:
    """
    Given  a state file written before the app kept every original: one original_img
    When   it is loaded
    Then   the document has the one original it had
    """
    repo = _repo(tmp_path)
    src = _source_file(tmp_path)
    pages = _pages(tmp_path)
    original = tmp_path / "doc_original.png"
    original.write_bytes(b"png")
    data = dataclasses.asdict(
        dataclasses.replace(repo.create(src, compute_file_hash(src)), page_images=[str(pages[0])])
    )
    data["original_img"] = str(original)
    repo.state_path_for_input(src).parent.mkdir(parents=True, exist_ok=True)
    repo.state_path_for_input(src).write_text(json.dumps(data), encoding="utf-8")

    loaded = repo.load_valid(src)

    assert loaded is not None
    assert loaded.original_images == [str(original)]
    assert loaded.originals == (str(original),)
    assert to_view(src, loaded, source_id=str(src.resolve())).original_images == (str(original),)


def test_an_original_missing_on_disk_leaves_the_one_original_it_had(tmp_path: Path) -> None:
    """
    Given  a state whose second original file is gone
    When   load_valid is called
    Then   the list is dropped and the document has its first original
    """
    repo = _repo(tmp_path)
    src = _source_file(tmp_path)
    pages = _pages(tmp_path)
    originals = _originals(tmp_path)
    repo.save(
        src,
        dataclasses.replace(
            repo.create(src, compute_file_hash(src)),
            page_images=[str(page) for page in pages],
            original_images=[str(page) for page in originals],
        ),
    )
    originals[1].unlink()

    loaded = repo.load_valid(src)

    assert loaded is not None
    assert loaded.original_images == [str(originals[0])]
    assert loaded.originals == (str(originals[0]),)


def test_a_missing_first_original_leaves_no_originals(tmp_path: Path) -> None:
    """
    Given  a state whose first original is gone
    When   load_valid is called
    Then   originals is empty
    """
    repo = _repo(tmp_path)
    src = _source_file(tmp_path)
    pages = _pages(tmp_path)
    originals = _originals(tmp_path)
    repo.save(
        src,
        dataclasses.replace(
            repo.create(src, compute_file_hash(src)),
            page_images=[str(page) for page in pages],
            original_images=[str(page) for page in originals],
        ),
    )
    originals[0].unlink()

    loaded = repo.load_valid(src)

    assert loaded is not None
    assert loaded.originals == ()


def test_resetting_from_ocr_clears_the_originals(tmp_path: Path) -> None:
    """
    Given  a state with OCR text and three originals
    When   invalidate_from_stage("ocr") runs
    Then   the originals are cleared with the preview paths
    """
    repo = _repo(tmp_path)
    src = _source_file(tmp_path)
    pages = _pages(tmp_path)
    originals = _originals(tmp_path)
    repo.save(
        src,
        dataclasses.replace(
            repo.create(src, compute_file_hash(src)),
            reading="text",
            ocr_done=True,
            page_images=[str(page) for page in pages],
            original_images=[str(page) for page in originals],
        ),
    )

    cleared = repo.invalidate_from_stage(src, "ocr")

    assert cleared is not None
    assert cleared.original_images == []


# ── Text notation (text_format) ───────────────────────────────────────


def _ocr_record(source_hash: str, **overrides: object) -> OcrResult:
    fields: dict[str, object] = {
        "source_hash": source_hash,
        "reading": "**x**",
        "preview_img": "",
        "source_image": "",
        "ocr_config_hash": "ocr-hash",
        "preview_config_hash": "",
        "text_format": "plain",
    }
    fields.update(overrides)
    return OcrResult(**fields)  # ty: ignore[invalid-argument-type]


def _write_legacy_state(repo: StateRepository, src: Path, reading: str) -> None:
    """Write a state JSON without text_format, as older versions did."""
    state = repo.create(src, compute_file_hash(src))
    legacy = dataclasses.asdict(
        dataclasses.replace(state, reading=reading, ocr_done=True, correction_done=False)
    )
    del legacy["text_format"]
    repo.state_path_for_input(src).parent.mkdir(parents=True, exist_ok=True)
    repo.state_path_for_input(src).write_text(json.dumps(legacy), encoding="utf-8")


def test_plain_state_written_before_text_format_fields_loads_as_plain(tmp_path: Path) -> None:
    """
    Given  a state JSON on disk that lacks text_format and holds ordinary plain text
    When   load_valid() and load_view() are called
    Then   it still loads, and the text is treated as plain
    """
    repo = _repo(tmp_path)
    src = _source_file(tmp_path)
    _write_legacy_state(repo, src, "Das ist ein Satz.\nUnd noch einer.")

    loaded = repo.load_valid(src)

    assert loaded is not None
    assert loaded.text_format == "plain"
    assert to_view(src, loaded, source_id=str(src.resolve())).text_format == "plain"


@pytest.mark.parametrize(
    "markup",
    ["**fett** und ~~weg~~", '<div data-bbox="0 0 1 1" data-label="Text"><p>Hallo</p></div>'],
)
def test_markup_state_written_before_text_format_fields_is_dropped(
    tmp_path: Path, markup: str
) -> None:
    """
    Given  a state JSON without text_format whose OCR text is raw Markdown / layout HTML
    When   load_valid() and load_view() are called
    Then   no state is returned, so the document is processed again instead of showing the
           markup as literal text
    """
    repo = _repo(tmp_path)
    src = _source_file(tmp_path)
    _write_legacy_state(repo, src, markup)

    assert repo.load_valid(src) is None


def test_markup_state_with_text_format_field_is_kept(tmp_path: Path) -> None:
    """
    Given  a current state JSON (with text_format) whose plain text contains "**"
    When   load_valid() is called
    Then   the state is kept: only states without the field are treated as legacy
    """
    repo = _repo(tmp_path)
    src = _source_file(tmp_path)
    state = repo.create(src, compute_file_hash(src))
    repo.save(src, dataclasses.replace(state, reading="**x**", text_format="plain", ocr_done=True))

    loaded = repo.load_valid(src)

    assert loaded is not None
    assert loaded.reading == "**x**"


def test_state_with_fields_dropped_by_newer_versions_still_loads(tmp_path: Path) -> None:
    """
    Given  a state JSON that still carries the removed ocr_source_output / correction_text_format
    When   load_valid() is called
    Then   the unknown keys are ignored and the cached texts are kept
    """
    repo = _repo(tmp_path)
    src = _source_file(tmp_path)
    state = repo.create(src, compute_file_hash(src))
    payload = dataclasses.asdict(
        dataclasses.replace(state, reading="**x**", text_format="markdown", ocr_done=True)
    )
    payload["ocr_source_output"] = "<b>x</b>"
    payload["correction_text_format"] = "markdown"
    repo.state_path_for_input(src).parent.mkdir(parents=True, exist_ok=True)
    repo.state_path_for_input(src).write_text(json.dumps(payload), encoding="utf-8")

    loaded = repo.load_valid(src)

    assert loaded is not None
    assert (loaded.reading, loaded.text_format) == ("**x**", "markdown")


def test_record_ocr_result_persists_the_text_format(tmp_path: Path) -> None:
    """
    Given  an OCR record whose text was parsed into Markdown from layout HTML
    When   record_ocr_result() is called and the state reloaded
    Then   text_format is persisted and exposed on the view
    """
    repo = _repo(tmp_path)
    src = _source_file(tmp_path)
    state = repo.create(src, compute_file_hash(src))

    repo.record_ocr_result(src, state, _ocr_record(compute_file_hash(src), text_format="markdown"))

    loaded = repo.load_valid(src)
    assert loaded is not None
    assert loaded.text_format == "markdown"
    assert to_view(src, loaded, source_id=str(src.resolve())).text_format == "markdown"


def test_correction_shares_the_raw_text_format_on_the_view(tmp_path: Path) -> None:
    """
    Given  a state whose OCR text is Markdown
    When   record_correction_result() is called and the view loaded
    Then   the view reports the correction in the same notation
    """
    repo = _repo(tmp_path)
    src = _source_file(tmp_path)
    state = dataclasses.replace(
        repo.create(src, compute_file_hash(src)),
        reading="~~a~~",
        text_format="markdown",
        ocr_done=True,
    )

    repo.record_correction_result(
        src,
        state,
        CorrectionRecord(answer_text="~~a~~ fixed", correction_config_hash="c"),
    )

    loaded = repo.load_valid(src)
    assert loaded is not None
    view = to_view(src, loaded, source_id=str(src.resolve()))
    assert view.answer_text == "~~a~~ fixed"
    assert view.text_format == "markdown"


def test_reset_from_ocr_stage_returns_the_format_to_plain(tmp_path: Path) -> None:
    """
    Given  a state with Markdown OCR text and a Markdown correction
    When   the state is reset from the OCR stage
    Then   the format returns to plain and the texts are cleared
    """
    repo = _repo(tmp_path)
    src = _source_file(tmp_path)
    state = dataclasses.replace(
        repo.create(src, compute_file_hash(src)),
        reading="**x**",
        text_format="markdown",
        answer_text="**x!**",
        ocr_done=True,
        correction_done=True,
    )

    cleared = repo.reset_from_stage(src, state, "ocr")

    assert cleared.text_format == "plain"
    assert (cleared.reading, cleared.answer_text) == ("", "")


def test_save_writes_through_a_temp_file_and_leaves_none_behind(tmp_path: Path) -> None:
    """
    Given  a repository and a stored state
    When   the state is saved again with new content
    Then   the file holds the new content, is valid JSON, and no ``.tmp`` file is left (the
           swap is atomic, so a process that ends during a save cannot leave half a file)
    """
    repo = _repo(tmp_path)
    source = _source_file(tmp_path)
    first = repo.load_or_create(source, "somehash")
    repo.save(source, first)

    second = dataclasses.replace(first, reading="new text", ocr_done=True)
    repo.save(source, second)

    path = repo.state_path_for_input(source)
    assert json.loads(path.read_text(encoding="utf-8"))["reading"] == "new text"
    assert list(path.parent.glob("*.tmp")) == []


def test_two_saves_never_share_a_temporary_file(tmp_path: Path) -> None:
    """
    Given  one document saved from two threads at once
    When   both saves run many times
    Then   none fails and the stored state is valid JSON
    """
    import threading  # noqa: PLC0415

    repo = _repo(tmp_path)
    source = _source_file(tmp_path)
    state = repo.load_or_create(source, "somehash")
    errors: list[BaseException] = []

    def work(text: str) -> None:
        try:
            for _ in range(30):
                repo.save(source, dataclasses.replace(state, reading=text))
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=work, args=(t,)) for t in ("a", "b")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    assert repo.load(source).reading in {"a", "b"}


def test_the_state_file_is_named_after_the_document_stem(tmp_path: Path) -> None:
    """
    Given  a document in a folder
    When   its state path is asked for
    Then   the file is named with the document stem, the same name the images carry
    """
    repo = _repo(tmp_path)
    (tmp_path / "input").mkdir()
    source = _source_file(tmp_path / "input", name="Anna.pdf")

    assert repo.state_path_for_input(source).name == f"{document_stem(source)}.json"


def test_two_documents_of_one_name_get_two_state_files(tmp_path: Path) -> None:
    """
    Given  two files called Anna.pdf in different folders
    When   each is saved
    Then   each keeps its own state, and neither overwrites the other
    """
    repo = _repo(tmp_path)
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    first = _source_file(tmp_path / "a", name="Anna.pdf", content="one")
    second = _source_file(tmp_path / "b", name="Anna.pdf", content="two")

    repo.save(first, dataclasses.replace(repo.load_or_create(first, "h1"), reading="first"))
    repo.save(second, dataclasses.replace(repo.load_or_create(second, "h2"), reading="second"))

    assert repo.load(first).reading == "first"
    assert repo.load(second).reading == "second"


# ── the transcription a proofreading was made from ────────────────────────


def test_record_correction_result_stores_the_source_it_was_made_from(tmp_path: Path) -> None:
    """
    Given  a state whose reading is done
    When   a proofreading is recorded with the identity of the text it was made from
    Then   the state holds that identity
    """
    repo = _repo(tmp_path)
    source = _source_file(tmp_path)
    state = dataclasses.replace(repo.load_or_create(source, "h"), ocr_done=True, reading="raw")

    updated = repo.record_correction_result(
        source,
        state,
        CorrectionRecord(
            answer_text="corrected", correction_config_hash="corr-h", source_hash="text-identity"
        ),
    )

    assert updated.answer_source_hash == "text-identity"


def test_record_ocr_result_clears_the_source_of_the_proofreading(tmp_path: Path) -> None:
    """
    Given  a state with a proofreading made from a text
    When   a new reading is recorded
    Then   the identity of the old text is gone with the proofreading
    """
    repo = _repo(tmp_path)
    source = _source_file(tmp_path)
    state = dataclasses.replace(
        repo.load_or_create(source, "h"),
        ocr_done=True,
        reading="raw",
        correction_done=True,
        answer_text="corrected",
        answer_source_hash="text-identity",
    )

    updated = repo.record_ocr_result(
        source,
        state,
        OcrResult(
            source_hash="h",
            reading="new raw",
            preview_img="",
            source_image="",
            ocr_config_hash="ocr-h",
            preview_config_hash="",
            text_format="plain",
        ),
    )

    assert updated.answer_source_hash == ""


def test_resetting_the_correction_clears_the_source_it_was_made_from(tmp_path: Path) -> None:
    """
    Given  a state with a proofreading made from a text
    When   the correction stage is reset
    Then   the identity of that text is cleared with the proofreading
    """
    repo = _repo(tmp_path)
    source = _source_file(tmp_path)
    state = dataclasses.replace(
        repo.load_or_create(source, "h"),
        ocr_done=True,
        reading="raw",
        correction_done=True,
        answer_text="corrected",
        answer_source_hash="text-identity",
    )

    updated = repo.reset_from_stage(source, state, "correction")

    assert updated.answer_source_hash == ""


#: The ``DocumentState`` fields that belong to each stage, by their prefix.  A field added for
#: a stage must be named here, so the reset table cannot silently miss it.
_STAGE_FIELD_PREFIXES: dict[str, tuple[str, ...]] = {
    "ocr": (
        "ocr_",
        "reading",
        "preview_",
        "page_images",
        "original_images",
        "source_image",
        "preprocess_steps",
    ),
    "correction": ("correction_",),
    "evaluation": ("evaluation_", "eval_"),
}


def _stage_fields(stage: str) -> set[str]:
    """Return the ``DocumentState`` fields that belong to *stage*."""
    prefixes = _STAGE_FIELD_PREFIXES[stage]
    return {
        name
        for name in (field.name for field in dataclasses.fields(DocumentState))
        if any(name.startswith(prefix) for prefix in prefixes)
    }


def _full_state(repo: StateRepository, source: Path) -> DocumentState:
    """Return a state with every stage done and every stage field set."""
    return dataclasses.replace(
        repo.create(source, compute_file_hash(source)),
        reading="raw",
        text_format="markdown",
        ocr_done=True,
        ocr_config_hash="ocr-h",
        preview_config_hash="prev-h",
        page_images=["p1.png"],
        original_images=["o1.png"],
        source_image="p1.png",
        preprocess_steps=["grayscale"],
        correction_done=True,
        answer_text="corrected",
        answer_review={"edits": []},
        answer_warnings=(detail("warning"),),
        sent_text="sent",
        sent_map={"<PERSON_1>": "Anna"},
        sent=_sent().to_dict(),
        correction_config_hash="corr-h",
        answer_source_hash="text-id",
        evaluation_done=True,
        evaluation_text="eval",
        evaluation_sent=_sent().to_dict(),
        eval_config_hash="eval-h",
    )


@pytest.mark.parametrize("stage", STAGE_ORDER)
def test_a_reset_clears_every_field_of_that_stage_and_the_later_ones(
    tmp_path: Path, stage: str
) -> None:
    """
    Given  a state with every stage done and every stage field set
    When   it is reset from *stage*
    Then   every field of that stage and of every later stage is back at its empty value
    """
    repo = _repo(tmp_path)
    src = _source_file(tmp_path)
    state = _full_state(repo, src)

    cleared = repo.reset_from_stage(src, state, stage)

    blank = repo.create(src, state.source_hash)
    for later in STAGE_ORDER[STAGE_ORDER.index(stage) :]:
        for name in _stage_fields(later):
            assert getattr(cleared, name) == getattr(blank, name), name


def test_a_record_with_the_dropped_fields_still_serves_its_results(tmp_path: Path) -> None:
    """
    Given  a stored v3 record that still carries the fields the app no longer reads
    When   it is loaded
    Then   it loads and its results are served
    """
    repo = _repo(tmp_path)
    src = _source_file(tmp_path)
    state = _full_state(repo, src)
    data = dataclasses.asdict(
        dataclasses.replace(state, answer_warnings=(), evaluation_warnings=())
    )
    # The remarks are records of their own, so the test writes them as the store does.
    data["answer_warnings"] = [message_record(m) for m in state.answer_warnings]
    data["evaluation_warnings"] = []
    data["correction_invalidated"] = True
    data["evaluation_invalidated"] = True
    data["ocr_prompt"] = "Transcribe."
    data["evaluate_prompt"] = "Review."
    repo.state_path_for_input(src).parent.mkdir(parents=True, exist_ok=True)
    repo.state_path_for_input(src).write_text(json.dumps(data), encoding="utf-8")

    loaded = repo.load_valid(src)

    assert loaded is not None
    assert loaded.reading == "raw"
    assert loaded.answer_text == "corrected"
    assert loaded.evaluation_text == "eval"


def _reconcile(
    repo: StateRepository,
    source: Path,
    state: DocumentState,
    *,
    preview_config_hash: str | None = None,
    **expected: object,
) -> DocumentState:
    """Reconcile *state* the way a run does: the policy decides, the store applies.

    *expected* overrides the hashes the current settings ask for; every hash not named is the
    one the state holds, so nothing is stale unless a test says so.
    """
    values: dict[str, object] = {
        "ocr_done": state.ocr_done,
        "ocr_config_hash": state.ocr_config_hash,
        "expected_ocr_config_hash": state.ocr_config_hash,
        "correction_done": state.correction_done,
        "correction_config_hash": state.correction_config_hash,
        "expected_correction_config_hash": state.correction_config_hash,
        "evaluation_done": state.evaluation_done,
        "eval_config_hash": state.eval_config_hash,
        "expected_eval_config_hash": state.eval_config_hash,
        "correction_source": state.answer_source_hash,
        "expected_correction_source": state.answer_source_hash,
    }
    values.update(expected)
    return repo.reconcile(
        source,
        state,
        source_hash=state.source_hash,
        stale_stage=first_stale_stage_for_hashes(StageHashes(**values)),  # ty: ignore[invalid-argument-type]
        preview_config_hash=(
            state.preview_config_hash if preview_config_hash is None else preview_config_hash
        ),
    )


def _done_state(repo: StateRepository, source: Path) -> DocumentState:
    """Return a state whose reading and proofreading are done and current."""
    return dataclasses.replace(
        repo.load_or_create(source, "h"),
        ocr_done=True,
        reading="raw",
        ocr_config_hash="ocr-h",
        correction_done=True,
        answer_text="corrected",
        correction_config_hash="corr-h",
        answer_source_hash="text-identity",
    )


def test_a_frozen_reading_is_not_reset_by_changed_settings(tmp_path: Path) -> None:
    """
    Given  a document whose transcription the teacher fixed, and changed reading settings
    When   the runtime config is reconciled
    Then   the reading stays: the teacher's text is what the document says
    """
    repo = _repo(tmp_path)
    source = _source_file(tmp_path)
    state = _done_state(repo, source)

    reconciled = _reconcile(repo, source, state, expected_ocr_config_hash="other", ocr_frozen=True)

    assert reconciled.ocr_done is True
    assert reconciled.reading == "raw"


def test_a_proofreading_the_teacher_worked_on_is_not_reset_by_changed_settings(
    tmp_path: Path,
) -> None:
    """
    Given  a document whose corrections the teacher worked on, and changed proofreading settings
    When   the runtime config is reconciled
    Then   the proofreading stays
    """
    repo = _repo(tmp_path)
    source = _source_file(tmp_path)
    state = _done_state(repo, source)

    reconciled = _reconcile(
        repo,
        source,
        state,
        expected_correction_config_hash="other",
        expected_correction_source="text-identity",
        correction_kept=True,
    )

    assert reconciled.correction_done is True
    assert reconciled.answer_text == "corrected"


def test_a_proofreading_made_from_another_text_is_reset_even_when_kept(tmp_path: Path) -> None:
    """
    Given  a document whose corrections the teacher worked on, and a transcription that changed
    When   the runtime config is reconciled
    Then   the proofreading is reset: it was made from a text the document no longer has
    """
    repo = _repo(tmp_path)
    source = _source_file(tmp_path)
    state = _done_state(repo, source)

    reconciled = _reconcile(
        repo, source, state, expected_correction_source="another-text", correction_kept=True
    )

    assert reconciled.correction_done is False
    assert reconciled.answer_source_hash == ""


@pytest.mark.parametrize("stage", STAGE_ORDER)
def test_reconcile_clears_the_stale_stage_and_the_later_ones(tmp_path: Path, stage: str) -> None:
    """
    Given  a state with every stage done and every stage field set
    When   it is reconciled with *stage* as the earliest stale stage, for a run that asks for
           no image preparation
    Then   every field of that stage and of every later stage is back at its empty value
    """
    repo = _repo(tmp_path)
    src = _source_file(tmp_path)
    state = _full_state(repo, src)

    reconciled = repo.reconcile(
        src,
        state,
        source_hash=state.source_hash,
        stale_stage=stage,  # ty: ignore[invalid-argument-type]
        preview_config_hash="",
    )

    blank = repo.create(src, state.source_hash)
    for later in STAGE_ORDER[STAGE_ORDER.index(stage) :]:
        for name in _stage_fields(later):
            assert getattr(reconciled, name) == getattr(blank, name), name


# ── The places of the scan (reading_layout) ────────────────────────────────────


def _place(start: int = 0, end: int = 3) -> ScanBox:
    """Return one line of a page, placed in a text and standing on a box."""
    box = ((0.1, 0.1), (0.9, 0.1), (0.9, 0.2), (0.1, 0.2))
    return ScanBox(page=0, start=start, end=end, confidence=0.9, boxes=(box,))


def _read_with_places(repo: StateRepository, src: Path, text: str, layout: tuple[ScanBox, ...]):
    """Record *text* read from one page, with *layout* as the places of its lines."""
    state = repo.create(src, compute_file_hash(src))
    return repo.record_ocr_result(
        src,
        state,
        _ocr_record(compute_file_hash(src), reading=text, layout=layout),
    )


def test_record_ocr_result_persists_the_places_of_the_reading(tmp_path: Path) -> None:
    """
    Given  an OCR record that holds where the page's lines stand in the text
    When   record_ocr_result() is called and the state reloaded
    Then   the places come back with the box, the confidence and the text they were made from
    """
    repo = _repo(tmp_path)
    src = _source_file(tmp_path)

    _read_with_places(repo, src, "abc", (_place(),))

    loaded = repo.load_valid(src)
    assert loaded is not None
    (place,) = stored_layout(loaded)
    assert (place.page, place.start, place.end) == (0, 0, 3)
    assert place.confidence == 0.9
    assert place.boxes == _place().boxes
    assert loaded.layout_version == LAYOUT_VERSION
    assert loaded.layout_source == text_identity("abc")


def test_a_layout_of_another_text_is_not_served(tmp_path: Path) -> None:
    """
    Given  a reading whose places were made from a text the document no longer has
    When   the state is reloaded
    Then   the reading is kept, and no places are served: they come with the next reading
    """
    repo = _repo(tmp_path)
    src = _source_file(tmp_path)
    state = _read_with_places(repo, src, "abc", (_place(),))

    repo.save(src, dataclasses.replace(state, reading="abc def"))

    loaded = repo.load_valid(src)
    assert loaded is not None
    assert loaded.reading == "abc def"
    assert stored_layout(loaded) == ()


def test_a_layout_of_another_version_is_not_served(tmp_path: Path) -> None:
    """
    Given  a reading whose places were made by a version this build does not know
    When   the state is reloaded
    Then   the reading is kept, and no places are served
    """
    repo = _repo(tmp_path)
    src = _source_file(tmp_path)
    state = _read_with_places(repo, src, "abc", (_place(),))

    repo.save(src, dataclasses.replace(state, layout_version=LAYOUT_VERSION + 1))

    loaded = repo.load_valid(src)
    assert loaded is not None
    assert stored_layout(loaded) == ()


def test_an_ocr_reset_drops_the_places(tmp_path: Path) -> None:
    """
    Given  a reading with places, and the file to be read again
    When   the OCR stage is invalidated
    Then   the places are gone with the reading they were made from
    """
    repo = _repo(tmp_path)
    src = _source_file(tmp_path)
    _read_with_places(repo, src, "abc", (_place(),))

    cleared = repo.invalidate_from_stage(src, "ocr")

    assert cleared is not None
    assert cleared.reading_layout == []
    assert cleared.layout_version == 0
