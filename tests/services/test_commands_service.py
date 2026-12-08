"""Unit tests for the writes: the teacher's texts and decisions."""

from __future__ import annotations

import dataclasses
from pathlib import Path
import shutil
from unittest.mock import MagicMock, patch
import pytest
from teachers_teammate.application.documents import DocumentCommands, WorkNotSavedError
from teachers_teammate.domain.document_state import (
    CorrectionRecord,
    document_texts_of,
    OcrResult,
    task_text_of,
)
from teachers_teammate.domain.freshness import stage_hashes
from teachers_teammate.domain.proofreading.carry import ReadingFix
from teachers_teammate.domain.proofreading.edits import edits as word_edits
from teachers_teammate.domain.text import Text
from teachers_teammate.domain.proofreading.review import (
    CorrectionReview,
    edit_note,
    fits,
)
from teachers_teammate.domain.document_texts import edit
from teachers_teammate.domain.teacher_work import (
    CorrectionsWork,
    text_identity,
)
from teachers_teammate.infrastructure.document_store import FileDocumentStore
from teachers_teammate.infrastructure.preview_image_store import PreviewImageStore
from teachers_teammate.infrastructure.state_repository import (
    StateRepository,
    compute_file_hash,
)
from teachers_teammate.domain.teacher_work import WorkTooNewError
from teachers_teammate.infrastructure.teacher_work_store import TeacherWorkStore
from teachers_teammate.cache_keys import correction_key, with_task_text
from teachers_teammate.messages import detail
from teachers_teammate.infrastructure.storage_root import document_stem
from teachers_teammate.application.run._freshness import (
    CacheReconciliationService,
)
from tests.fakes.fake_result_cache import FakeResultCache
from tests.conftest import make_config, make_key_facts, teacher_work_store
from ._service_helpers import (
    _change_work,
    _commands_for,
    _texts_of,
    _make_svc,
    _proofread,
    _repo_with_document,
    reader_models_in_place,
)


@pytest.fixture(autouse=True)
def _reader_models_in_place(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Give every service of this file a store that holds the built-in reader's models."""
    reader_models_in_place(tmp_path, monkeypatch)


@pytest.mark.criterion("Leave_The_Printed_Text_Alone_Proofread_After_All")
def test_proofreading_the_task_text_again_keeps_the_mark_and_writes_one_entry_per_line(
    tmp_path: Path,
) -> None:
    """
    Given  a document whose two printed lines are marked, one of them with a fill-in
    When   the teacher proofreads the task text after all
    Then   each marked line is a "not task" entry, the mark stays, and nothing is left marked;
           leaving it alone again takes the entries back
    """
    repo, source = _repo_with_document(tmp_path)
    state = repo.load_valid(source)
    assert state is not None
    repo.save(
        source,
        dataclasses.replace(
            state,
            reading="Gymnasium Musterstadt\nName: Anna\nDie Ferien waren schön.\n"
            "Am Montag war die Klasse im Museum.\nDer Lehrer sammelt die Hefte ein.\n",
            task_passages=["Gymnasium Musterstadt"],
        ),
    )
    marked = repo.load_valid(source)
    assert marked is not None
    assert task_text_of(marked, None, Text.parse)

    changed = _commands_for(repo).proofread_task_text_again(make_config(tmp_path), source=source)

    stored = repo.load_valid(source)
    work = teacher_work_store().load(marked.source_hash)
    assert changed is True
    assert stored is not None
    assert stored.task_passages == marked.task_passages
    assert work is not None
    assert work.not_task == ("Gymnasium Musterstadt",)
    assert task_text_of(stored, work, Text.parse) == ()

    left_alone = _commands_for(repo).leave_task_text_alone(make_config(tmp_path), source=source)

    again = teacher_work_store().load(marked.source_hash)
    assert left_alone is True
    assert again is None  # nothing else was in the work, so its file is gone


@pytest.mark.criterion("Stage_Specific_Rerun_Right_Click_Works_On_Those_Documents")
def test_invalidate_from_stage_resets_exactly_the_files_it_is_given(tmp_path: Path) -> None:
    """
    Given  a stored document and a file the store knows nothing about
    When   invalidate_from_stage() is called with both
    Then   only the stored document is reset, and nothing failed
    """
    repo, source = _repo_with_document(tmp_path, corrected="Hello world.")
    unknown = tmp_path / "other.txt"
    unknown.write_text("nothing stored")
    commands = _commands_for(repo)

    failures = commands.invalidate_from_stage(
        make_config(tmp_path), files=[source, unknown], stage="correction"
    )

    assert failures == ()
    stored = repo.load_valid(source)
    assert stored is not None and not stored.correction_done


def test_invalidate_from_stage_accumulates_oserror_failures(tmp_path: Path) -> None:
    """
    Given  a store whose reset of the cache raises OSError
    When   invalidate_from_stage() is called
    Then   the failure names the file and carries the reason as a message
    """
    source = tmp_path / "bad.png"
    source.touch()
    mock_store = MagicMock()
    mock_store.forget_from_stage.side_effect = OSError("disk full")
    commands = DocumentCommands(facts=make_key_facts(), documents_for=lambda _config: mock_store)

    failures = commands.invalidate_from_stage(make_config(tmp_path), files=[source], stage="ocr")

    assert failures == (("bad.png", detail("disk full")),)


# ── The teacher's texts and decisions ──────────────────────────────────────


def test_edit_transcription_stores_the_teachers_text(tmp_path: Path) -> None:
    """
    Given  a document whose transcription the machine read
    When   edit_transcription() is called with the teacher's text
    Then   the view carries that text and the cache keeps the machine's own
    """
    repo, source = _repo_with_document(tmp_path)
    commands = _commands_for(repo)

    view = commands.edit_transcription(make_config(tmp_path), source=source, text="hello, world")

    assert view is not None
    assert view.transcription == "hello, world"
    assert view.work.transcription_changed is True
    assert repo.load_valid(source).reading == "hello world"


def test_edit_transcription_resets_the_proofreading_and_drops_the_part(tmp_path: Path) -> None:
    """
    Given  a document with a proofreading the teacher checked
    When   edit_transcription() is called
    Then   the cache's correction stage is reset and the corrections part is gone
    """
    repo, source = _repo_with_document(tmp_path, corrected="Hello world.")
    commands = _commands_for(repo)
    config = make_config(tmp_path)
    assert commands.set_checked(config, source=source, checked=True) is not None

    view = commands.edit_transcription(config, source=source, text="hello, world")

    assert view is not None
    assert view.corrected == ""
    assert view.work.corrections_checked is False
    assert repo.load_valid(source).correction_done is False


def test_edit_transcription_keeps_the_transcription_check(tmp_path: Path) -> None:
    """
    Given  a transcription the teacher checked
    When   edit_transcription() is called
    Then   the check stays: it names the text they were given, and they changed it
    """
    repo, source = _repo_with_document(tmp_path)
    commands = _commands_for(repo)
    config = make_config(tmp_path)
    assert commands.set_checked(config, source=source, checked=True) is not None

    view = commands.edit_transcription(config, source=source, text="hello, world")

    assert view is not None
    assert view.work.transcription_checked is True


def test_edit_corrected_without_a_proofreading_returns_none(tmp_path: Path) -> None:
    """
    Given  a document the machine read but did not proofread
    When   edit_corrected() is called
    Then   None is returned: there is no answer to bind the corrections to
    """
    repo, source = _repo_with_document(tmp_path)

    view = _commands_for(repo).edit_corrected(
        make_config(tmp_path), source=source, text="Hello world."
    )

    assert view is None


def test_edit_corrected_stores_the_teachers_corrections(tmp_path: Path) -> None:
    """
    Given  a document with a stored proofreading
    When   edit_corrected() is called with the teacher's text
    Then   the view carries it as the corrected text and the machine's own next to it
    """
    repo, source = _repo_with_document(tmp_path, corrected="Hello world.")
    commands = _commands_for(repo)

    view = commands.edit_corrected(make_config(tmp_path), source=source, text="Hello, world!")

    assert view is not None
    assert view.corrected == "Hello, world!"
    assert view.answer_text == "Hello world."
    assert view.work.corrections_changed is True
    assert repo.load_valid(source).answer_text == "Hello world."


def test_set_checked_on_a_transcription_stores_a_copy(tmp_path: Path) -> None:
    """
    Given  a document the machine read but did not proofread
    When   set_checked() is called
    Then   the transcription is checked and stored as a copy of the text it was given
    """
    repo, source = _repo_with_document(tmp_path)
    commands = _commands_for(repo)

    view = commands.set_checked(make_config(tmp_path), source=source, checked=True)

    assert view is not None
    assert view.work.transcription_checked is True
    assert view.work.checked_label == "text"
    assert view.transcription == "hello world"


def test_a_refused_write_is_reported_and_resets_nothing(tmp_path: Path) -> None:
    """
    Given  a work store that refuses to write (a file saved by a newer version)
    When   edit_transcription() is called for a document that has a proofreading
    Then   WorkNotSavedError says so (too new), and the stored proofreading is untouched
    """
    repo, source = _repo_with_document(tmp_path, corrected="Hello world.")
    work_store = MagicMock()
    work_store.load.return_value = None
    work_store.update.side_effect = WorkTooNewError("newer")
    commands = _commands_for(repo, work_store=work_store)

    with pytest.raises(WorkNotSavedError) as raised:
        commands.edit_transcription(make_config(tmp_path), source=source, text="mine")

    assert raised.value.too_new is True
    assert raised.value.name == source.name
    stored = repo.load_valid(source)
    assert stored is not None
    assert stored.correction_done
    assert stored.answer_text == "Hello world."


def test_a_write_that_fails_is_reported_not_too_new(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Given  a work store that cannot write (a folder that is not writable)
    When   the teacher marks the document as checked
    Then   WorkNotSavedError says so, and says it is not a newer version's file
    """
    repo, source = _repo_with_document(tmp_path, corrected="Hello world.")
    work_store = TeacherWorkStore(tmp_path / "work")
    monkeypatch.setattr(work_store, "update", MagicMock(side_effect=PermissionError("denied")))
    commands = _commands_for(repo, work_store=work_store)

    with pytest.raises(WorkNotSavedError) as raised:
        commands.set_checked(make_config(tmp_path), source=source, checked=True)

    assert raised.value.too_new is False


def test_invalidate_from_stage_drops_the_parts_the_stage_takes(tmp_path: Path) -> None:
    """
    Given  a document whose transcription and corrections the teacher worked on
    When   the proofreading is re-run, then the reading
    Then   the corrections part goes first, and the transcription part with the reading
    """
    repo, source = _repo_with_document(tmp_path, corrected="Hello world.")
    work_store = TeacherWorkStore(tmp_path / "work")
    commands = _commands_for(repo, work_store=work_store)
    config = make_config(tmp_path)
    commands.edit_transcription(config, source=source, text="hello, world")
    commands.edit_corrected(config, source=source, text="Hello, world!")
    source_hash = compute_file_hash(source)

    commands.invalidate_from_stage(config, files=[source], stage="correction")

    work = work_store.load(source_hash)
    assert work is not None
    assert work.corrections is None
    assert work.transcription is not None

    commands.invalidate_from_stage(config, files=[source], stage="ocr")

    assert work_store.load(source_hash) is None


@pytest.mark.criterion("Keep_Worked_On_Corrections_My_Work_Is_Stored_Apart")
def test_a_teachers_transcription_survives_reconcile(tmp_path: Path) -> None:
    """
    Given  a transcription the teacher fixed
    When   the cache is reconciled against the same (unchanged) runtime config
    Then   the reading is not redone and the teacher's text is still the one the view shows
    """
    source = tmp_path / "note.txt"
    source.write_text("hello")
    cfg = make_config(tmp_path, correction_enabled=False)

    repo = StateRepository(tmp_path / "state")
    work_store = TeacherWorkStore(tmp_path / "work")
    commands = DocumentCommands(
        facts=make_key_facts(),
        documents_for=lambda _c: FileDocumentStore(repo, work_store),
    )
    repo.record_ocr_result(
        source,
        repo.load_or_create(source, compute_file_hash(source)),
        OcrResult(
            source_hash=compute_file_hash(source),
            reading="hello",
            preview_img="",
            source_image="",
            ocr_config_hash="ocr",
            preview_config_hash="",
            text_format="plain",
        ),
    )
    commands.edit_transcription(cfg, source=source, text="MANUAL")

    recon = CacheReconciliationService(
        facts=make_key_facts(),
        state_repo=repo,
        artifact_store=PreviewImageStore(tmp_path / "art"),
        config=cfg,
        work_store=work_store,
        stem=document_stem,
    )
    ctx = recon.prepare(source, source_hash=compute_file_hash(source))

    assert ctx.state.ocr_done is True
    assert ctx.state.reading == "hello"
    assert ctx.texts.work is not None
    assert ctx.texts.work.transcription is not None
    assert ctx.texts.work.transcription.text == "MANUAL"
    assert ctx.texts.transcription.source == "MANUAL"


# ── What was sent ─────────────────────────────────────────────────────────


def test_invalidate_from_stage_invalid_stage_propagates_value_error(tmp_path: Path) -> None:
    """
    Given  a non-empty files list and an invalid stage name
    When   invalidate_from_stage() is called
    Then   ValueError is raised (normalize_stage rejects the unknown stage name)
    """
    source = tmp_path / "doc.png"
    source.touch()
    mock_store = MagicMock()
    commands = DocumentCommands(facts=make_key_facts(), documents_for=lambda _config: mock_store)

    with pytest.raises(ValueError, match="Invalid stage"):
        commands.invalidate_from_stage(make_config(tmp_path), files=[source], stage="nonexistent")

    mock_store.forget_from_stage.assert_not_called()


def test_edit_transcription_keeps_the_documents_notation(tmp_path: Path) -> None:
    """
    Given  a document read as Markdown
    When   edit_transcription() is called with its text in that notation
    Then   the view keeps the Markdown notation and the teacher's text
    """
    repo, source = _repo_with_document(tmp_path, text_format="markdown")
    commands = _commands_for(repo)

    view = commands.edit_transcription(make_config(tmp_path), source=source, text="~~a~~ b!")

    assert view is not None
    assert (view.transcription, view.text_format) == ("~~a~~ b!", "markdown")


# ── A reading fix that leaves the proofreading standing ────────────────────

#: The read text and its proofreading, for the documents these tests fix a word in.
_PROOFREAD = ("hello world", "hello there")


def _reviewed(raw: str, corrected: str) -> dict:
    """Return the stored review of a proofreading from *raw* to *corrected*."""
    return CorrectionReview(
        edits=tuple(
            edit_note(edit, category="word_choice", explanation="Wortwahl.")
            for edit in word_edits(raw, corrected)
        )
    ).to_dict()


def _document_with_proofreading(
    tmp_path: Path, *, text_format: str = "plain"
) -> tuple[StateRepository, Path]:
    """A store holding one document that read ``hello world``, proofread to ``hello there``."""
    return _repo_with_document(
        tmp_path, corrected="hello there", review=_reviewed(*_PROOFREAD), text_format=text_format
    )


@pytest.mark.criterion("Manual_Text_Editing_Edit_Away_Keeps_The_Proofreading")
def test_edit_transcription_carries_a_fix_away_from_the_corrections(tmp_path: Path) -> None:
    """
    Given  a document whose proofreading corrects ``world`` to ``there``
    When   edit_transcription() fixes ``hello``, a word the proofreading did not change
    Then   the proofreading comes with the fix and its review still points at its words
    """
    repo, source = _document_with_proofreading(tmp_path)
    commands = _commands_for(repo)

    view = commands.edit_transcription(make_config(tmp_path), source=source, text="hallo world")

    state = repo.load_valid(source)
    assert state is not None
    assert state.correction_done is True
    assert state.answer_text == "hallo there"
    assert state.answer_source_hash == text_identity("hallo world")
    assert view is not None and view.corrected == "hallo there"
    assert view.answer_review is not None
    assert fits(view.answer_review, "hallo world")


def test_a_fix_back_to_the_reading_keeps_the_teachers_corrections(tmp_path: Path) -> None:
    """
    Given  a proofread document whose teacher's corrected text took a carried fix
    When   edit_transcription() fixes the reading's own words back in
    Then   their text is theirs still, and comes with the answer the fix carried over
    """
    repo, source = _document_with_proofreading(tmp_path)
    commands = _commands_for(repo)
    config = make_config(tmp_path)
    assert commands.edit_corrected(config, source=source, text="hello there.") is not None
    commands.edit_transcription(config, source=source, text="hallo world")

    view = commands.edit_transcription(config, source=source, text="hello world")

    assert view is not None
    assert view.corrected == "hello there."
    work = teacher_work_store().load(compute_file_hash(source))
    assert work is not None and work.transcription is None
    assert work.corrections is not None
    assert work.corrections.text == "hello there."


def test_a_carried_proofreading_was_made_from_the_text_the_document_has(tmp_path: Path) -> None:
    """
    Given  a document whose proofreading a reading fix was carried into
    When   the freshness of its stages is asked for, as a run and the queue do
    Then   the answer belongs to the current text, so nothing sends it to be proofread again
    """
    repo, source = _document_with_proofreading(tmp_path)
    commands = _commands_for(repo)
    config = make_config(tmp_path)

    commands.edit_transcription(config, source=source, text="hallo world")

    state = repo.load_valid(source)
    assert state is not None
    work = teacher_work_store().load(compute_file_hash(source))
    hashes = stage_hashes(
        state,
        document_texts_of(state, work, Text.parse),
        commands._expected(config, source, ()),
    )
    assert hashes.correction_source == hashes.expected_correction_source != ""


def test_a_carried_fix_clears_the_content_review(tmp_path: Path) -> None:
    """
    Given  a document with a proofreading and a content review
    When   edit_transcription() carries a fix into the proofreading
    Then   the content review is gone: it was made from the text the fix changed
    """
    repo, source = _document_with_proofreading(tmp_path)
    commands = _commands_for(repo)
    state = repo.load_valid(source)
    assert state is not None
    repo.record_evaluation_result(source, state, evaluation_text="Gut.", eval_config_hash="eval")

    commands.edit_transcription(make_config(tmp_path), source=source, text="hallo world")

    carried = repo.load_valid(source)
    assert carried is not None
    assert carried.correction_done is True
    assert carried.evaluation_done is False
    assert carried.evaluation_text == ""


@pytest.mark.criterion("Manual_Text_Editing_Edit_Away_Keeps_The_Proofreading")
@pytest.mark.criterion("Mark_Document_Checked_Changed_Proofreading_Takes_The_Mark")
def test_a_carried_fix_rebinds_the_teachers_corrections_and_unchecks_them(tmp_path: Path) -> None:
    """
    Given  a proofread document with the teacher's own corrected text, checked, one item looked at
    When   edit_transcription() carries a fix into the proofreading
    Then   their text takes the fix, stays theirs, and is no longer checked
    """
    repo, source = _document_with_proofreading(tmp_path)
    commands = _commands_for(repo)
    config = make_config(tmp_path)
    assert commands.edit_corrected(config, source=source, text="hello there.") is not None
    assert commands.set_checked(config, source=source, checked=True) is not None
    commands.mark_looked_at(config, source=source, keys=["edit:1"])

    view = commands.edit_transcription(config, source=source, text="hallo world")

    assert view is not None
    assert view.corrected == "hallo there."
    assert view.work.corrections_checked is False
    work = teacher_work_store().load(compute_file_hash(source))
    assert work is not None and work.corrections is not None
    assert work.corrections.text == "hallo there."
    assert work.corrections.checked is False
    assert work.corrections.looked_at == frozenset({"edit:1"})


@pytest.mark.criterion("Manual_Text_Editing_Edit_Near_A_Correction_Takes_It_Away")
def test_edit_transcription_resets_when_a_fix_touches_a_correction(tmp_path: Path) -> None:
    """
    Given  a document whose proofreading corrects ``world`` to ``there``
    When   edit_transcription() fixes that same word
    Then   the proofreading is reset: its explanation is about words that are no longer there
    """
    repo, source = _document_with_proofreading(tmp_path)
    commands = _commands_for(repo)

    view = commands.edit_transcription(make_config(tmp_path), source=source, text="hello earth")

    state = repo.load_valid(source)
    assert state is not None
    assert state.correction_done is False
    assert view is not None and view.corrected == ""


def test_the_teachers_own_text_that_cannot_take_the_fix_drops_the_proofreading(
    tmp_path: Path,
) -> None:
    """
    Given  a proofread document whose teacher's text holds the fixed word twice
    When   edit_transcription() carries a fix into the proofreading
    Then   nothing is carried: their text would get the fix in the wrong place
    """
    repo, source = _document_with_proofreading(tmp_path)
    commands = _commands_for(repo)
    config = make_config(tmp_path)
    assert commands.edit_corrected(config, source=source, text="hello hello there.") is not None

    commands.edit_transcription(config, source=source, text="hallo world")

    state = repo.load_valid(source)
    assert state is not None
    assert state.correction_done is False


@pytest.mark.criterion("Manual_Text_Editing_Edit_Near_A_Correction_Takes_It_Away")
def test_a_marked_up_transcription_carries_no_proofreading(tmp_path: Path) -> None:
    """
    Given  a proofread document read as Markdown
    When   edit_transcription() stores a Markdown transcription with a safe fix in it
    Then   the proofreading is reset: its plain offsets say nothing about marked-up text
    """
    repo, source = _document_with_proofreading(tmp_path, text_format="markdown")
    commands = _commands_for(repo)

    view = commands.edit_transcription(make_config(tmp_path), source=source, text="**hallo** world")

    state = repo.load_valid(source)
    assert state is not None
    assert state.correction_done is False
    assert view is not None and view.text_format == "markdown"


@pytest.mark.parametrize(
    ("text", "notation", "expected"),
    [
        ("hallo world", "plain", ReadingFix.CARRIED),
        ("hello earth", "plain", ReadingFix.TOUCHED_CORRECTION),
        ("**hallo** world", "markdown", ReadingFix.NOT_CARRIED),
    ],
)
def test_the_view_says_what_the_fix_did_to_the_proofreading(
    tmp_path: Path, text: str, notation: str, expected: ReadingFix
) -> None:
    """
    Given  a proofread document, in a plain or a marked-up notation
    When   a fix away from the corrections, one in a correction, or one in a marked-up text is stored
    Then   the view says carried, touched a correction, or not carried
    """
    repo, source = _document_with_proofreading(tmp_path, text_format=notation)
    commands = _commands_for(repo)

    view = commands.edit_transcription(make_config(tmp_path), source=source, text=text)

    assert view is not None and view.reading_fix is expected


def test_a_carry_that_was_not_stored_is_not_shown(tmp_path: Path) -> None:
    """
    Given  a proofread document whose cache cannot be written
    When   edit_transcription() stores a fix the proofreading could be carried over
    Then   the view says nothing was carried and shows no proofreading the cache does not hold
    """
    repo, source = _document_with_proofreading(tmp_path)
    commands = _commands_for(repo)

    with patch.object(repo, "carry_correction", side_effect=OSError("read-only")):
        view = commands.edit_transcription(make_config(tmp_path), source=source, text="hallo world")

    assert view is not None and view.reading_fix is ReadingFix.NOT_CARRIED
    assert view.corrected == ""


def test_a_fix_in_a_document_without_a_proofreading_has_nothing_to_lose(tmp_path: Path) -> None:
    """
    Given  a document that was only read
    When   edit_transcription() stores a fix
    Then   the view says there was no proofreading to keep or lose
    """
    repo, source = _repo_with_document(tmp_path)
    commands = _commands_for(repo)

    view = commands.edit_transcription(make_config(tmp_path), source=source, text="hallo world")

    assert view is not None and view.reading_fix is ReadingFix.NONE


def test_a_proofreading_without_a_review_is_carried_without_one(tmp_path: Path) -> None:
    """
    Given  a proofreading that was stored with no review
    When   edit_transcription() carries a fix into it
    Then   the corrected text takes the fix and the document still has no review, rather than an
           empty one that would show the model's changes as the teacher's
    """
    repo, source = _repo_with_document(tmp_path, corrected="hello there", review=None)
    commands = _commands_for(repo)

    view = commands.edit_transcription(make_config(tmp_path), source=source, text="hallo world")

    state = repo.load_valid(source)
    assert state is not None
    assert state.answer_review is None
    assert view is not None and view.answer_review is None
    assert view.corrected == "hallo there"


def test_corrections_of_another_answer_are_not_rebound_to_the_carried_one(tmp_path: Path) -> None:
    """
    Given  a proofread document whose stored corrections belong to an older answer, with an
           item looked at
    When   edit_transcription() carries a fix into the proofreading
    Then   the old corrections are dropped, and nothing counts as looked at on the carried answer
    """
    repo, source = _document_with_proofreading(tmp_path)
    commands = _commands_for(repo)
    _change_work(
        source,
        lambda work: dataclasses.replace(
            work,
            corrections=CorrectionsWork(
                bound_to="an older answer", looked_at=frozenset({"edit:1"})
            ),
        ),
    )

    view = commands.edit_transcription(make_config(tmp_path), source=source, text="hallo world")

    work = teacher_work_store().load(compute_file_hash(source))
    assert work is not None and work.corrections is None
    assert view is not None and view.work.looked_at == frozenset()


def test_deleting_a_word_and_typing_another_keeps_the_proofreading(tmp_path: Path) -> None:
    """
    Given  a proofread document, and a typing stored twice: a word the proofreading did not
           change is deleted, then another put in its place
    When   both saves are stored
    Then   the proofreading is still there and its text has the new word, once, with one space
    """
    repo, source = _document_with_proofreading(tmp_path)
    commands = _commands_for(repo)
    config = make_config(tmp_path)

    commands.edit_transcription(config, source=source, text=" world")
    view = commands.edit_transcription(config, source=source, text="hallo world")

    assert view is not None
    assert view.correction_done is True
    assert view.corrected == "hallo there"


# ── Run preflight & model-list caching ──────────────────────────────────────


def test_checking_a_document_whose_proofreading_was_kept_leaves_it_kept(tmp_path: Path) -> None:
    """
    Given  a proofreading the teacher worked on, made with other settings than today's
    When   the teacher marks the document as checked
    Then   the view that comes back still has the proofreading done, and says it was kept
    """
    _made, repo, [worked] = _proofread(tmp_path, "worked.txt")
    _change_work(
        worked,
        lambda work: edit(
            _texts_of(repo, worked, work), "corrected by the teacher"
        ).work_or_raise(),
    )
    other = make_config(tmp_path, correction_enabled=True, correction_model="qwen3.5:4b")
    svc = _make_svc(result_cache=FakeResultCache(repo))

    view = svc.commands.set_checked(other, source=worked, checked=True)

    assert view is not None
    assert view.correction_done is True
    assert view.work.kept_over_settings is True
    assert view.work.corrections_checked is True


def test_a_stored_mark_shows_a_stage_stale_by_its_settings_as_not_done(tmp_path: Path) -> None:
    """
    Given  a proofread document the teacher did nothing to, and other proofreading settings
    When   a mark that is not work (an unchecked toggle) is stored
    Then   the view says the proofreading is not done, as the queue and the run would
    """
    _made, repo, [source] = _proofread(tmp_path, "essay.txt")
    other = make_config(tmp_path, correction_enabled=True, correction_model="qwen3.5:4b")
    svc = _make_svc(result_cache=FakeResultCache(repo))

    view = svc.commands.set_checked(other, source=source, checked=False)

    assert view is not None
    assert view.correction_done is False
    assert view.work.kept_over_settings is False


def test_corrections_of_no_stored_answer_are_dropped_and_not_asked_about_again(
    tmp_path: Path,
) -> None:
    """
    Given  corrections the teacher worked on whose proofreading is gone from the cache
    When   the teacher went on with the run and the corrections are dropped
    Then   the next look at the run no longer names them
    """
    made, repo, [worked] = _proofread(tmp_path, "worked.txt")
    _change_work(
        worked,
        lambda work: edit(
            _texts_of(repo, worked, work), "corrected by the teacher"
        ).work_or_raise(),
    )
    shutil.rmtree(tmp_path / "state")
    svc = _make_svc(result_cache=FakeResultCache(repo))
    assert svc.documents.worked_on_documents(made, [worked], run_proofreads=True).unbound == (
        worked,
    )

    svc.commands.drop_unbound_corrections(made, files=[worked])

    assert svc.documents.worked_on_documents(made, [worked], run_proofreads=True).unbound == ()
    assert teacher_work_store().load(compute_file_hash(worked)) is None


def test_corrections_that_apply_are_not_dropped_as_unbound(tmp_path: Path) -> None:
    """
    Given  corrections the teacher worked on whose proofreading is still stored
    When   the unbound corrections are dropped
    Then   these are left alone: they belong to a stored answer
    """
    made, repo, [worked] = _proofread(tmp_path, "worked.txt")
    _change_work(
        worked,
        lambda work: edit(
            _texts_of(repo, worked, work), "corrected by the teacher"
        ).work_or_raise(),
    )
    svc = _make_svc(result_cache=FakeResultCache(repo))

    svc.commands.drop_unbound_corrections(made, files=[worked])

    work = teacher_work_store().load(compute_file_hash(worked))
    assert work is not None and work.corrections is not None
    assert work.corrections.text == "corrected by the teacher"


@pytest.mark.criterion("Keep_Worked_On_Corrections_Run_Asks_Once")
def test_keeping_the_changes_stamps_the_settings_on_corrections_that_apply(tmp_path: Path) -> None:
    """
    Given  a document whose corrections apply to the stored proofreading
    When   *Keep my changes* is recorded for it, with the files themselves
    Then   the corrections remember the settings they were kept over
    """
    _made, repo, [worked] = _proofread(tmp_path, "worked.txt")
    _change_work(
        worked,
        lambda work: edit(
            _texts_of(repo, worked, work), "corrected by the teacher"
        ).work_or_raise(),
    )
    other = make_config(tmp_path, correction_enabled=True, correction_model="qwen3.5:4b")
    svc = _make_svc(result_cache=FakeResultCache(repo))

    svc.commands.keep_teacher_work(other, files=[worked])

    stamped = teacher_work_store().load(compute_file_hash(worked))
    assert stamped is not None and stamped.corrections is not None
    assert stamped.corrections.kept_under == correction_key(
        other,
        svc.recommendations.windows_for(other),
        make_key_facts(),
    )


@pytest.mark.criterion("Keep_Worked_On_Corrections_Run_Asks_Once")
def test_keeping_the_changes_stamps_the_key_of_a_document_with_task_text(tmp_path: Path) -> None:
    """
    Given  a document with a marked printed line whose corrections apply to the stored answer
    When   *Keep my changes* is recorded for it
    Then   the stamp is the key the queue compares with, its task text included, so the same
           settings do not ask again
    """
    _made, repo, [worked] = _proofread(tmp_path, "worked.txt")
    state = repo.load_valid(worked)
    assert state is not None
    first_line = state.reading.splitlines()[0]
    repo.save(worked, dataclasses.replace(state, task_passages=[first_line]))
    _change_work(
        worked,
        lambda work: edit(
            _texts_of(repo, worked, work), "corrected by the teacher"
        ).work_or_raise(),
    )
    other = make_config(tmp_path, correction_enabled=True, correction_model="qwen3.5:4b")
    svc = _make_svc(result_cache=FakeResultCache(repo))

    svc.commands.keep_teacher_work(other, files=[worked])

    stamped = teacher_work_store().load(compute_file_hash(worked))
    assert stamped is not None and stamped.corrections is not None
    settings_key = correction_key(other, svc.recommendations.windows_for(other), make_key_facts())
    marked = repo.load_valid(worked)
    assert marked is not None
    assert stamped.corrections.kept_under == with_task_text(
        other, settings_key, task_text_of(marked, stamped, Text.parse)
    )
    assert stamped.corrections.kept_under != settings_key


def test_keeping_the_changes_does_not_stamp_corrections_of_another_answer(tmp_path: Path) -> None:
    """
    Given  corrections the teacher worked on, written on an answer that is not the stored one
    When   *Keep my changes* is recorded for the document
    Then   they are not stamped: they are not what the teacher kept
    """
    _made, repo, [worked] = _proofread(tmp_path, "worked.txt")
    _change_work(
        worked,
        lambda work: dataclasses.replace(
            work, corrections=CorrectionsWork(bound_to="another-answer", text="Anders")
        ),
    )
    other = make_config(tmp_path, correction_enabled=True, correction_model="qwen3.5:4b")
    svc = _make_svc(result_cache=FakeResultCache(repo))

    svc.commands.keep_teacher_work(other, files=[worked])

    stamped = teacher_work_store().load(compute_file_hash(worked))
    assert stamped is not None and stamped.corrections is not None
    assert stamped.corrections.kept_under == ""


def test_a_rerun_that_cannot_drop_the_work_resets_nothing(tmp_path: Path) -> None:
    """
    Given  a document the teacher worked on, whose work cannot be written
    When   the proofreading is invalidated for a re-run
    Then   the failure is reported, the cache is left as it was, and the document is not run
    """
    repo, source = _repo_with_document(tmp_path, corrected="Hello world.")
    work_store = MagicMock()
    work_store.update.side_effect = PermissionError("denied")
    commands = _commands_for(repo, work_store=work_store)

    failures = commands.invalidate_from_stage(
        make_config(tmp_path), files=[source], stage="correction"
    )

    assert len(failures) == 1 and source.name in failures[0]
    stored = repo.load_valid(source)
    assert stored is not None and stored.correction_done


@pytest.mark.criterion("Mark_Document_Checked_Changed_Proofreading_Takes_The_Mark")
def test_a_new_proofreading_starts_unchecked(tmp_path: Path) -> None:
    """
    Given  a proofread document the teacher marked as checked
    When   it is proofread again and the answer differs
    Then   the document no longer reads as checked
    """
    repo, source = _document_with_proofreading(tmp_path)
    commands = _commands_for(repo)
    config = make_config(tmp_path)
    checked = commands.set_checked(config, source=source, checked=True)
    assert checked is not None
    assert checked.work.corrections_checked is True

    state = repo.load(source)
    assert state is not None
    repo.record_correction_result(
        source,
        state,
        CorrectionRecord(
            answer_text="hello you",
            correction_config_hash=state.correction_config_hash,
            source_hash=state.answer_source_hash,
        ),
    )
    work = teacher_work_store().load(compute_file_hash(source))

    status = _texts_of(repo, source, work).status()
    assert status.corrections_checked is False
    assert status.checked_label == ""
