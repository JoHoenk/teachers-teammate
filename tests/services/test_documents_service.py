"""Unit tests for what the store says about a document."""

from __future__ import annotations

import dataclasses
from pathlib import Path
import shutil
import sys
from teachers_teammate.domain.hardware_profile import HardwareProfileSetting
from teachers_teammate.domain.stages import Stage
from teachers_teammate.application.ports import NameHider
from unittest.mock import MagicMock, patch
import pytest
from teachers_teammate.application.correction_options import proofreading_prompts
from teachers_teammate.application.documents import StageState
from teachers_teammate.domain.document_texts import edit, fix_reading, keep, look_at
from teachers_teammate.domain.text import text_of
from teachers_teammate.infrastructure.preview_image_store import PreviewImageStore
from teachers_teammate.infrastructure.state_repository import (
    StateRepository,
    compute_file_hash,
)
from teachers_teammate.cache_keys import correction_key, sent_record
from teachers_teammate.application.run._freshness import (
    CacheReconciliationService,
)
from teachers_teammate.domain.system_facts import GpuInfo
from teachers_teammate.infrastructure.storage_root import document_stem
from tests.conftest import make_config, make_key_facts, with_settings
from tests.fakes.fake_hardware_probe import FakeHardwareProbe
from tests.fakes.fake_result_cache import FakeResultCache
from ._service_helpers import (
    _change_work,
    _texts_of,
    _make_svc,
    _ollama_config,
    _proofread,
    _svc_with_document,
    reader_models_in_place,
)


@pytest.fixture(autouse=True)
def _reader_models_in_place(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Give every service of this file a store that holds the built-in reader's models."""
    reader_models_in_place(tmp_path, monkeypatch)


@pytest.mark.rule("Privacy_Settings_Are_Not_In_The_Key")
def test_a_privacy_setting_change_keeps_the_proofreading_and_says_so(tmp_path: Path) -> None:
    """
    Given  a document proofread with personal info removal off
    When   the setting is switched on and the views are reconciled
    Then   the proofreading stays done (so the next run asks no corrector and runs no
           anonymizer) and the view says it was made with other privacy settings
    """

    source = tmp_path / "note.txt"
    source.write_text("hello")
    off = make_config(tmp_path, correction_enabled=True, anonymization_enabled=False)
    on = make_config(tmp_path, correction_enabled=True, anonymization_enabled=True)

    repo = StateRepository(tmp_path / "state")
    artifacts = PreviewImageStore(tmp_path / "art")
    recon = CacheReconciliationService(
        facts=make_key_facts(),
        state_repo=repo,
        artifact_store=artifacts,
        config=off,
        stem=document_stem,
    )
    ctx = recon.prepare(source, source_hash=compute_file_hash(source))
    ctx = recon.record_ocr(
        source, ctx, reading="hello", preview_img="", source_image="", text_format="plain"
    )
    recon.record_correction(source, ctx, answer_text="hello corrected", source_text="hello")

    svc = _make_svc(result_cache=FakeResultCache(repo))
    row = svc.documents.queue_entries(on, [source])[0]

    assert row.correction is StageState.DONE
    assert row.sent[Stage.CORRECTION].record == sent_record(
        off, Stage.CORRECTION, facts=make_key_facts()
    )
    assert row.sent[Stage.CORRECTION].other_privacy_settings is True

    # The next run with the new settings: nothing is invalidated, so the corrector is skipped
    # and the anonymizer is never asked for a text that is not sent again.
    after = CacheReconciliationService(
        facts=make_key_facts(),
        state_repo=repo,
        artifact_store=artifacts,
        config=on,
        stem=document_stem,
    ).prepare(source, source_hash=compute_file_hash(source))

    assert after.state.correction_done is True
    assert after.state.answer_text == "hello corrected"
    assert after.state.sent == sent_record(off, Stage.CORRECTION, facts=make_key_facts()).to_dict()


def test_a_stale_stage_shows_no_line_about_how_it_was_sent(tmp_path: Path) -> None:
    """
    Given  a document proofread with one model
    When   the views are reconciled with another model, so the proofreading is stale
    Then   the view says it is not done and carries no record of how it was sent, since the
           result it describes will be made again
    """

    source = tmp_path / "note.txt"
    source.write_text("hello")
    made = make_config(tmp_path, correction_enabled=True, correction_model="qwen3.5:9b")
    now = make_config(tmp_path, correction_enabled=True, correction_model="qwen3.5:4b")
    repo = StateRepository(tmp_path / "state")
    recon = CacheReconciliationService(
        facts=make_key_facts(),
        state_repo=repo,
        artifact_store=PreviewImageStore(tmp_path / "art"),
        config=made,
        stem=document_stem,
    )
    ctx = recon.prepare(source, source_hash=compute_file_hash(source))
    ctx = recon.record_ocr(
        source, ctx, reading="hello", preview_img="", source_image="", text_format="plain"
    )
    recon.record_correction(source, ctx, answer_text="hello corrected")

    svc = _make_svc(result_cache=FakeResultCache(repo))
    row = svc.documents.queue_entries(now, [source])[0]

    assert row.correction is StageState.STALE
    assert row.sent == {}


def test_a_switched_off_proofreading_stays_done_and_is_kept(tmp_path: Path) -> None:
    """
    Given  a document proofread with the stage on
    When   the queue is reconciled with the stage switched off, and a run with it off follows
    Then   the proofreading still shows as done and the run keeps it: off means "this run does
           not do it", not "throw it away"
    """

    source = tmp_path / "note.txt"
    source.write_text("hello")
    on = make_config(tmp_path, correction_enabled=True)
    off = make_config(tmp_path, correction_enabled=False)
    repo = StateRepository(tmp_path / "state")
    artifacts = PreviewImageStore(tmp_path / "art")
    recon = CacheReconciliationService(
        facts=make_key_facts(),
        state_repo=repo,
        artifact_store=artifacts,
        config=on,
        stem=document_stem,
    )
    ctx = recon.prepare(source, source_hash=compute_file_hash(source))
    ctx = recon.record_ocr(
        source, ctx, reading="hello", preview_img="", source_image="", text_format="plain"
    )
    recon.record_correction(source, ctx, answer_text="hello corrected", source_text="hello")

    svc = _make_svc(result_cache=FakeResultCache(repo))
    row = svc.documents.queue_entries(off, [source])[0]

    assert row.correction is StageState.DONE

    after = CacheReconciliationService(
        facts=make_key_facts(),
        state_repo=repo,
        artifact_store=artifacts,
        config=off,
        stem=document_stem,
    ).prepare(source, source_hash=compute_file_hash(source))

    assert after.state.correction_done is True
    assert after.state.answer_text == "hello corrected"


def test_the_queue_and_the_check_view_agree_after_reconciliation(tmp_path: Path) -> None:
    """
    Given  a document read and proofread with one model, and a store reconciled with another
    When   the queue row and the Check view are read for it
    Then   both say the same thing: the reading is done and has text, the proofreading is gone
           (the reconciliation dropped it, so neither has a result to show)
    """

    source = tmp_path / "note.txt"
    source.write_text("hello")
    made = make_config(tmp_path, correction_enabled=True, correction_model="qwen3.5:9b")
    now = make_config(tmp_path, correction_enabled=True, correction_model="qwen3.5:4b")
    repo = StateRepository(tmp_path / "state")
    artifacts = PreviewImageStore(tmp_path / "art")
    recon = CacheReconciliationService(
        facts=make_key_facts(),
        state_repo=repo,
        artifact_store=artifacts,
        config=made,
        stem=document_stem,
    )
    ctx = recon.prepare(source, source_hash=compute_file_hash(source))
    ctx = recon.record_ocr(
        source, ctx, reading="hello", preview_img="", source_image="", text_format="plain"
    )
    recon.record_correction(source, ctx, answer_text="hello corrected", source_text="hello")
    CacheReconciliationService(
        facts=make_key_facts(),
        state_repo=repo,
        artifact_store=artifacts,
        config=now,
        stem=document_stem,
    ).prepare(source, source_hash=compute_file_hash(source))

    svc = _make_svc(result_cache=FakeResultCache(repo))
    row = svc.documents.queue_entries(now, [source])[0]
    view = svc.documents.load_view(now, source)

    assert view is not None
    assert row.has_text is True
    assert row.has_text == bool(view.transcription.strip())
    assert row.ocr is StageState.DONE and view.ocr_done is True
    assert row.correction is StageState.NONE and view.correction_done is False
    assert view.corrected == ""
    assert row.evaluation is StageState.NONE and view.evaluation_done is False


def test_the_queue_and_the_check_view_agree_about_a_file_without_a_result(tmp_path: Path) -> None:
    """
    Given  a file the store knows nothing about
    When   the queue row and the Check view are read for it
    Then   both say it has no text and no stage is done
    """

    source = tmp_path / "note.txt"
    source.write_text("hello")
    cfg = make_config(tmp_path)
    repo = StateRepository(tmp_path / "state")

    svc = _make_svc(result_cache=FakeResultCache(repo))
    row = svc.documents.queue_entries(cfg, [source])[0]

    assert svc.documents.load_view(cfg, source) is None
    assert row.has_text is False
    assert row.ocr is StageState.NONE
    assert row.correction is StageState.NONE
    assert row.evaluation is StageState.NONE


def test_views_without_a_stored_result_cost_no_privacy_fingerprint(tmp_path: Path) -> None:
    """
    Given  a document that has recognised text but no proofreading or review
    When   its view is loaded
    Then   the privacy fingerprint is never computed, because nothing is there to compare
    """

    source = tmp_path / "note.txt"
    source.write_text("hello")
    cfg = make_config(tmp_path)
    repo = StateRepository(tmp_path / "state")
    recon = CacheReconciliationService(
        facts=make_key_facts(),
        state_repo=repo,
        artifact_store=PreviewImageStore(tmp_path / "art"),
        config=cfg,
        stem=document_stem,
    )
    ctx = recon.prepare(source, source_hash=compute_file_hash(source))
    recon.record_ocr(
        source, ctx, reading="hello", preview_img="", source_image="", text_format="plain"
    )
    svc = _make_svc(result_cache=FakeResultCache(repo))

    with patch(
        "teachers_teammate.application.documents._queries.privacy_key", side_effect=AssertionError
    ):
        assert svc.documents.load_view(cfg, source) is not None
        assert svc.documents.queue_entries(cfg, [source])


def test_check_document_answers_for_a_stored_document_and_none_without_one(
    tmp_path: Path,
) -> None:
    """
    Given  a service over a state store holding one recognized document
    When   check_document() is asked for that file and for a file without state
    Then   the first gives the Check tab's data and the second gives None
    """

    source = tmp_path / "note.txt"
    source.write_text("hello")
    cfg = make_config(tmp_path)
    repo = StateRepository(tmp_path / "state")
    recon = CacheReconciliationService(
        facts=make_key_facts(),
        state_repo=repo,
        artifact_store=PreviewImageStore(tmp_path / "art"),
        config=cfg,
        stem=document_stem,
    )
    ctx = recon.prepare(source, source_hash=compute_file_hash(source))
    recon.record_ocr(
        source, ctx, reading="hello", preview_img="", source_image="", text_format="plain"
    )
    svc = _make_svc(result_cache=FakeResultCache(repo))

    doc = svc.documents.check_document(cfg, source)

    assert doc is not None
    assert doc.source_id == str(source.resolve())
    assert doc.transcription == "hello"
    assert doc.has_proofreading is False
    assert svc.documents.check_document(cfg, tmp_path / "other.txt") is None


@pytest.mark.parametrize(("scan_marks", "served"), [(True, 1), (False, 0)])
@pytest.mark.criterion("Show_Where_A_Sentence_Was_Read_Can_Be_Switched_Off")
def test_check_document_serves_the_places_only_with_scan_marks_on(
    tmp_path: Path, scan_marks: bool, served: int
) -> None:
    """
    Given  a stored reading with the place of its one line
    When   check_document() is asked with the scan's marks switched on or off
    Then   the places are served when they are on, and none when they are off
    """
    from teachers_teammate.domain.page_layout import ScanBox  # noqa: PLC0415

    source = tmp_path / "note.png"
    source.write_text("not an image")
    cfg = make_config(tmp_path, scan_marks=scan_marks)
    repo = StateRepository(tmp_path / "state")
    recon = CacheReconciliationService(
        facts=make_key_facts(),
        state_repo=repo,
        artifact_store=PreviewImageStore(tmp_path / "art"),
        config=cfg,
        stem=document_stem,
    )
    place = ScanBox(page=0, start=0, end=5, confidence=0.9, boxes=())
    recon.record_ocr(
        source,
        recon.prepare(source, source_hash=compute_file_hash(source)),
        reading="hello",
        preview_img="",
        source_image="",
        layout=(place,),
        text_format="plain",
    )
    svc = _make_svc(result_cache=FakeResultCache(repo))

    doc = svc.documents.check_document(cfg, source)

    assert doc is not None
    assert len(doc.scan_boxes) == served


# ── The live settings a view is reconciled against ────────────────────────


def test_expected_cache_keys_never_probe_this_computer(tmp_path: Path, monkeypatch) -> None:
    """
    Given  a service that has not probed this computer, and a local Ollama with "auto" hardware
    When   the GUI asks for the context windows and the reconciled views
    Then   no graphics tool is run (that would freeze the window), and the base windows are used
    """
    from teachers_teammate.domain.context_budget import BASE_NUM_CTX  # noqa: PLC0415

    probe = FakeHardwareProbe(cards=[GpuInfo("nvidia", "RTX 4060", 8188)])
    svc = _make_svc(hardware=probe)
    cfg = _ollama_config(tmp_path, ocr_engine="ppocr", hardware_profile="auto")

    windows = svc.recommendations.windows_for(cfg)
    svc.documents.queue_entries(cfg, [])

    assert probe.asked == []
    assert (windows.proofreading, windows.evaluation) == (BASE_NUM_CTX, BASE_NUM_CTX)
    assert (
        svc.recommendations.cached_hardware_profile(HardwareProfileSetting.AUTO, cfg.ollama_url)
        is None
    )


@pytest.mark.criterion("Privacy_Preview_Diff_Uses_A_Runs_Settings")
def test_describe_sent_texts_shows_the_cached_text_that_a_run_sends(tmp_path: Path) -> None:
    """
    Given  a run that anonymized a file's text through the shared cache
    When   describe_sent_texts() is asked what that file's proofreading receives
    Then   it reports the same anonymized text, with one spaCy pass in total
    """
    anonymizer = MagicMock(spec=NameHider)
    anonymizer.anonymize.return_value = ("[PERSON_1] wrote", {"[PERSON_1]": "Anna"})
    svc, source = _svc_with_document(tmp_path, reading="Anna wrote")
    config = with_settings(
        make_config(tmp_path),
        correction_enabled=True,
        anonymization_enabled=True,
    )

    with patch(
        "teachers_teammate.infrastructure.anonymizer.SpacyAnonymizer", return_value=anonymizer
    ):
        from_run, _ = svc.anonymization.anonymizer_for(config)
        from_run.anonymize("Anna wrote")
        view = svc.documents.load_view(config, source)
        assert view is not None
        report = svc.documents.describe_sent_texts(config, view)

    sent = [section for section in report.sections if section.stage.stage == "correction"]
    assert sent, "a correction step that hides names is part of the report"
    assert sent[0].text == "[PERSON_1] wrote"
    assert sent[0].placeholders == ("[PERSON_1]",)
    anonymizer.anonymize.assert_called_once_with("Anna wrote")


def test_describe_sent_texts_without_anonymization_sends_names_as_written(
    tmp_path: Path,
) -> None:
    """
    Given  a run with personal-info removal switched off
    When   describe_sent_texts() is asked what is sent
    Then   the text is the extracted text, and no spaCy model is loaded
    """
    svc, source = _svc_with_document(tmp_path, reading="Anna wrote")
    config = with_settings(
        make_config(tmp_path), correction_enabled=True, anonymization_enabled=False
    )

    with patch("teachers_teammate.infrastructure.anonymizer.SpacyAnonymizer") as ctor:
        view = svc.documents.load_view(config, source)
        assert view is not None
        report = svc.documents.describe_sent_texts(config, view)

    ctor.assert_not_called()
    sent = [section for section in report.sections if section.stage.stage == "correction"]
    assert sent and sent[0].text == "Anna wrote"
    assert sent[0].names_hidden is False


def test_describe_sent_texts_carries_the_prompts_the_steps_send(tmp_path: Path) -> None:
    """
    Given  a proofreading step with the fixed prompts of the exchange
    When   describe_sent_texts() builds the report
    Then   the section carries every step the exchange sends, with its own prompt
    """
    svc, source = _svc_with_document(tmp_path, reading="Anna schrieb das.")
    config = with_settings(make_config(tmp_path, language="German"), correction_enabled=True)

    view = svc.documents.load_view(config, source)
    assert view is not None
    report = svc.documents.describe_sent_texts(config, view)

    sent = next(s for s in report.sections if s.stage.stage == "correction")
    assert sent.instructions == tuple(proofreading_prompts(config))


def test_describe_sent_texts_carries_the_notes_for_the_ai(tmp_path: Path) -> None:
    """
    Given  a proofreading step with the teacher's notes
    When   describe_sent_texts() builds the report
    Then   the languages, the level and the notes travel with the section, apart from the prompts
    """
    svc, source = _svc_with_document(tmp_path, reading="Anna wrote this.")
    config = with_settings(
        make_config(tmp_path),
        correction_enabled=True,
        correction_level="B1",
        language="German",
        correction_notes="Year 9, second foreign language.",
    )

    view = svc.documents.load_view(config, source)
    assert view is not None
    report = svc.documents.describe_sent_texts(config, view)

    sent = next(s for s in report.sections if s.stage.stage == "correction")
    assert sent.notes.startswith("Text language: German\n")
    assert "CEFR level of the student: B1" in sent.notes
    assert sent.notes.endswith("Year 9, second foreign language.")
    assert all("Year 9" not in prompt for _step, prompt in sent.instructions)


@pytest.mark.criterion("Keep_Worked_On_Corrections_Run_Asks_Once")
def test_worked_on_documents_lists_a_stale_proofreading_the_teacher_worked_on(
    tmp_path: Path,
) -> None:
    """
    Given  a proofread document whose corrections the teacher changed, and one they only
           looked at
    When   the documents of a run with other proofreading settings are looked at
    Then   the changed one is stale-but-kept and unanswered, and the other is not listed
    """
    _made, repo, [worked, looked] = _proofread(tmp_path, "worked.txt", "looked.txt")
    _change_work(
        worked,
        lambda work: edit(
            _texts_of(repo, worked, work), "corrected by the teacher"
        ).work_or_raise(),
    )
    _change_work(
        looked,
        lambda work: look_at(_texts_of(repo, looked, work), ["edit:1"]).work_or_raise(),
    )
    other = make_config(tmp_path, correction_enabled=True, correction_model="qwen3.5:4b")
    svc = _make_svc(result_cache=FakeResultCache(repo))

    result = svc.documents.worked_on_documents(other, [worked, looked], run_proofreads=True)

    assert result.kept_stale == (worked,)
    assert result.unanswered == (worked,)
    assert result.unbound == ()
    assert result.transcribed == ()
    assert result.empty is False


def test_worked_on_documents_asks_nothing_about_a_proofreading_a_run_does_not_replace(
    tmp_path: Path,
) -> None:
    """
    Given  a proofread document whose corrections the teacher changed
    When   the documents of a run that does not proofread are looked at, with other settings
    Then   nothing is stale-but-kept or unanswered: the run replaces no proofreading
    """
    _made, repo, [worked] = _proofread(tmp_path, "worked.txt")
    _change_work(
        worked,
        lambda work: edit(
            _texts_of(repo, worked, work), "corrected by the teacher"
        ).work_or_raise(),
    )
    other = make_config(tmp_path, correction_enabled=False, correction_model="qwen3.5:4b")
    svc = _make_svc(result_cache=FakeResultCache(repo))

    result = svc.documents.worked_on_documents(other, [worked], run_proofreads=False)

    assert result.kept_stale == ()
    assert result.unanswered == ()


@pytest.mark.criterion("Keep_Worked_On_Corrections_Run_Asks_Once")
def test_worked_on_documents_does_not_ask_again_after_keep_my_changes(tmp_path: Path) -> None:
    """
    Given  a document whose corrections the teacher changed and then kept over these settings
    When   the documents of a run with the same settings are looked at
    Then   it is still stale-but-kept, but no longer unanswered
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
    expected = correction_key(other, svc.recommendations.windows_for(other), make_key_facts())

    _change_work(
        worked,
        lambda work: keep(_texts_of(repo, worked, work), expected).work_or_raise(),
    )
    result = svc.documents.worked_on_documents(other, [worked], run_proofreads=True)

    assert result.kept_stale == (worked,)
    assert result.unanswered == ()


def test_worked_on_documents_names_corrections_that_belong_to_no_stored_answer(
    tmp_path: Path,
) -> None:
    """
    Given  a document whose corrections the teacher changed, and then the results cache is
           emptied
    When   the documents of a run that proofreads are looked at
    Then   the corrections are named as belonging to no stored answer — and not at all when
           the run does not proofread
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

    proofreading = svc.documents.worked_on_documents(made, [worked], run_proofreads=True)
    reading_only = svc.documents.worked_on_documents(made, [worked], run_proofreads=False)

    assert proofreading.unbound == (worked,)
    assert proofreading.kept_stale == ()
    assert reading_only.unbound == ()


@pytest.mark.criterion("Keep_Worked_On_Corrections_Run_Asks_Once")
def test_worked_on_documents_names_a_transcription_the_teacher_fixed(tmp_path: Path) -> None:
    """
    Given  a document whose transcription the teacher fixed
    When   the documents of a run are looked at
    Then   it is named as one whose reading a re-read would replace
    """
    made, repo, [source] = _proofread(tmp_path, "essay.txt")
    _change_work(
        source,
        lambda work: fix_reading(
            _texts_of(repo, source, work), text_of("the essay", "plain")
        ).texts.work_or_raise(),
    )
    svc = _make_svc(result_cache=FakeResultCache(repo))

    result = svc.documents.worked_on_documents(made, [source], run_proofreads=True)

    assert result.transcribed == (source,)


def test_worked_on_documents_is_empty_without_work(tmp_path: Path) -> None:
    """
    Given  a proofread document the teacher did nothing to
    When   the documents of a run are looked at
    Then   nothing is listed and the result says so
    """
    made, repo, [source] = _proofread(tmp_path, "essay.txt")
    svc = _make_svc(result_cache=FakeResultCache(repo))

    result = svc.documents.worked_on_documents(made, [source], run_proofreads=True)

    assert result.empty is True


def test_a_reading_made_with_other_settings_is_not_a_recognised_file(tmp_path: Path) -> None:
    """
    Given  a scan read with one image preparation and a transcription the teacher did not touch
    When   the files whose stored text a run would use are asked for, with the same settings
           and with another image preparation
    Then   the scan counts with the same settings and does not with the other, because the run
           would read it again
    """
    source = tmp_path / "scan.png"
    source.write_bytes(b"page")
    made = make_config(tmp_path, preprocess_method="none")
    now = make_config(tmp_path, preprocess_method="auto")

    repo = StateRepository(tmp_path / "state")
    recon = CacheReconciliationService(
        facts=make_key_facts(),
        state_repo=repo,
        artifact_store=PreviewImageStore(tmp_path / "art"),
        config=made,
        stem=document_stem,
    )
    ctx = recon.prepare(source, source_hash=compute_file_hash(source))
    recon.record_ocr(
        source, ctx, reading="page text", preview_img="", source_image="", text_format="plain"
    )
    svc = _make_svc(result_cache=FakeResultCache(repo))

    assert svc.documents.recognised_files(made, [source]) == {source}
    assert svc.documents.recognised_files(now, [source]) == set()


@pytest.mark.criterion("Privacy_Preview_Diff_Asks_No_Service")
def test_describe_sent_texts_asks_no_service_for_an_online_run(tmp_path: Path) -> None:
    """
    Given  proofreading and content review at an online service, with names removed
    When   the preview of what would be sent is built for a read document
    Then   no model of that service is ever built: the text is hidden on this computer
    """
    anonymizer = MagicMock()
    anonymizer.anonymize.return_value = ("[PERSON_1] wrote", {"[PERSON_1]": "Anna"})
    svc, source = _svc_with_document(tmp_path, reading="Anna wrote")
    config = with_settings(
        make_config(tmp_path),
        correction_enabled=True,
        correction_provider="openai",
        evaluation_enabled=True,
        evaluate_provider="openai",
        anonymization_enabled=True,
    )
    openai = MagicMock(spec=["ChatOpenAI"])

    with (
        patch.dict(sys.modules, {"langchain_openai": openai}),
        patch(
            "teachers_teammate.infrastructure.anonymizer.SpacyAnonymizer", return_value=anonymizer
        ),
    ):
        view = svc.documents.load_view(config, source)
        assert view is not None
        report = svc.documents.describe_sent_texts(config, view)

    assert report.sections
    assert report.has_preview
    assert openai.mock_calls == []
