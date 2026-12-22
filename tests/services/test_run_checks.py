"""Unit tests for the checks a run passes: the output folder, the recognition rule, the
server, the models, the stages and the memory."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from unittest.mock import patch
import pytest
from teachers_teammate.domain.setting_values import PreprocessMethod
from teachers_teammate.application.run import RunChecks, RunPreflight
from teachers_teammate.domain.name_models import NAME_MODELS
from teachers_teammate.domain.output_files import FolderProblem
from teachers_teammate.domain.requirements import IssueKind, RequirementIssue
from teachers_teammate.domain.document_texts import document_texts, fix_reading
from teachers_teammate.domain.text import text_of
from teachers_teammate.infrastructure.model_files import ModelStore
from teachers_teammate.messages import check_cannot_connect, detail
from teachers_teammate.run_rules import ollama_models
from teachers_teammate.texts.issues import issue_text
from tests.conftest import fake_reader_store, make_config, with_settings
from tests.fakes.fake_addon_packages import FakeAddonPackages
from tests.fakes.fake_hardware_probe import FakeHardwareProbe
from tests.fakes.fake_input_reader import FakeInputReader
from tests.fakes.fake_ollama_program import FakeOllamaProgram
from tests.fakes.fake_result_cache import FakeResultCache
from ._service_helpers import (
    _change_work,
    _computer,
    _input_reader_of,
    _texts_of,
    _make_svc,
    _ollama_config,
    _proofread,
    _reader_service,
    _server_answers,
    _serving,
    reader_models_in_place,
)

_URL = "http://127.0.0.1:11434"


@pytest.fixture(autouse=True)
def _reader_models_in_place(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Give every service of this file a store that holds the built-in reader's models."""
    reader_models_in_place(tmp_path, monkeypatch)


# ── What a run needs before it starts ─────────────────────────────────────


def test_preflight_reports_a_reader_whose_model_files_are_missing(tmp_path: Path) -> None:
    """
    Given  a run with the built-in reader, no model files and a file that has to be read
    When   the run preflight is computed
    Then   the blocker says the reader is missing, so the run cannot start
    """
    svc = _reader_service(tmp_path)
    config = make_config(tmp_path / "r", ocr_engine="ppocr")
    scan = config.input_dir / "scan.png"
    scan.write_bytes(b"x")

    result = svc.run_checks.check_run_preflight(config, files=[scan])

    blocker = result.blocker
    assert blocker is not None
    assert blocker[1].kind is IssueKind.READER_MODEL_MISSING


def test_a_missing_reader_does_not_stop_other_engines_or_a_run_without_recognition(
    tmp_path: Path,
) -> None:
    """
    Given  no reader model files, a run with Ollama as the reading engine and one with
           recognition switched off, each over a scan
    When   the run preflight is computed
    Then   neither is blocked because the reader's model files are missing
    """
    svc = _reader_service(tmp_path, ollama=_server_answers(["qwen3-vl:8b"]))
    ollama = _ollama_config(tmp_path / "o", correction_enabled=False)
    off = make_config(
        tmp_path / "s", ocr_engine="ppocr", recognition_enabled=False, correction_enabled=False
    )
    (ollama.input_dir / "scan.png").write_bytes(b"x")
    (off.input_dir / "scan.png").write_bytes(b"x")

    with_ollama = svc.run_checks.check_run_preflight(ollama, files=[ollama.input_dir / "scan.png"])
    without_recognition = svc.run_checks.check_run_preflight(
        off, files=[off.input_dir / "scan.png"]
    )

    assert with_ollama.blocked is False
    kinds = [blocker[1].kind for blocker in (without_recognition.blocker,) if blocker]
    assert IssueKind.READER_MODEL_MISSING not in kinds


def test_a_run_over_files_that_were_read_before_needs_no_reader(tmp_path: Path) -> None:
    """
    Given  no reader model files and a scan whose recognised text an earlier run stored
    When   the run preflight is computed over that scan
    Then   nothing blocks it: no page is read again
    """
    svc = _reader_service(tmp_path)
    config = make_config(tmp_path / "r", ocr_engine="ppocr")
    scan = config.input_dir / "scan.png"
    scan.write_bytes(b"x")

    with patch.object(svc.documents, "recognised_files", return_value={scan}):
        result = svc.run_checks.check_run_preflight(config, files=[scan])

    assert result.blocked is False


def test_a_run_over_text_files_needs_no_reader(tmp_path: Path) -> None:
    """
    Given  the built-in reader without model files and an input folder with only a text file
    When   the run preflight is computed for the text file, and again once a scan is in
    Then   the text file needs no page reading, so nothing blocks; the scan does
    """
    svc = _reader_service(tmp_path)
    config = make_config(tmp_path / "r", ocr_engine="ppocr")
    text = config.input_dir / "essay.txt"
    text.write_text("Hello", encoding="utf-8")
    scan = config.input_dir / "scan.png"
    scan.write_bytes(b"x")

    assert svc.run_checks.check_run_preflight(config, files=[text]).blocked is False
    assert svc.run_checks.check_run_preflight(config, files=[text, scan]).blocker is not None


def test_the_ocr_stage_reports_a_missing_reader(tmp_path: Path) -> None:
    """
    Given  the built-in reader chosen, once without and once with its model files
    When   the requirements of the "ocr" stage are checked
    Then   a READER_MODEL_MISSING issue is reported without them and none with them
    """
    cfg = make_config(tmp_path, ocr_engine="ppocr")

    issues = _make_svc(
        model_store=fake_reader_store(tmp_path / "a", installed=False)
    ).run_checks.check_stage_requirements(cfg, "ocr")
    present = _make_svc(
        model_store=fake_reader_store(tmp_path / "b")
    ).run_checks.check_stage_requirements(cfg, "ocr")

    assert [i.kind for i in issues] == [IssueKind.READER_MODEL_MISSING]
    assert present == []


def test_a_missing_reader_blocks_the_preflight_in_the_ocr_stage(tmp_path: Path) -> None:
    """
    Given  the built-in reader chosen with its model files missing
    When   the run preflight is computed
    Then   the run is blocked in stage "ocr", before the other steps are looked at
    """
    cfg = make_config(tmp_path, ocr_engine="ppocr", correction_enabled=False)
    svc = _make_svc(model_store=fake_reader_store(tmp_path, installed=False))

    result = svc.run_checks.check_run_preflight(cfg)

    assert result.blocked is True
    assert result.blocker is not None
    assert result.blocker[0] == "ocr"
    assert result.blocker[1].kind is IssueKind.READER_MODEL_MISSING


def test_a_run_that_reads_no_page_is_not_blocked_by_a_missing_reader(tmp_path: Path) -> None:
    """
    Given  the reader chosen with its model files missing, and a run over text files only
    When   the preflight runs with recognition=False
    Then   the run is not blocked, while the same preflight with recognition blocks it
    """
    svc = _make_svc(model_store=fake_reader_store(tmp_path, installed=False))
    cfg = make_config(tmp_path, ocr_engine="ppocr", correction_enabled=False)

    reads_nothing = svc.run_checks.check_run_preflight(cfg, recognition=False)
    reads_pages = svc.run_checks.check_run_preflight(cfg)

    assert reads_nothing.blocked is False
    assert reads_pages.blocker is not None
    assert reads_pages.blocker[1].kind is IssueKind.READER_MODEL_MISSING


@pytest.mark.criterion("TXT_Ingestion_Without_OCR_Recognition_Off_Still_Runs_Existing_Text")
def test_a_scan_read_before_is_usable_with_recognition_off(tmp_path: Path) -> None:
    """
    Given  recognition switched off and a scan whose recognised text an earlier run stored
    When   the run preflight is computed over that scan
    Then   the run is not "nothing to read", and the scan is not left out
    """
    svc = _make_svc()
    config = make_config(tmp_path, ocr_engine="ppocr", recognition_enabled=False)
    scan = config.input_dir / "scan.png"
    scan.write_bytes(b"x")

    with patch.object(svc.documents, "recognised_files", return_value={scan}):
        result = svc.run_checks.check_run_preflight(config, files=[scan])

    assert result.nothing_to_read is False
    assert result.skipped == ()


_ALL_MODELS = ["qwen3-vl:8b", "qwen3.5:9b", "gemma4:12b", "my-own:latest"]


def _memory_shortfall_of(svc, config):
    """Return the memory shortfall the run preflight reports."""
    return svc.run_checks.check_run_preflight(config).memory_shortfall


def test_a_run_is_refused_when_the_model_would_have_to_swap(tmp_path: Path, monkeypatch) -> None:
    """
    Given  a computer without a graphics card and 6 GB of free memory, and qwen3.5:9b (7.2 GB)
    When   the memory before a run is checked
    Then   the shortfall names the model, what it needs and what is free, so the run would swap
    """
    probe = FakeHardwareProbe(free_gb=6.0)
    svc = _make_svc(hardware=probe, ollama=_server_answers(_ALL_MODELS))
    cfg = _ollama_config(tmp_path, ocr_engine="ppocr")
    _computer(svc, monkeypatch, profile="cpu")

    shortfall = _memory_shortfall_of(svc, cfg)

    assert shortfall is not None
    assert shortfall.model == "qwen3.5:9b"
    assert (round(shortfall.needed_gb), round(shortfall.free_gb)) == (7, 6)


def test_a_run_is_allowed_when_enough_memory_is_free(tmp_path: Path, monkeypatch) -> None:
    """
    Given  the same model and 12 GB of free memory (7.2 + the 2 GB margin fit)
    When   the memory before a run is checked
    Then   there is no shortfall
    """
    probe = FakeHardwareProbe(free_gb=12.0)
    svc = _make_svc(hardware=probe, ollama=_server_answers(_ALL_MODELS))
    cfg = _ollama_config(tmp_path, ocr_engine="ppocr")
    _computer(svc, monkeypatch, profile="cpu")

    assert _memory_shortfall_of(svc, cfg) is None


def test_only_what_does_not_fit_the_card_has_to_fit_the_free_memory(
    tmp_path: Path, monkeypatch
) -> None:
    """
    Given  gemma4:12b (9.5 GB) on an 8 GB card (6.8 GB usable): 2.7 GB run on the processor
    When   4 GB and 6 GB of memory are free
    Then   4 GB is not enough (2.7 + 2 margin), 6 GB is
    """
    probe = FakeHardwareProbe(free_gb=4.0)
    svc = _make_svc(hardware=probe, ollama=_server_answers(_ALL_MODELS))
    cfg = _ollama_config(tmp_path, ocr_engine="ppocr", correction_model="gemma4:12b")

    _computer(svc, monkeypatch, profile="8gb", card_gb=8.0 * 0.85)
    shortfall = _memory_shortfall_of(svc, cfg)
    assert shortfall is not None and shortfall.model == "gemma4:12b"
    probe.free_gb = 6.0
    assert _memory_shortfall_of(svc, cfg) is None


def test_apple_silicon_needs_the_whole_model_from_the_shared_memory(
    tmp_path: Path, monkeypatch
) -> None:
    """
    Given  Apple Silicon (the graphics share is carved out of the same memory), 6 GB free
    When   a 7.2 GB model is checked
    Then   all of it counts against the free memory, so it does not fit
    """
    from teachers_teammate.domain.hardware_profile import DetectionReason  # noqa: PLC0415

    probe = FakeHardwareProbe(apple_gb=16.0, free_gb=6.0)
    svc = _make_svc(hardware=probe, ollama=_server_answers(_ALL_MODELS))
    cfg = _ollama_config(tmp_path, ocr_engine="ppocr")
    _computer(
        svc,
        monkeypatch,
        profile="8gb",
        card_gb=16.0,
        reason=DetectionReason.APPLE_UNIFIED_MEMORY,
    )

    shortfall = _memory_shortfall_of(svc, cfg)
    assert shortfall is not None and shortfall.model == "qwen3.5:9b"


def test_the_memory_check_leaves_other_cases_alone(tmp_path: Path, monkeypatch) -> None:
    """
    Given  a model that is not in the catalog, an Ollama on another computer, and a run
           without Ollama
    When   the memory is checked with almost nothing free
    Then   none of them is refused: the size is unknown, the memory is another computer's, or
           no model is loaded
    """
    svc = _make_svc(hardware=FakeHardwareProbe(free_gb=0.5), ollama=_server_answers(_ALL_MODELS))
    _computer(svc, monkeypatch, profile="cpu")

    unknown = _ollama_config(tmp_path, ocr_engine="ppocr", correction_model="my-own:latest")
    remote = _ollama_config(tmp_path, ocr_engine="ppocr", ollama_url="http://gpu-box.lan:11434")
    no_ollama = _ollama_config(tmp_path, ocr_engine="ppocr", correction_enabled=False)

    assert _memory_shortfall_of(svc, unknown) is None
    assert _memory_shortfall_of(svc, remote) is None
    assert _memory_shortfall_of(svc, no_ollama) is None


def test_the_preflight_says_when_another_model_is_in_the_way(tmp_path: Path, monkeypatch) -> None:
    """
    Given  a local Ollama that holds another model while the run's model is not in memory
    When   the run is checked
    Then   the preflight carries a note naming both, so the teacher knows why the first file
           waits — and nothing when the run's own model is there, or the server is another
           computer's
    """
    from teachers_teammate.domain.system_facts import LoadedModel  # noqa: PLC0415
    from teachers_teammate.domain.ollama_discovery import WaitKind  # noqa: PLC0415
    from teachers_teammate.domain.system_facts import ServerActivity  # noqa: PLC0415

    svc = _make_svc()
    cfg = _ollama_config(tmp_path, ocr_engine="ppocr")
    other = LoadedModel("ministral-3:8b", 1, 1)
    monkeypatch.setattr(
        svc.ollama,
        "activity",
        lambda _url, _model="": ServerActivity(loaded=(other,), busy=("ministral-3:8b",)),
    )

    detail = svc.run_checks._ollama_wait(cfg)

    assert detail.kind is WaitKind.QUEUED
    assert (detail.model, detail.other) == ("qwen3.5:9b", "ministral-3:8b")

    mine = LoadedModel("qwen3.5:9b", 1, 1)
    monkeypatch.setattr(
        svc.ollama, "activity", lambda _url, _model="": ServerActivity(loaded=(mine,))
    )
    assert not svc.run_checks._ollama_wait(cfg)

    remote = _ollama_config(tmp_path, ocr_engine="ppocr", ollama_url="http://gpu-box.lan:11434")
    assert not svc.run_checks._ollama_wait(remote)


def test_preflight_reports_missing_memory_as_a_warning_the_user_may_accept(
    tmp_path: Path, monkeypatch
) -> None:
    """
    Given  all models downloaded but too little free memory
    When   the run preflight is computed
    Then   nothing blocks the run, but the result carries the shortfall for the user's answer
    """
    svc = _make_svc(hardware=FakeHardwareProbe(free_gb=6.0), ollama=_server_answers(_ALL_MODELS))
    cfg = _ollama_config(tmp_path)
    _computer(svc, monkeypatch, profile="cpu")

    result = svc.run_checks.check_run_preflight(cfg)
    assert result.blocked is False
    shortfall = result.memory_shortfall
    assert shortfall is not None
    # The reading model comes first in the run's model list, so it is the one reported.
    assert shortfall.model == "qwen3-vl:8b"
    assert shortfall.needed_gb > shortfall.free_gb == 6.0


def test_a_stage_issue_wins_over_the_memory_shortfall(tmp_path: Path, monkeypatch) -> None:
    """
    Given  a computer with too little free memory and a proofreading provider package that is
           not installed
    When   the run preflight is computed
    Then   the stage issue is reported (and blocks the run); the memory is not looked at all,
           so a "Run anyway" could not start a run whose stages were never checked
    """
    svc = _make_svc(hardware=FakeHardwareProbe(free_gb=6.0), ollama=_server_answers(_ALL_MODELS))
    cfg = _ollama_config(tmp_path, correction_provider="mistral")
    _computer(svc, monkeypatch, profile="cpu")
    monkeypatch.setattr(
        svc.providers, "missing_provider_package", lambda _provider: "langchain-mistralai"
    )

    result = svc.run_checks.check_run_preflight(cfg)
    assert result.blocked is True
    assert result.stage == "correction"
    assert result.memory_shortfall is None


@pytest.mark.rule("Text_Recognition_Is_Local")
def test_preflight_blocks_ollama_cloud_ocr_model_without_contacting_the_server(
    tmp_path: Path,
) -> None:
    """
    Given  an OCR model that runs on Ollama's servers
    When   the run preflight is computed
    Then   the run is refused first, with the reason, and Ollama is never asked
    """
    server = _server_answers([])
    svc = _make_svc(inputs=_input_reader_of("page.png"), ollama=server)
    cfg = _ollama_config(tmp_path, ocr_model="qwen3-vl:235b-cloud")

    result = svc.run_checks.check_run_preflight(cfg)
    assert server.calls == 0
    assert result.blocked is True
    assert "Ollama's servers" in result.ocr_not_allowed


@pytest.mark.rule("Text_Recognition_Is_Local")
def test_preflight_blocks_online_ocr_engine(tmp_path: Path) -> None:
    """
    Given  a config whose OCR engine is an online vision model
    When   the run preflight is computed
    Then   the run is refused because pages cannot be anonymised before they are read
    """
    cfg = make_config(tmp_path, ocr_engine="langchain")

    result = _make_svc(inputs=_input_reader_of("page.png")).run_checks.check_run_preflight(cfg)

    assert result.blocked is True
    assert "whole page" in result.ocr_not_allowed


@pytest.mark.rule("Text_Recognition_Is_Local")
def test_preflight_refuses_cloud_ocr_settings_whatever_the_files(tmp_path: Path) -> None:
    """
    Given  OCR settings that would send pages to Ollama's servers and a folder of .txt files
    When   the run preflight is computed
    Then   OCR is still refused: the rule belongs to the settings, not to which files are run
    """
    svc = _make_svc(inputs=_input_reader_of("a.txt", "b.TXT"))
    cfg = _ollama_config(tmp_path, ocr_model="qwen3-vl:235b-cloud", correction_enabled=False)

    result = svc.run_checks.check_run_preflight(cfg)

    assert "Ollama's servers" in result.ocr_not_allowed


def test_preflight_allows_a_local_ocr_model(tmp_path: Path) -> None:
    """
    Given  OCR settings with a model downloaded to Ollama
    When   the run preflight is computed
    Then   nothing about text recognition is refused
    """
    cfg = _ollama_config(tmp_path, ocr_model="qwen3-vl:8b")

    result = _make_svc(
        ollama=_server_answers(["qwen3-vl:8b", "qwen3.5:9b"])
    ).run_checks.check_run_preflight(cfg)
    assert result.ocr_not_allowed == ""


def test_preflight_reports_unreachable_ollama(tmp_path: Path) -> None:
    """
    Given  a config that needs Ollama and a server that cannot be reached
    When   the run preflight is computed
    Then   it carries the connection message and nothing else
    """
    server = _server_answers([], check_cannot_connect(_URL))
    svc = _make_svc(ollama=server)
    cfg = _ollama_config(tmp_path)

    result = svc.run_checks.check_run_preflight(cfg)
    assert server.calls == 1  # one timeout, not one per question
    assert result.blocked is True
    assert result.ollama_unreachable == check_cannot_connect(_URL)
    assert result.missing_models == ()


def test_a_local_address_without_a_program_says_ollama_was_not_found(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Given  a local Ollama address that does not answer and no Ollama program on the computer
    When   the run preflight is computed
    Then   the blocker says Ollama wasn't found, so the fix offers the download page
    """
    server = _server_answers([], check_cannot_connect(_URL))
    svc = _make_svc(ollama=server, program=FakeOllamaProgram(found=False))
    cfg = _ollama_config(tmp_path)

    result = svc.run_checks.check_run_preflight(cfg)

    blocker = result.blocker
    assert blocker is not None
    assert blocker[1].kind is IssueKind.OLLAMA_NOT_FOUND
    assert blocker[1].startable is False


@pytest.mark.parametrize(("platform", "startable"), [("win32", True), ("linux", False)])
def test_a_local_address_with_a_program_says_ollama_is_not_running(
    tmp_path: Path, platform: str, startable: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Given  a local Ollama address that does not answer, but the program is installed
    When   the run preflight is computed
    Then   the blocker says Ollama isn't running, and only Windows and macOS offer to start it
    """
    server = _server_answers([], check_cannot_connect(_URL))
    program = FakeOllamaProgram(found=True, startable=startable)
    svc = _make_svc(ollama=server, program=program)
    cfg = _ollama_config(tmp_path)

    result = svc.run_checks.check_run_preflight(cfg)

    blocker = result.blocker
    assert blocker is not None
    assert blocker[1].kind is IssueKind.OLLAMA_NOT_RUNNING
    assert blocker[1].startable is startable


def test_an_address_on_another_computer_is_only_unreachable(tmp_path: Path) -> None:
    """
    Given  an Ollama address on another computer that does not answer
    When   the run preflight is computed
    Then   the blocker stays "unreachable": nothing can be installed or started here
    """
    server = _server_answers([], check_cannot_connect(_URL))
    svc = _make_svc(ollama=server)
    cfg = _ollama_config(tmp_path, ollama_url="http://192.168.1.20:11434")

    result = svc.run_checks.check_run_preflight(cfg)

    blocker = result.blocker
    assert blocker is not None
    assert blocker[1].kind is IssueKind.OLLAMA_UNREACHABLE


def test_preflight_lists_missing_models(tmp_path: Path) -> None:
    """
    Given  a reachable server that only has the reading model downloaded
    When   the run preflight is computed
    Then   the proofreading model is reported as missing
    """
    svc = _make_svc(ollama=_server_answers(["qwen3-vl:8b"]))
    cfg = _ollama_config(tmp_path)

    result = svc.run_checks.check_run_preflight(cfg)
    assert result.missing_models == ("qwen3.5:9b",)
    assert result.ollama_unreachable is None


def test_preflight_connected_server_without_models_reports_all_missing(tmp_path: Path) -> None:
    """
    Given  a reachable Ollama server with no model downloaded at all
    When   the run preflight is computed
    Then   it is not called "unreachable": both configured models are missing
    """
    svc = _make_svc(ollama=_server_answers([]))
    cfg = _ollama_config(tmp_path)

    result = svc.run_checks.check_run_preflight(cfg)
    assert result.ollama_unreachable is None
    assert result.missing_models == ("qwen3-vl:8b", "qwen3.5:9b")


def test_preflight_ok_when_everything_is_available(tmp_path: Path) -> None:
    """
    Given  a reachable server with all configured models downloaded
    When   the run preflight is computed
    Then   the run may start
    """
    svc = _make_svc(ollama=_server_answers(["qwen3-vl:8b", "qwen3.5:9b"]))
    cfg = _ollama_config(tmp_path)

    result = svc.run_checks.check_run_preflight(cfg)
    assert result.blocked is False


def test_preflight_needs_no_ollama_for_other_engines(tmp_path: Path) -> None:
    """
    Given  a config that uses the built-in reader and no Ollama stage
    When   the run preflight is computed
    Then   the Ollama server is never contacted and the run may start
    """
    server = _server_answers([])
    svc = _make_svc(model_store=fake_reader_store(tmp_path), ollama=server)
    cfg = make_config(tmp_path, ocr_engine="ppocr", correction_enabled=False)

    result = svc.run_checks.check_run_preflight(cfg)

    assert server.calls == 0
    assert result.blocked is False


def test_stage_requirements_distinguish_no_models_from_not_running(tmp_path: Path) -> None:
    """
    Given  a server that answers but has no model downloaded
    When   the proofreading requirements are checked
    Then   the issue says no model is downloaded (a download fixes it), not "not running"
    """
    server = _server_answers([])
    svc = _make_svc(ollama=server)
    cfg = _ollama_config(tmp_path)

    issues = svc.run_checks.check_stage_requirements(cfg, "correction")
    assert [issue_text(i) for i in issues] == ["No model is downloaded in Ollama yet."]
    assert issues[0].kind is IssueKind.NO_OLLAMA_MODEL

    server.answer = _serving([], check_cannot_connect(_URL))
    issues = svc.run_checks.check_stage_requirements(cfg, "correction")
    # One more ask, not one per question of the check.
    assert server.calls == 2
    assert [issue_text(i) for i in issues] == [
        "Cannot connect to Ollama at http://127.0.0.1:11434 — is it running? "
        "Use “Start Ollama” to start it."
    ]
    assert issues[0].kind is IssueKind.OLLAMA_UNREACHABLE


def test_preflight_asks_an_installed_models_server_only_once(tmp_path: Path) -> None:
    """
    Given  a reachable server whose model list was fetched by an earlier check
    When   the run preflight and the stage requirements are computed within the cache TTL
    Then   the server is not asked again
    """
    server = _server_answers(["qwen3-vl:8b", "qwen3.5:9b"])
    svc = _make_svc(ollama=server)
    cfg = _ollama_config(tmp_path)

    assert svc.run_checks.check_run_preflight(cfg).blocked is False
    assert svc.run_checks.check_stage_requirements(cfg, "correction") == []
    assert server.calls == 1


def test_unreachable_server_is_asked_again_on_the_next_check(tmp_path: Path) -> None:
    """
    Given  a server that was unreachable at the first preflight
    When   it has been started and the preflight is computed again
    Then   the failure was not cached and the run may start
    """
    server = _server_answers([], check_cannot_connect(_URL))
    svc = _make_svc(ollama=server)
    cfg = _ollama_config(tmp_path)

    assert svc.run_checks.check_run_preflight(cfg).ollama_unreachable
    server.answer = _serving(["qwen3-vl:8b", "qwen3.5:9b"])
    assert svc.run_checks.check_run_preflight(cfg).blocked is False


def test_output_problem_for_text_files_in_input_folder(tmp_path: Path) -> None:
    """
    Given  text output enabled with the output folder inside the input folder
    When   output_problem_for_run() is asked
    Then   the folder is a problem; outside the input folder, or without text files, it is fine
    """
    inputs = tmp_path / "in"
    (inputs / "out").mkdir(parents=True)
    (tmp_path / "out").mkdir()
    problem = RunChecks.output_problem_for_run
    inside = make_config(
        tmp_path, input_dir=inputs, output_dir=inputs / "out", recursive=True, text_enabled=True
    )

    assert problem(inside) is FolderProblem.TEXT_IN_INPUT
    assert problem(with_settings(inside, text_enabled=False, docx_enabled=True)) is None
    assert problem(dataclasses.replace(inside, output_dir=tmp_path / "out")) is None
    assert problem(with_settings(inside, text_enabled=False, text_anonymized_enabled=True))


def test_the_bare_readiness_question_leaves_the_output_folder_out(tmp_path: Path) -> None:
    """
    Given  text output into the input folder, as a window with no folder chosen yet has it
    When   the run preflight is computed with for_run=False
    Then   the output folder is not reported, so the other blockers still are
    """
    cfg = make_config(tmp_path, text_enabled=True, output_dir=tmp_path, input_dir=tmp_path)
    svc = _make_svc()

    result = svc.run_checks.check_run_preflight(cfg, for_run=False)

    assert result.output_problem is None


def test_the_output_folder_blocks_before_a_missing_model(tmp_path: Path) -> None:
    """
    Given  text output into the input folder and a model that is not downloaded
    When   the run preflight is computed
    Then   the output folder is the first blocker: it is the first thing a teacher can fix
    """
    inputs = tmp_path / "in"
    (inputs / "out").mkdir(parents=True)
    cfg = _ollama_config(
        tmp_path,
        input_dir=inputs,
        output_dir=inputs / "out",
        recursive=True,
        text_enabled=True,
    )
    svc = _make_svc(ollama=_server_answers([]))

    result = svc.run_checks.check_run_preflight(cfg)
    blocker = result.blocker
    assert blocker is not None
    assert blocker[1].kind is IssueKind.OUTPUT_IN_INPUT_FOLDER
    assert result.missing_models == ()


def test_preflight_checks_anonymizer_for_anonymized_text_files(tmp_path: Path) -> None:
    """
    Given  anonymized text output enabled (anonymization before proofreading off)
           and no spaCy model installed
    When   check_run_preflight() runs
    Then   the anonymizer requirement is reported
    """
    cfg = make_config(tmp_path, ocr_engine="ppocr", text_anonymized_enabled=True)
    svc = _make_svc()

    with patch.object(svc.anonymization, "list_installed_spacy_models", return_value=[]):
        result = svc.run_checks.check_run_preflight(cfg)

    assert result.stage == "anonymizer"


# ── provider packages and model-list source ───────────────────────────────


def test_stage_requirements_report_a_missing_provider_package_before_asking_the_server(
    tmp_path: Path,
) -> None:
    """
    Given  proofreading with Mistral while langchain_mistralai is not installed
    When   the stage requirements are checked
    Then   one issue says Mistral support is not installed, is of the package kind, and names
           the provider so the app can open the providers tab with it ticked
    """
    svc = _make_svc(addons=FakeAddonPackages(installed=False))
    cfg = with_settings(
        _ollama_config(tmp_path), correction_provider="mistral", correction_model="m"
    )

    issues = svc.run_checks.check_stage_requirements(cfg, "correction")

    assert [(issue_text(i), i.kind, i.provider) for i in issues] == [
        ("Mistral support is not installed yet.", IssueKind.PACKAGE_MISSING, "mistral")
    ]


def test_stage_requirements_report_a_missing_api_key_after_the_package_check(
    tmp_path: Path, monkeypatch
) -> None:
    """
    Given  proofreading with an online provider that needs a key
    When   the stage requirements are checked without the key, then with the package missing
    Then   the first gives a KEY_MISSING issue naming the service, the second only the
           package (installing comes first)
    """
    installed = _make_svc(addons=FakeAddonPackages())
    absent = _make_svc(addons=FakeAddonPackages(installed=False))
    cfg = with_settings(
        _ollama_config(tmp_path), correction_provider="mistral_eu", correction_model="m"
    )
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)

    issues = installed.run_checks.check_stage_requirements(cfg, "correction")
    package_first = absent.run_checks.check_stage_requirements(cfg, "correction")

    assert [(i.kind, i.provider) for i in issues] == [(IssueKind.KEY_MISSING, "mistral_eu")]
    assert "Mistral" in issue_text(issues[0])
    assert [i.kind for i in package_first] == [IssueKind.PACKAGE_MISSING]
    monkeypatch.setenv("MISTRAL_API_KEY", "k")
    keyed = _make_svc(addons=FakeAddonPackages())
    assert keyed.run_checks.check_stage_requirements(cfg, "correction") == []


@pytest.mark.criterion("Runtime_Addon_Installation_Outdated_Add_On_Is_Named")
def test_stage_requirements_ask_for_the_add_on_update_after_an_app_update(
    tmp_path: Path,
) -> None:
    """
    Given  spaCy and langchain-mistralai in an add-on folder that an app update made outdated
    When   removing names and proofreading with Mistral are checked
    Then   both report ADDONS_OUTDATED instead of "not installed"; a stage that needs no
           add-on (reading) is unaffected
    """
    svc = _make_svc(
        model_store=fake_reader_store(tmp_path / "models"),
        addons=FakeAddonPackages(imports=(), outdated=True),
    )
    cfg = with_settings(
        _ollama_config(tmp_path), correction_provider="mistral", correction_model="m"
    )

    correction = svc.run_checks.check_stage_requirements(cfg, "correction")
    anonymizer = svc.run_checks.check_stage_requirements(cfg, "anonymizer")

    assert [i.kind for i in correction] == [IssueKind.ADDONS_OUTDATED]
    assert [i.kind for i in anonymizer] == [IssueKind.ADDONS_OUTDATED]
    assert svc.run_checks.check_stage_requirements(cfg, "ocr") == []


def test_stage_requirements_ask_for_the_install_of_a_failed_add_on_update(
    tmp_path: Path,
) -> None:
    """
    Given  the folder after an add-on update that failed: nothing is outdated any more, and the
           add-on whose reinstall failed was removed
    When   removing names is checked
    Then   it asks for the add-on to be installed (PRIVACY_ADDON_MISSING), which is true, instead
           of offering an update that would leave it against the bundle's packages
    """
    svc = _make_svc(addons=FakeAddonPackages(installed=False))
    cfg = dataclasses.replace(_ollama_config(tmp_path), language="german")

    with patch.object(svc.anonymization, "list_installed_spacy_models", return_value=[]):
        issues = svc.run_checks.check_stage_requirements(cfg, "anonymizer")

    assert [i.kind for i in issues] == [IssueKind.PRIVACY_ADDON_MISSING]


@pytest.mark.criterion("Runtime_Addon_Installation_Restart_Is_Said")
def test_stage_requirements_ask_for_a_restart_while_a_package_waits(tmp_path: Path) -> None:
    """
    Given  spaCy waiting in packages.pending/ after an install that could not replace a file
    When   removing names is checked
    Then   the issue is ADDON_RESTART_NEEDED and says what a restart finishes
    """
    svc = _make_svc(
        model_store=fake_reader_store(tmp_path / "models"),
        addons=FakeAddonPackages(imports=(), restart_needed=True),
    )
    cfg = _ollama_config(tmp_path)

    issues = svc.run_checks.check_stage_requirements(cfg, "anonymizer")

    assert [i.kind for i in issues] == [IssueKind.ADDON_RESTART_NEEDED]
    assert issue_text(issues[0]) == "Restart the app to finish installing name detection."


def test_an_outdated_folder_without_the_needed_add_on_changes_nothing(tmp_path: Path) -> None:
    """
    Given  an outdated add-on folder that holds no Mistral package
    When   proofreading with Mistral is checked
    Then   the package is reported missing as before (installing it is the fix)
    """
    svc = _make_svc(addons=FakeAddonPackages(installed=False, outdated=True))
    cfg = with_settings(
        _ollama_config(tmp_path), correction_provider="mistral", correction_model="m"
    )

    issues = svc.run_checks.check_stage_requirements(cfg, "correction")

    assert [i.kind for i in issues] == [IssueKind.PACKAGE_MISSING]


def test_the_ocr_stage_asks_nothing_for_ollama(tmp_path: Path) -> None:
    """
    Given  Ollama as the text-recognition engine
    When   the "ocr" stage is checked
    Then   there is no issue and no server is contacted (the preflight checks the server before)
    """
    server = _server_answers([])
    svc = _make_svc(ollama=server)

    assert svc.run_checks.check_stage_requirements(_ollama_config(tmp_path), "ocr") == []
    assert server.calls == 0


@pytest.mark.parametrize(
    ("files", "recognised", "expected"),
    [
        (["a.txt", "b.TXT"], [], False),
        (["scan.png"], [], True),
        (["scan.png"], ["scan.png"], False),
        (["scan.png", "notes.txt"], ["notes.txt"], True),
        (["scan.pdf"], [], True),
        ([], [], True),
    ],
    ids=["text-only", "image", "image-recognised", "image-and-text", "pdf", "nothing-queued"],
)
def test_needs_text_recognition_only_for_pages_that_are_not_read_yet(
    files: list[str], recognised: list[str], expected: bool
) -> None:
    """
    Given  queued files, some of them text files or already recognised
    When   the service is asked whether a run over them reads pages
    Then   only an image or PDF without stored text counts (nothing queued counts too)
    """
    needs = RunChecks.needs_text_recognition(
        [Path(f) for f in files], recognised={Path(f) for f in recognised}
    )

    assert needs is expected


def test_a_fresh_preflight_sees_a_model_pulled_since_the_list_was_cached(tmp_path: Path) -> None:
    """
    Given  a model list cached without the proofreading model, which was pulled afterwards
    When   the preflight runs once as usual and once with fresh=True
    Then   the first still reports the model missing and the second asks the server again
    """
    server = _server_answers(["qwen3-vl:8b"])
    svc = _make_svc(ollama=server)
    cfg = _ollama_config(tmp_path)

    assert svc.run_checks.check_run_preflight(cfg).missing_models == ("qwen3.5:9b",)
    server.answer = _serving(["qwen3-vl:8b", "qwen3.5:9b"])
    # The answer held from the first check is still fresh, so it is not asked again.
    assert svc.run_checks.check_run_preflight(cfg).missing_models == ("qwen3.5:9b",)
    assert server.calls == 1
    assert svc.run_checks.check_run_preflight(cfg, fresh=True).blocked is False
    assert server.calls == 2


def test_preflight_without_memory_never_asks_the_memory_question(tmp_path: Path) -> None:
    """
    Given  a config the readiness line checks
    When   the preflight runs with for_run=False
    Then   the memory is never looked at, so a bare readiness question stays cheap
    """
    svc = _make_svc()
    cfg = make_config(tmp_path, ocr_engine="ppocr", correction_enabled=False)

    with patch.object(
        svc.recommendations, "available_memory_gb", side_effect=AssertionError("asked")
    ):
        result = svc.run_checks.check_run_preflight(cfg, for_run=False)

    assert result.blocked is False
    assert result.memory_shortfall is None


def test_the_blocker_is_the_first_unmet_requirement_in_one_shape() -> None:
    """
    Given  a preflight result for each kind of refusal, and one without any
    When   the blocker is read
    Then   each gives (stage, issue) with the matching kind and message, and a clear run gives
           None
    """
    issue = RequirementIssue(IssueKind.KEY_MISSING, provider="openai")

    def blocker(**fields) -> tuple[str, RequirementIssue]:
        found = RunPreflight(**fields).blocker
        assert found is not None
        return found

    assert RunPreflight().blocker is None
    stage, found = blocker(output_problem=FolderProblem.TEXT_IN_INPUT)
    assert (stage, found.kind) == ("", IssueKind.OUTPUT_IN_INPUT_FOLDER)
    stage, found = blocker(ocr_not_allowed="Cloud model.")
    assert (stage, found.kind) == ("ocr", IssueKind.OCR_NOT_ALLOWED)
    assert issue_text(found) == "Cloud model."
    stage, found = blocker(ollama_unreachable=detail("down"))
    assert (stage, found.kind) == ("", IssueKind.OLLAMA_UNREACHABLE)
    stage, found = blocker(missing_models=("a:1", "b:2"))
    assert (stage, found.kind, found.models) == ("", IssueKind.MODEL_MISSING, ("a:1", "b:2"))
    assert issue_text(found) == "Models 'a:1', 'b:2' are not downloaded."
    assert blocker(stage="evaluation", stage_issues=(issue,)) == ("evaluation", issue)


def test_stage_requirements_carry_the_models_to_download(tmp_path: Path) -> None:
    """
    Given  a model that is not downloaded, and a language without its name-detection model
    When   the requirements are checked
    Then   the issues carry the Ollama tag and the spaCy model, so "Download…" can tick them
    """
    svc = _make_svc(ollama=_server_answers(["other:1"]), addons=FakeAddonPackages())
    cfg = _ollama_config(tmp_path)

    model_issue = svc.run_checks.check_stage_requirements(cfg, "correction")[0]
    with patch.object(
        svc.anonymization, "list_installed_spacy_models", return_value=["en_core_web_sm"]
    ):
        name_issue = svc.run_checks.check_stage_requirements(
            dataclasses.replace(cfg, language="German"), "anonymizer"
        )[0]

    assert model_issue.kind is IssueKind.MODEL_MISSING
    assert model_issue.models == (cfg.proofreading.effective_model,)
    assert name_issue.kind is IssueKind.NAME_DETECTION_MISSING
    assert name_issue.models == (svc.anonymization.spacy_model_for_language("German"),)


def test_a_missing_spacy_is_told_apart_from_a_missing_model(tmp_path: Path) -> None:
    """
    Given  no name detection model installed, once with spaCy importable and once without
    When   removing names is checked
    Then   the first asks for the model (NAME_DETECTION_MISSING), the second for spaCy itself
           (PRIVACY_ADDON_MISSING), and both carry the model the fix ticks
    """
    svc = _make_svc(addons=FakeAddonPackages())
    without_spacy = _make_svc(addons=FakeAddonPackages(installed=False))
    cfg = dataclasses.replace(_ollama_config(tmp_path), language="german")

    with patch.object(svc.anonymization, "list_installed_spacy_models", return_value=[]):
        model_missing = svc.run_checks.check_stage_requirements(cfg, "anonymizer")
    with patch.object(without_spacy.anonymization, "list_installed_spacy_models", return_value=[]):
        spacy_missing = without_spacy.run_checks.check_stage_requirements(cfg, "anonymizer")

    assert [i.kind for i in model_missing] == [IssueKind.NAME_DETECTION_MISSING]
    assert [i.kind for i in spacy_missing] == [IssueKind.PRIVACY_ADDON_MISSING]
    assert spacy_missing[0].models == (svc.anonymization.spacy_model_for_language("german"),)


def test_a_chosen_name_model_is_what_removing_names_needs(tmp_path: Path) -> None:
    """
    Given  a teacher who chose a name model of another language, as the multilingual one is
    When   removing names is checked while only that model is installed, and then while it is not
    Then   nothing is missing, and what is missing is the chosen model, not the language's own
    """
    svc = _make_svc(addons=FakeAddonPackages())
    cfg = _ollama_config(tmp_path, language="English", anonymizer_primary_model="xx_ent_wiki_sm")

    with patch.object(
        svc.anonymization, "list_installed_spacy_models", return_value=["xx_ent_wiki_sm"]
    ):
        assert svc.run_checks.check_stage_requirements(cfg, "anonymizer") == []
    with patch.object(
        svc.anonymization, "list_installed_spacy_models", return_value=["en_core_web_sm"]
    ):
        issues = svc.run_checks.check_stage_requirements(cfg, "anonymizer")

    assert [issue.kind for issue in issues] == [IssueKind.NAME_DETECTION_MISSING]
    assert issues[0].models == ("xx_ent_wiki_sm",)


def test_a_chosen_second_name_model_that_is_missing_is_asked_for_too(tmp_path: Path) -> None:
    """
    Given  a teacher who chose both name models, only the first of them installed
    When   removing names is checked
    Then   the model that is missing is named, as the preview's answer says it would not work
    """
    svc = _make_svc(addons=FakeAddonPackages())
    cfg = _ollama_config(
        tmp_path,
        language="English",
        anonymizer_primary_model="xx_ent_wiki_sm",
        anonymizer_secondary_model="de_core_news_sm",
    )

    with patch.object(
        svc.anonymization, "list_installed_spacy_models", return_value=["xx_ent_wiki_sm"]
    ):
        issues = svc.run_checks.check_stage_requirements(cfg, "anonymizer")

    assert [issue.kind for issue in issues] == [IssueKind.NAME_DETECTION_MISSING]
    assert issues[0].models == ("de_core_news_sm",)


@pytest.mark.criterion("Runtime_Addon_Installation_Shipped_Parts_Need_No_Update")
def test_name_detection_that_ships_with_the_app_ignores_an_outdated_add_on_folder(
    tmp_path: Path,
) -> None:
    """
    Given  spaCy importable from the app and an add-on folder an update made outdated
    When   removing names is checked
    Then   no add-on update is asked for
    """
    svc = _make_svc(addons=FakeAddonPackages(imports=("spacy",), outdated=True))
    cfg = dataclasses.replace(_ollama_config(tmp_path), language="german")

    with patch.object(
        svc.anonymization, "list_installed_spacy_models", return_value=["de_core_news_sm"]
    ):
        assert svc.run_checks.check_stage_requirements(cfg, "anonymizer") == []


def test_a_missing_spacy_is_reported_although_every_model_is_there(tmp_path: Path) -> None:
    """
    Given  the name-detection model in place and spaCy not importable
    When   removing names is checked
    Then   the issue is PRIVACY_ADDON_MISSING, so the run does not start and fail later
    """
    svc = _make_svc(addons=FakeAddonPackages(installed=False))
    cfg = dataclasses.replace(_ollama_config(tmp_path), language="german")

    with patch.object(
        svc.anonymization, "list_installed_spacy_models", return_value=["de_core_news_sm"]
    ):
        issues = svc.run_checks.check_stage_requirements(cfg, "anonymizer")

    assert [i.kind for i in issues] == [IssueKind.PRIVACY_ADDON_MISSING]


@pytest.mark.criterion("Language_Model_Download_Uses_An_Earlier_Download")
def test_a_name_model_an_earlier_version_installed_is_not_asked_for_again(tmp_path: Path) -> None:
    """
    Given  a French model in the add-on folder, where an earlier version installed it, and
           French chosen as the name model
    When   removing names is checked
    Then   nothing is missing
    """
    packages = tmp_path / "packages"
    model = packages / NAME_MODELS["fr_core_news_sm"].archive_root
    model.mkdir(parents=True)
    (model / "meta.json").write_text("{}", encoding="utf-8")
    store = ModelStore(tmp_path / "models", bundled_root=tmp_path / "none", pip_root=packages)
    svc = _make_svc(model_store=store, addons=FakeAddonPackages())
    cfg = _ollama_config(tmp_path, anonymizer_primary_model="fr_core_news_sm")

    assert svc.run_checks.check_stage_requirements(cfg, "anonymizer") == []


# ── What is sent for this file ─────────────────────────────────────────────────


def _name_model_in_the_store(store: ModelStore, name: str) -> None:
    """Put a name-detection model's files in *store*, as a download leaves them."""
    from teachers_teammate.domain.local_models import MODEL_MARKER  # noqa: PLC0415

    model = NAME_MODELS[name]
    folder = store.folder(model)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "meta.json").write_text(f'{{"name": "{model.repo}"}}\n', encoding="utf-8")
    (folder / MODEL_MARKER).write_text(model.revision, encoding="utf-8")


@pytest.mark.criterion("Language_Model_Download_Used_Without_A_Restart")
def test_a_name_model_downloaded_while_the_app_runs_is_found_at_once(tmp_path: Path) -> None:
    """
    Given  an app that is running with no German name model, so name detection is reported as
           not downloaded
    When   the model's files arrive in the model store (what the install round's download leaves)
    Then   name detection is available and the requirement check no longer asks for the model,
           without a restart
    """
    store = ModelStore(tmp_path / "models")
    svc = _make_svc(model_store=store, addons=FakeAddonPackages())
    cfg = _ollama_config(tmp_path, language="German")

    with patch("teachers_teammate.application.anonymization.find_spec", return_value=object()):
        assert not svc.anonymization.anonymizer_available("German")
        assert [issue.kind for issue in svc.run_checks._name_detection_issues(cfg)] == [
            IssueKind.NAME_DETECTION_MISSING
        ]

        _name_model_in_the_store(store, "de_core_news_sm")
        # What the install round does after a download.
        svc.anonymization.forget_installed_models()

        assert svc.anonymization.anonymizer_available("German")
        assert svc.run_checks._name_detection_issues(cfg) == []


# ── Text recognition switched off ────────────────────────────────────────────


@pytest.mark.criterion("TXT_Ingestion_Without_OCR_Recognition_Off_Still_Runs_Existing_Text")
def test_recognition_plan_separates_files_with_text_from_scans(tmp_path: Path) -> None:
    """
    Given  a text file, an image, a recognised image, and two PDFs (one with a text layer)
    When   the service plans a run with text recognition switched off
    Then   the text file, the recognised image and the text PDF are readable; the image and
           the scanned PDF are the scans a run leaves out
    """
    files = [tmp_path / n for n in ("a.txt", "scan.png", "done.jpg", "typed.pdf", "scanned.pdf")]
    for file in files:
        file.write_bytes(b"x")
    has_text = {tmp_path / "typed.pdf"}
    svc = _make_svc(
        inputs=FakeInputReader(files, text_layers={file: file in has_text for file in files})
    )

    plan = svc.run_checks._plan_recognition(files, recognised={tmp_path / "done.jpg"})

    assert [p.name for p in plan.readable] == ["a.txt", "done.jpg", "typed.pdf"]
    assert [p.name for p in plan.skipped] == ["scan.png", "scanned.pdf"]


def test_recognition_plan_treats_an_unreadable_pdf_as_readable(tmp_path: Path) -> None:
    """
    Given  a PDF that cannot be opened to look for a text layer
    When   the service plans a run with text recognition switched off
    Then   the PDF is not guessed to be a scan: the run reports the real problem
    """
    broken = tmp_path / "broken.pdf"
    broken.write_bytes(b"not a pdf")
    svc = _make_svc(inputs=FakeInputReader([broken], unreadable=[broken]))

    plan = svc.run_checks._plan_recognition([broken])

    assert plan.skipped == ()


def test_preflight_with_recognition_off_and_only_scans_has_nothing_to_read(tmp_path: Path) -> None:
    """
    Given  recognition switched off and a queue of images only
    When   the run preflight is computed with the queued files
    Then   the run is blocked with NOTHING_TO_READ and lists the scans
    """
    server = _server_answers([])
    svc = _make_svc(ollama=server)
    cfg = _ollama_config(tmp_path, recognition_enabled=False, correction_enabled=False)
    scans = [Path("a.png"), Path("b.jpg")]

    result = svc.run_checks.check_run_preflight(cfg, files=scans)
    assert server.calls == 0
    assert result.blocked is True
    assert result.blocker is not None
    assert result.blocker[1].kind is IssueKind.NOTHING_TO_READ
    assert list(result.skipped) == scans


@pytest.mark.criterion("TXT_Ingestion_Without_OCR_Recognition_Off_Still_Runs_Existing_Text")
def test_preflight_with_recognition_off_runs_the_text_and_lists_the_skipped_scans(
    tmp_path: Path,
) -> None:
    """
    Given  recognition switched off, an Ollama OCR model that is not downloaded, and a queue of
           a text file and an image
    When   the run preflight is computed with the queued files
    Then   the run is not blocked (no OCR model is needed to read no page), no engine is
           checked, and the image is reported as skipped
    """
    server = _server_answers([])
    svc = _make_svc(ollama=server)
    cfg = _ollama_config(tmp_path, recognition_enabled=False, correction_enabled=False)

    result = svc.run_checks.check_run_preflight(cfg, files=[Path("notes.txt"), Path("scan.png")])
    assert server.calls == 0
    assert result.blocked is False
    assert [p.name for p in result.skipped] == ["scan.png"]


def test_preflight_with_recognition_on_lists_no_skipped_scans(tmp_path: Path) -> None:
    """
    Given  recognition switched on and a queue of a text file and an image
    When   the run preflight is computed with the queued files
    Then   nothing is skipped
    """
    svc = _make_svc(ollama=_server_answers(["qwen3-vl:8b"]))
    cfg = _ollama_config(tmp_path, correction_enabled=False)

    result = svc.run_checks.check_run_preflight(cfg, files=[Path("notes.txt"), Path("scan.png")])
    assert result.skipped == ()
    assert result.blocked is False


def test_cloud_ocr_settings_are_not_refused_while_recognition_is_off(tmp_path: Path) -> None:
    """
    Given  an OCR model that would read pages on Ollama's servers, but recognition switched off
    When   the run preflight is computed
    Then   nothing is refused: no page is read, so no page can leave the computer
    """
    svc = _make_svc()
    cfg = _ollama_config(
        tmp_path,
        ocr_model="qwen3-vl:235b-cloud",
        recognition_enabled=False,
        correction_enabled=False,
    )

    result = svc.run_checks.check_run_preflight(cfg)

    assert result.ocr_not_allowed == ""
    assert ollama_models(cfg) == ()


def test_preflight_reads_a_scan_the_teacher_transcribed_with_recognition_off(
    tmp_path: Path,
) -> None:
    """
    Given  recognition switched off, a scan whose transcription the teacher stored, and the
           results cache emptied
    When   the run preflight is computed with the queued file
    Then   the scan is not left out and the run is not blocked: its text is the teacher's
    """
    svc = _make_svc(ollama=_server_answers([]))
    cfg = _ollama_config(tmp_path, recognition_enabled=False, correction_enabled=False)
    scan = tmp_path / "scan.png"
    scan.write_bytes(b"page")
    _change_work(
        scan,
        lambda work: fix_reading(
            document_texts(reading="", text_format="plain", text_of=text_of, work=work),
            text_of("what the teacher read", "plain"),
        ).texts.work_or_raise(),
    )

    result = svc.run_checks.check_run_preflight(cfg, files=[scan])
    assert result.blocked is False
    assert result.skipped == ()


def test_preflight_looks_at_the_teachers_work_only_when_asked(tmp_path: Path) -> None:
    """
    Given  a proofread document whose transcription the teacher fixed
    When   the preflight is computed without, and then with, the question about their work
    Then   only the second names the document, so a check that is not a run reads no file
    """
    made, repo, [source] = _proofread(tmp_path, "essay.txt")
    _change_work(
        source,
        lambda work: fix_reading(
            _texts_of(repo, source, work), text_of("the essay", "plain")
        ).texts.work_or_raise(),
    )
    svc = _make_svc(result_cache=FakeResultCache(repo))

    with patch.object(svc.run_checks, "_check_requirements", return_value=RunPreflight()):
        plain = svc.run_checks.check_run_preflight(made, files=[source])
        asked = svc.run_checks.check_run_preflight(made, files=[source], ask_about_work=True)

    assert plain.worked_on.empty is True
    assert asked.worked_on.transcribed == (source,)


def test_the_memory_check_does_not_probe_the_graphics_cards(tmp_path: Path, monkeypatch) -> None:
    """
    Given  a profile chosen by hand and a computer whose graphics probe must not run
    When   the memory is checked before a run
    Then   the check still refuses the model, and never asked for the graphics cards
    """
    from teachers_teammate.domain.hardware_profile import DetectionReason  # noqa: PLC0415

    probe = FakeHardwareProbe(free_gb=0.5)
    svc = _make_svc(hardware=probe, ollama=_server_answers(_ALL_MODELS))
    cfg = _ollama_config(tmp_path, ocr_engine="ppocr")
    _computer(svc, monkeypatch, profile="8gb", reason=DetectionReason.MANUAL)

    assert _memory_shortfall_of(svc, cfg) is not None
    assert "gpus" not in probe.asked


@pytest.mark.criterion("PII_Anonymization_Before_Correction_Missing_Name_Model_Stops_The_Start")
def test_preflight_blocks_a_run_without_the_name_model_of_its_language(tmp_path: Path) -> None:
    """
    Given  Remove personal info on for German documents, with no German name model installed
    When   check_run_preflight() runs
    Then   the run is blocked at name removal, and the issue names the model to install
    """
    cfg = make_config(tmp_path, ocr_engine="ppocr", language="German", anonymization_enabled=True)
    svc = _make_svc(addons=FakeAddonPackages())

    with patch.object(svc.anonymization, "list_installed_spacy_models", return_value=[]):
        result = svc.run_checks.check_run_preflight(cfg)

    assert result.blocked
    assert result.stage == "anonymizer"
    [issue] = result.stage_issues
    assert issue.kind is IssueKind.NAME_DETECTION_MISSING
    assert issue.models == (svc.anonymization.spacy_model_for_language("German"),)
