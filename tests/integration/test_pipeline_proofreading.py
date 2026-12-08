"""The proofreading of a run, through the real exchange and a server that answers it.

Every stage here is the app's own: the pipeline, the exchange corrector, the Ollama client and the
review it stores.  Only the server is a stand-in, so what this file checks is the seam between them
— the text that goes out, the answer that comes back, what the run stores and what a second run
sends.  The input is a TXT file, so no reader is involved and the file needs no model.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
import threading

import pytest

from ._docx import docx_text

from teachers_teammate.domain.data_location import SentRecord
from teachers_teammate.domain.formatted_text import normalize_text_format
from teachers_teammate.domain.proofreading.review import fits
from teachers_teammate.domain.run_summary import RunSummary
from teachers_teammate.domain.text import Text
from teachers_teammate.infrastructure.file_discovery import FileDiscovery
from teachers_teammate.application.run import RunBatch
from teachers_teammate.infrastructure.state_repository import StateRepository
from teachers_teammate.infrastructure.storage_root import resolve_artifact_dir
from tests.conftest import make_config, pipeline_dependencies
from tests.fakes.fake_ollama import FakeOllama, ProofreadingAnswers

MODEL = "qwen2.5:1b"
"""The model the run proofreads with; the fake answers for any tag."""

RAW = "Der Hund habe laut gebellt. Die Kinder sind nach Hause gegangen."
"""What was read of the page: a German text with one mistake in it."""

CORRECTED = "Der Hund hat laut gebellt. Die Kinder sind nach Hause gegangen."
"""What the fake's model makes of it."""


@pytest.fixture(name="server")
def _server() -> Iterator[FakeOllama]:
    """A stand-in Ollama server that stops answering when the test is over."""
    with FakeOllama() as fake:
        yield fake


def _config(tmp_path: Path, url: str, **overrides: object):
    """Return the settings of a run that proofreads a TXT file on *url*."""
    settings = {
        "correction_enabled": True,
        "correction_provider": "ollama",
        "correction_model": MODEL,
        "ollama_url": url,
        "docx_enabled": True,
    }
    settings.update(overrides)
    return make_config(tmp_path, **settings)


def _summary(cfg, stop: threading.Event | None = None) -> RunSummary:
    """Run the pipeline over the settings' input folder and return what it reports."""
    return RunBatch(
        cfg,
        FileDiscovery().collect_input_files(cfg),
        dependencies=pipeline_dependencies(cfg.output_dir.parent),
        stop_event=stop,
    ).run()


def _run(cfg) -> int:
    """Run the pipeline over the settings' input folder and return its exit code."""
    return _summary(cfg).exit_code


def _state(cfg, source: Path):
    """Return what the run stored about *source*."""
    return StateRepository(resolve_artifact_dir(cfg.output_dir) / "state").load(source)


@pytest.mark.criterion("AI_Proofreading_Correction_Corrects_Explains_And_Lists_Unclear")
def test_a_proofread_file_stores_the_answer_the_review_and_the_word_file(
    tmp_path: Path, server: FakeOllama
) -> None:
    """
    Given  a run that proofreads its TXT files on a server whose model corrects one word
    When   the pipeline runs
    Then   the corrected text is stored, the review fits the text that was read, the Word file
           holds the model's word, and what was sent is stored with the result
    """
    server.answer_chats(ProofreadingAnswers(edits=(("habe", "hat"),)))
    cfg = _config(tmp_path, server.url)
    source = cfg.input_dir / "essay.txt"
    source.write_text(RAW, encoding="utf-8")

    assert _run(cfg) == 0

    state = _state(cfg, source)
    assert state is not None
    assert state.answer_text == CORRECTED
    review = state.review
    assert review is not None
    assert fits(review, Text.parse(RAW, normalize_text_format(state.text_format)).plain) is True
    assert "hat laut gebellt" in docx_text(cfg.output_dir / "essay.docx")
    sent = SentRecord(**state.sent)
    assert sent.provider == "ollama"
    assert sent.model == MODEL


@pytest.mark.criterion("AI_Proofreading_Correction_Missing_Parts_Are_Said")
def test_an_answer_without_explanations_is_stored_with_a_warning(
    tmp_path: Path, server: FakeOllama
) -> None:
    """
    Given  a server whose model corrects the text but answers the explanation step with nonsense
    When   the pipeline runs
    Then   the corrected text is stored with a warning about what is missing, not as a failed file
    """
    answers = ProofreadingAnswers(edits=(("habe", "hat"),))

    def no_explanations(body: dict) -> str:
        if "edits" in ((body.get("format") or {}).get("properties") or {}):
            return "not the shape the app asked for"
        return answers(body)

    server.answer_chats(no_explanations)
    cfg = _config(tmp_path, server.url, docx_enabled=False)
    source = cfg.input_dir / "essay.txt"
    source.write_text(RAW, encoding="utf-8")

    assert _run(cfg) == 0

    state = _state(cfg, source)
    assert state is not None
    assert state.correction_done is True
    assert state.answer_text == CORRECTED
    assert state.answer_warnings


@pytest.mark.criterion("Config_Aware_Cache_Reuse_Unchanged_Run_Asks_Nothing_Again")
def test_a_second_run_of_the_same_file_sends_no_request(tmp_path: Path, server: FakeOllama) -> None:
    """
    Given  a file that was proofread once
    When   the pipeline runs again on the same settings
    Then   the server is not asked again and the stored text stays the same
    """
    server.answer_chats(ProofreadingAnswers(edits=(("habe", "hat"),)))
    cfg = _config(tmp_path, server.url, docx_enabled=False)
    source = cfg.input_dir / "essay.txt"
    source.write_text(RAW, encoding="utf-8")

    assert _run(cfg) == 0
    chats = len([request for request in server.requests if request.path == "/api/chat"])
    assert chats > 0

    assert _run(cfg) == 0

    assert len([request for request in server.requests if request.path == "/api/chat"]) == chats
    state = _state(cfg, source)
    assert state is not None
    assert state.answer_text == CORRECTED


@pytest.mark.rule("A_Stopped_File_Is_Not_A_Failure")
def test_a_stop_during_the_exchange_leaves_the_file_stopped(
    tmp_path: Path, server: FakeOllama
) -> None:
    """
    Given  a run whose model is asked while the teacher presses stop
    When   the pipeline runs
    Then   the file is reported stopped, with no correction stored for it
    """
    stop = threading.Event()
    answers = ProofreadingAnswers(edits=(("habe", "hat"),))

    def stops_at_the_answer(body: dict) -> str:
        stop.set()
        return answers(body)

    server.answer_chats(stops_at_the_answer)
    cfg = _config(tmp_path, server.url, docx_enabled=False)
    source = cfg.input_dir / "essay.txt"
    source.write_text(RAW, encoding="utf-8")

    summary = _summary(cfg, stop)

    assert summary.stopped == ("essay.txt",)
    state = _state(cfg, source)
    assert state is not None
    assert state.correction_done is False
    assert not state.answer_text


@pytest.mark.criterion("AI_Proofreading_Correction_Long_Text_Is_Joined")
def test_a_long_text_is_proofread_in_parts_and_stored_as_one(
    tmp_path: Path, server: FakeOllama
) -> None:
    """
    Given  a text far longer than one request holds
    When   the pipeline runs
    Then   the model is asked several times, and one corrected text with one review is stored
    """
    server.answer_chats(ProofreadingAnswers(edits=(("habe", "hat"),)))
    cfg = _config(tmp_path, server.url, docx_enabled=False)
    source = cfg.input_dir / "essay.txt"
    long_text = "\n\n".join(f"{RAW} {number}." for number in range(100))
    source.write_text(long_text, encoding="utf-8")

    assert _run(cfg) == 0

    state = _state(cfg, source)
    assert state is not None
    steps_per_part = 3
    assert len(server.chats()) > steps_per_part
    assert state.answer_text.count("hat laut") == 100
    assert state.review is not None
    assert len(state.review.edits) == 100
    assert fits(state.review, Text.parse(long_text, "plain").plain)


@pytest.mark.criterion("AI_Proofreading_Correction_Corrections_Only")
def test_corrections_only_stores_a_corrected_text_and_no_review(
    tmp_path: Path, server: FakeOllama
) -> None:
    """
    Given  a run set to corrections only
    When   the pipeline runs
    Then   the model is asked once, and the corrected text is stored without explanations or an
           unclear list
    """
    server.answer_chats(ProofreadingAnswers(edits=(("habe", "hat"),)))
    cfg = _config(tmp_path, server.url, docx_enabled=False, correction_output="text")
    source = cfg.input_dir / "essay.txt"
    source.write_text(RAW, encoding="utf-8")

    assert _run(cfg) == 0

    state = _state(cfg, source)
    assert state is not None
    assert state.answer_text == CORRECTED
    assert state.review is None
    assert len(server.chats()) == 1
