"""A failing run writes the kind of an error, never the words a foreign error carries.

The log file leaves the app, and an error of a server, a validator or an image library quotes what
choked it: a model's answer, the request body, a page.  This file runs the app's own pipeline and
exchange against a stand-in server and a page that does not open, sends a sentinel through every
one of those paths, and reads the log at DEBUG: the sentinel is in no line, and in no traceback.
"""

from __future__ import annotations

from collections.abc import Iterator
import logging
from pathlib import Path

import pytest

from teachers_teammate.infrastructure.file_discovery import FileDiscovery
from teachers_teammate.infrastructure.pipeline import OCRPipeline
from teachers_teammate.infrastructure.state_repository import StateRepository
from teachers_teammate.infrastructure.storage_root import resolve_artifact_dir
from tests.conftest import make_config, pipeline_dependencies
from tests.fakes.fake_ollama import FakeOllama, ProofreadingAnswers

MODEL = "qwen2.5:1b"
"""The model the run proofreads with; the fake answers for any tag."""

SENTINEL = "fundstueck4711x"
"""A string no log line may hold, whatever path it took to an error's words."""

RAW = "Der Hund habe laut gebellt. Die Kinder sind nach Hause gegangen."
"""What a TXT file holds: a German text with one mistake in it."""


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
        "docx_enabled": False,
    }
    settings.update(overrides)
    return make_config(tmp_path, **settings)


def _dependencies(cfg):
    """Return what the run is given from outside, as an entry point gives it."""
    return pipeline_dependencies(cfg.output_dir.parent)


def _run(cfg) -> int:
    """Run the pipeline over the settings' input folder and return its exit code."""
    return (
        OCRPipeline(cfg, FileDiscovery().collect_input_files(cfg), dependencies=_dependencies(cfg))
        .run()
        .exit_code
    )


def _written(caplog: pytest.LogCaptureFixture) -> str:
    """Return everything the log holds: every line, and every traceback under it."""
    return "\n".join(f"{record.getMessage()}\n{record.exc_text or ''}" for record in caplog.records)


def test_an_answer_that_lands_in_the_stored_file_reaches_no_log_line(
    tmp_path: Path, server: FakeOllama, caplog: pytest.LogCaptureFixture
) -> None:
    """
    Given  a run whose model answers step ① with a sentinel as the corrected last word
    When   the pipeline runs and every log line is read at DEBUG
    Then   the sentinel is in the stored answer and in no line, and in no traceback
    """
    server.answer_chats(ProofreadingAnswers(edits=(("habe", SENTINEL),)))
    cfg = _config(tmp_path, server.url)
    source = cfg.input_dir / "essay.txt"
    source.write_text(RAW, encoding="utf-8")

    with caplog.at_level(logging.DEBUG):
        assert _run(cfg) == 0

    state = StateRepository(resolve_artifact_dir(cfg.output_dir) / "state").load(source)
    assert state is not None
    assert SENTINEL in state.answer_text
    assert SENTINEL not in _written(caplog)


def test_an_error_the_server_echoes_reaches_no_log_line(
    tmp_path: Path, server: FakeOllama, caplog: pytest.LogCaptureFixture
) -> None:
    """
    Given  a server that refuses the step-① request with a 500 whose body holds a sentinel
    When   the pipeline runs and every log line is read at DEBUG
    Then   the run fails that file and the sentinel is in no line, and in no traceback
    """

    def refusing(body: dict) -> str:
        raise RuntimeError(SENTINEL)

    server.answer_chats(refusing)
    cfg = _config(tmp_path, server.url)
    (cfg.input_dir / "essay.txt").write_text(RAW, encoding="utf-8")

    with caplog.at_level(logging.DEBUG):
        exit_code = _run(cfg)

    assert exit_code == 1
    assert SENTINEL not in _written(caplog)


def test_an_answer_that_fails_the_schema_reaches_no_log_line(
    tmp_path: Path, server: FakeOllama, caplog: pytest.LogCaptureFixture
) -> None:
    """
    Given  a model whose step-② answer names its category with a sentinel, which the app's answer
           shape refuses — the validator quotes the input in its error
    When   the pipeline runs and every log line is read at DEBUG
    Then   the file is proofread with a warning and the sentinel is in no line, no traceback
    """
    answers = ProofreadingAnswers(edits=(("habe", "hat"),))

    def broken_explanations(body: dict) -> str:
        properties = (body.get("format") or {}).get("properties") or {}
        if "edits" in properties:
            return '{"edits": [{"id": 1, "category": "' + SENTINEL + '", "explanation": "x"}]}'
        return answers(body)

    server.answer_chats(broken_explanations)
    cfg = _config(tmp_path, server.url)
    (cfg.input_dir / "essay.txt").write_text(RAW, encoding="utf-8")

    with caplog.at_level(logging.DEBUG):
        assert _run(cfg) == 0

    assert SENTINEL not in _written(caplog)


def test_a_page_that_does_not_open_reaches_no_log_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """
    Given  a preparation that fails on a page with a sentinel in the failure's own words
    When   the preview run reads the page and every log line is read at DEBUG
    Then   the row names the page, and the sentinel is in no line, and in no traceback
    """
    from teachers_teammate.infrastructure import pipeline as pipeline_module  # noqa: PLC0415

    def refuses(self, file: Path, **_kwargs: object):
        raise ValueError(SENTINEL)

    monkeypatch.setattr(
        pipeline_module.PreprocessService, "preprocess_input", refuses, raising=True
    )
    cfg = _config(tmp_path, "", correction_enabled=False)
    page = cfg.input_dir / "page.png"
    page.write_bytes(b"not an image at all")

    with caplog.at_level(logging.DEBUG):
        summary = OCRPipeline(
            cfg, FileDiscovery().collect_input_files(cfg), dependencies=_dependencies(cfg)
        ).run_preview_only()

    assert summary.failed == (page.name,)
    assert "preview" in _written(caplog).lower()
    assert SENTINEL not in _written(caplog)
