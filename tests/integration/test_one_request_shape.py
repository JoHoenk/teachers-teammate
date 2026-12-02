"""One request shape: a run, a comparison, the speed test and a tool ask the same request.

Everything that proofreads goes through the text engines
(:class:`~teachers_teammate.application.engines.TextEngines`), so a request is built in one place.
This file holds the four callers to that: one set of settings, one paragraph, one server, and four
drivers that each reach the engines their own way — the pipeline, a comparison's ``unit_for``, the
speed test and the evaluation tools.  What is compared is the body of the ``/api/chat`` request as
it came over the wire, byte for byte, so a second place that built an options list, a window or a
prompt shows up here instead of in a teacher's bill.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
import tempfile
import threading
from typing import Any

import pytest

from teachers_teammate.application.ollama_server import OllamaServerService
from teachers_teammate.application.speed_estimates import SpeedChoices
from teachers_teammate.application.speed_test import SpeedTest, SpeedTestParts
from teachers_teammate.domain.context_budget import BASE_NUM_CTX
from teachers_teammate.domain.formatted_text import PLAIN
from teachers_teammate.domain.speed_test_texts import sample_paragraph
from teachers_teammate.infrastructure.file_discovery import FileDiscovery
from teachers_teammate.infrastructure.ollama_client import WARMUP_ANSWER_TOKENS, OllamaClient
from teachers_teammate.infrastructure.ollama_server_client import OllamaServerClient
from teachers_teammate.infrastructure.pipeline import OCRPipeline
from teachers_teammate.infrastructure.speed_store import SampleStore
from teachers_teammate.infrastructure.test_page import draw_test_page
from teachers_teammate.tool_composition import tool_engines
from tests._places import locate
from tests.conftest import make_config, pipeline_dependencies, proofreading_unit, text_engines
from tests.fakes.fake_ollama import CHAT_ANSWER, FakeOllama, ProofreadingAnswers
from tests.fakes.fake_ollama_program import FakeOllamaProgram
from tests.fakes.fake_server_discovery import FakeServerDiscovery
from tools.evaluation.core.modes import Exchange, Step
from tools.evaluation.run.app_corrector import proofreader_factory

MODEL = "gemma4:e4b"
"""The writing model: a catalogued tag, so the profile a request is built from is a real one."""

LANGUAGE = "English"
"""The language of the paragraph, as a run and the speed test both name it."""

PROOFREADING = ProofreadingAnswers(last_word="Zielwort")
"""A model that changes the last word of every text: one accepted step ① answer, no retry."""


def _answer(body: dict[str, Any]) -> str:
    """Answer the warm-up as a model that has just loaded does, every other request of the model."""
    if _is_warm_up(body):
        return CHAT_ANSWER
    return PROOFREADING(body)


@pytest.fixture(name="server")
def _server() -> Iterator[FakeOllama]:
    """Return a server holding the writing model that answers the proofreading, closed after."""
    with FakeOllama() as fake:
        fake.install(MODEL)
        fake.answer_chats(_answer)
        yield fake


def _config(tmp_path: Path, url: str):
    """Return the settings of a run that proofreads one text on *url*, step ① alone."""
    return make_config(
        tmp_path,
        ollama_url=url,
        correction_enabled=True,
        correction_provider="ollama",
        correction_model=MODEL,
        correction_output="text",
        evaluation_enabled=False,
        language=LANGUAGE,
        skip_task_text=False,
        anonymization_enabled=False,
        docx_enabled=False,
    )


class _Quiet:
    """A reporter that keeps nothing: the engines say what they are doing, nobody listens."""

    def status(self, line: str) -> None:
        """Drop one status line."""

    def warn(self, line: str) -> None:
        """Drop one warning."""

    def error(self, line: str) -> None:
        """Drop one error."""


def _servers() -> OllamaServerService:
    """Return the app's server service over the real adapter, as the composition builds it."""
    return OllamaServerService(
        server=OllamaServerClient(OllamaClient),
        program=FakeOllamaProgram(found=False),
        discovery=FakeServerDiscovery(),
        locate=locate,
    )


# ── the four drivers ──────────────────────────────────────────────────────


def _run(cfg: Any, tmp_path: Path, paragraph: str) -> None:
    """Proofread *paragraph* as a run of a TXT file does."""
    (cfg.input_dir / "essay.txt").write_text(paragraph, encoding="utf-8")
    summary = OCRPipeline(
        cfg,
        FileDiscovery().collect_input_files(cfg),
        dependencies=pipeline_dependencies(tmp_path),
    ).run()
    assert summary.exit_code == 0


def _comparison(cfg: Any, tmp_path: Path, paragraph: str) -> None:
    """Proofread *paragraph* as a comparison does: the engines' unit, with no run around it."""
    unit = proofreading_unit(cfg, reporter=_Quiet(), samples=SampleStore(tmp_path / "samples.json"))
    unit(paragraph, PLAIN)


def _speed_test(cfg: Any, tmp_path: Path) -> None:
    """Proofread the test's own paragraph as the speed test does, on the run's engines."""

    def engines_for(
        choices: SpeedChoices,
        *,
        stop_event: threading.Event | None,
        figures: Callable[[Any], None],
        tmp_dir: Path,
    ) -> Any:
        """Return a run's engines, as the composition's ``engines_for`` does."""
        _ = choices
        return text_engines(
            cfg,
            reporter=_Quiet(),
            samples=SampleStore(tmp_path / "speed-samples.json"),
            stop_event=stop_event,
            tmp_dir=tmp_dir,
            figures=figures,
        )

    choices = SpeedChoices(
        ollama_url=cfg.ollama_url,
        writing_model=MODEL,
        language=LANGUAGE,
        num_ctx=BASE_NUM_CTX,
        ocr=cfg.ocr,
    )
    test = SpeedTest(
        SpeedTestParts(
            ollama=_servers(),
            engines_for=engines_for,
            draw_page=draw_test_page,
            scratch=tempfile.TemporaryDirectory,
        )
    )

    test.run(choices, hardware=None)


def _tool(cfg: Any, paragraph: str) -> None:
    """Proofread *paragraph* as ``evaluate run`` does: the tools' engines and their corrector."""
    profile = cfg.correction_profile
    build = proofreader_factory(
        tool_engines(cfg.ollama_url, window=BASE_NUM_CTX),
        exchange=Exchange.TEXT_FIRST,
        steps=(Step.CORRECT,),
        profile=profile,
        num_ctx=BASE_NUM_CTX,
    )
    build(MODEL, profile.temperature).correct(paragraph, LANGUAGE, text_format=PLAIN)


# ── what the server was sent ──────────────────────────────────────────────


def _is_warm_up(chat: dict[str, Any]) -> bool:
    """Return whether *chat* is the tiny request that loads a model."""
    return chat.get("options", {}).get("num_predict") == WARMUP_ANSWER_TOKENS


def _proofreading(server: FakeOllama) -> list[bytes]:
    """Return the proofreading requests *server* was sent, as the bytes they came as."""
    return [
        raw
        for raw, body in zip(server.chat_raws(), server.chats(), strict=True)
        if not _is_warm_up(body)
    ]


def _differences(sent: dict[str, bytes]) -> str:
    """Return what differs between the requests, naming the driver it came from."""
    first = next(iter(sent))
    lines = [f"{first}:\n{sent[first].decode()}"]
    for name, body in sent.items():
        if body != sent[first]:
            lines.append(f"{name}:\n{body.decode()}")
    return "\n\n".join(lines)


@pytest.mark.rule("One_Request_Shape")
def test_a_run_a_comparison_the_speed_test_and_a_tool_send_the_same_request(
    tmp_path: Path, server: FakeOllama
) -> None:
    """
    Given  one set of settings, one paragraph and a server that answers the proofreading
    When   a run, a comparison, the speed test and an evaluation tool each proofread it
    Then   all four send the same bytes to /api/chat: the model, the prompts, the window and the
           sampling values of a run's step ①, whichever of them asked for it
    """
    cfg = _config(tmp_path, server.url)
    paragraph = sample_paragraph(LANGUAGE)
    drivers: dict[str, Callable[[], None]] = {
        "run": lambda: _run(cfg, tmp_path, paragraph),
        "comparison": lambda: _comparison(cfg, tmp_path, paragraph),
        "speed test": lambda: _speed_test(cfg, tmp_path),
        "tools": lambda: _tool(cfg, paragraph),
    }

    sent: dict[str, bytes] = {}
    for name, drive in drivers.items():
        before = len(_proofreading(server))
        drive()
        made = _proofreading(server)[before:]
        assert len(made) == 1, f"{name} sent {len(made)} proofreading requests, not one"
        sent[name] = made[0]

    assert len(set(sent.values())) == 1, _differences(sent)


@pytest.mark.rule("One_Request_Shape")
def test_the_shared_request_is_a_runs_step_one_with_no_answer_cap(
    tmp_path: Path, server: FakeOllama
) -> None:
    """
    Given  a comparison that proofreads one paragraph, and the same settings
    When   it is driven
    Then   what goes out is a run's step ①: no answer cap, no structured answer, and the window
           and temperature a run with these settings asks for
    """
    cfg = _config(tmp_path, server.url)

    _comparison(cfg, tmp_path, sample_paragraph(LANGUAGE))

    assert len(_proofreading(server)) == 1
    chat = server.chats()[-1]
    assert "format" not in chat
    assert "num_predict" not in chat.get("options", {})
    assert chat["options"]["num_ctx"] == BASE_NUM_CTX
    assert chat["options"]["temperature"] == pytest.approx(cfg.correction_profile.temperature)
    assert chat["model"] == MODEL
