"""The speed test: one run's request per step, over a fake server.

Every test here drives the real engines — the ones a run and a comparison get — against
:class:`~tests.fakes.fake_ollama.FakeOllama`, so what is measured is what the app really sends.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager
import dataclasses
import threading
from pathlib import Path
import tempfile
import time
from typing import Any
import pytest

from teachers_teammate.settings_schema import DEFAULTS
from teachers_teammate.application.ai_resources import (
    OllamaServerService,
    SpeedChoices,
    SpeedTest,
    SpeedTestParts,
)
from teachers_teammate.config import OcrConfig
from teachers_teammate.domain.context_budget import BASE_NUM_CTX
from teachers_teammate.domain.hardware_profile import (
    DetectionReason,
    HardwareDetection,
    HardwareProfile,
)
from teachers_teammate.domain.ocr_prompt import get_ocr_prompt
from teachers_teammate.domain.performance_estimate import (
    ProgressFn,
    SpeedStep,
    StepOutcome,
)
from teachers_teammate.domain.request_profile import OCR_TEMPERATURE
from teachers_teammate.exceptions import RunStoppedError
from teachers_teammate.infrastructure.ocr_processor import OCR_ANSWER_TOKENS
from teachers_teammate.infrastructure.ollama_client import (
    WARMUP_ANSWER_TOKENS,
    WARMUP_PROMPT,
    OllamaClient,
)
from teachers_teammate.infrastructure.ollama_server_client import OllamaServerClient
from teachers_teammate.infrastructure.proofreading import ollama_port
from teachers_teammate.infrastructure.speed_store import FileSpeedStore
from teachers_teammate.infrastructure.test_page import draw_test_page

from .._places import locate
from ..conftest import make_config, text_engines
from tests.fakes.fake_ollama import (
    CHAT_ANSWER,
    UNREACHABLE_URL,
    ChatReport,
    FakeOllama,
    ProofreadingAnswers,
)
from tests.fakes.fake_ollama_program import FakeOllamaProgram
from tests.fakes.fake_server_discovery import FakeServerDiscovery

READING = "glm-ocr:q8_0"
WRITING = "gemma4:e4b"
REVIEW = "qwen3:8b"

#: What the fake reports of every answer: ten tokens read in 0.3 s, two written in 0.2 s.
READ_TOKENS = 10
WRITE_TOKENS = 2
READ_SECONDS = 0.3
WRITE_SECONDS = 0.2
LOAD_SECONDS = 1.5


#: The model that really proofreads: it changes the last word of every text it is sent.
_PROOFREADING = ProofreadingAnswers(last_word="Zielwort")


def _answer(body: dict[str, Any]) -> str:
    """Answer one chat request: a page as its text, the warm-up and the rest as a model would."""
    if body.get("options", {}).get("num_predict") == WARMUP_ANSWER_TOKENS:
        return CHAT_ANSWER
    if _image_messages(body):
        return "The class read the chapter about the water cycle."
    if body.get("model") == REVIEW:
        return "The paragraph is clear."
    return _PROOFREADING(body)


@pytest.fixture
def fake() -> Iterator[FakeOllama]:
    """Return a server that holds the reading and the writing model, closed after the test."""
    with FakeOllama() as server:
        server.install(READING, capabilities=("completion", "vision"))
        server.install(WRITING)
        server.install(REVIEW)
        server.answer_chats(_answer)
        yield server


def _choices(
    url: str,
    *,
    reading: str = READING,
    writing: str = WRITING,
    review: str = "",
    language: str = "English",
) -> SpeedChoices:
    """Return the choices of a page that reads a page and proofreads a text on *url*."""
    return SpeedChoices(
        ollama_url=url,
        reading_model=reading,
        writing_model=writing,
        review_model=review,
        language=language,
        num_ctx=BASE_NUM_CTX,
        ocr=OcrConfig(engine="ollama", model=reading),
    )


def _hardware() -> HardwareDetection:
    """Return a detection of a computer with a 16 GB graphics card."""
    return HardwareDetection(
        profile=HardwareProfile.CARD_16GB,
        reason=DetectionReason.GPU_DETECTED,
        gpu_name="AMD Radeon RX 9070 XT",
        memory_gb=16.0,
    )


def _servers() -> OllamaServerService:
    """Return the app's server service over the real adapter, as the composition builds it."""
    return OllamaServerService(
        server=OllamaServerClient(OllamaClient),
        program=FakeOllamaProgram(found=False),
        discovery=FakeServerDiscovery(),
        locate=locate,
    )


def _speed_test(
    url: str,
    tmp_path: Path,
    *,
    engines: Callable[..., Any] | None = None,
    draw_page: Callable[..., Path] = draw_test_page,
    scratch: Callable[[], AbstractContextManager[str]] = tempfile.TemporaryDirectory,
    ocr_timeout: int = 120,
) -> SpeedTest:
    """Return the speed test over *url*, drawing its page and writing its files under *tmp_path*.

    The engines are the ones a run builds (:func:`~tests.conftest.text_engines`), so a test sees
    a run's requests and can stop them.
    """
    config = make_config(
        tmp_path,
        ocr_engine="ollama",
        ocr_model=READING,
        ocr_timeout=ocr_timeout,
        ollama_url=url,
        correction_enabled=True,
        correction_provider="ollama",
        correction_model=WRITING,
        language="English",
        docx_enabled=False,
        anonymization_enabled=False,
    )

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
            config,
            samples=FileSpeedStore(tmp_path),
            stop_event=stop_event,
            tmp_dir=tmp_dir,
            figures=figures,
        )

    return SpeedTest(
        SpeedTestParts(
            ollama=_servers(),
            engines_for=engines if engines is not None else engines_for,
            draw_page=draw_page,
            scratch=scratch,
        )
    )


def _chats(fake: FakeOllama, model: str = "") -> list[dict[str, Any]]:
    """Return the chat requests the server was sent, of *model* alone unless it is empty."""
    chats = fake.chats()
    return [chat for chat in chats if not model or chat.get("model") == model]


def _image_messages(chat: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the messages of *chat* that carry an image: Ollama puts them inside the message."""
    return [message for message in chat.get("messages") or () if message.get("images")]


def _is_warm_up(chat: dict[str, Any]) -> bool:
    """Return whether *chat* is the tiny request that loads a model."""
    return chat.get("options", {}).get("num_predict") == WARMUP_ANSWER_TOKENS


# ── the three steps ────────────────────────────────────────────────────────


def test_the_reading_step_reads_the_drawn_page_with_the_ocr_prompt(
    tmp_path: Path, fake: FakeOllama
) -> None:
    """
    Given  a server holding a reading model, and the page the test draws for it
    When   the speed test runs
    Then   the page goes out as a run's reading request, and the reading speed is that request's
    """
    speed_test = _speed_test(fake.url, tmp_path)

    result = speed_test.run(_choices(fake.url), hardware=_hardware())

    read = _chats(fake, READING)[-1]
    assert _image_messages(read), "the drawn page is sent as an image"
    assert read["options"]["num_predict"] == OCR_ANSWER_TOKENS
    assert read["options"]["num_ctx"] == BASE_NUM_CTX
    assert read["options"]["temperature"] == pytest.approx(OCR_TEMPERATURE)
    assert read["messages"][0]["content"] == get_ocr_prompt("English")
    reading = result.step(SpeedStep.READING)
    assert reading is not None
    assert reading.outcome is StepOutcome.MEASURED
    assert reading.speed is not None
    assert reading.speed.image_tokens == READ_TOKENS
    assert reading.speed.read_tps == pytest.approx(READ_TOKENS / READ_SECONDS)
    assert reading.speed.write_tps == pytest.approx(WRITE_TOKENS / WRITE_SECONDS)


def test_the_proofreading_step_sends_step_one_alone_without_an_answer_cap(
    tmp_path: Path, fake: FakeOllama
) -> None:
    """
    Given  a server holding a writing model
    When   the speed test runs
    Then   one proofreading request is sent — step ① of a run's exchange, with no answer cap
    """
    speed_test = _speed_test(fake.url, tmp_path)

    result = speed_test.run(_choices(fake.url, reading=""), hardware=_hardware())

    sent = [chat for chat in _chats(fake, WRITING) if not _is_warm_up(chat)]
    assert len(sent) == 1
    assert "num_predict" not in sent[0].get("options", {})
    assert "edits" not in (sent[0].get("format") or {}).get("properties", {})
    proofreading = result.step(SpeedStep.PROOFREADING)
    assert proofreading is not None
    assert proofreading.outcome is StepOutcome.MEASURED
    assert proofreading.speed is not None
    # Step ① asks for a text, so what one token of it stands for is read off the request.
    assert proofreading.speed.chars_per_token is not None
    assert proofreading.speed.chars_per_token > 1


def test_the_review_step_asks_its_own_model_with_the_review_prompt(
    tmp_path: Path, fake: FakeOllama
) -> None:
    """
    Given  a review that runs on a model of its own
    When   the speed test runs
    Then   the review request names that model, and it is the step's own request
    """
    speed_test = _speed_test(fake.url, tmp_path)

    result = speed_test.run(_choices(fake.url, reading="", review=REVIEW), hardware=_hardware())

    review = _chats(fake, REVIEW)[-1]
    assert not _is_warm_up(review)
    assert "format" not in review
    assert review["messages"][0]["role"] == "system"
    assert result.step(SpeedStep.REVIEW) is not None
    assert result.step(SpeedStep.REVIEW).model == REVIEW


def test_a_review_that_shares_the_proofreading_model_sends_no_second_step(
    tmp_path: Path, fake: FakeOllama
) -> None:
    """
    Given  a review that runs on the proofreading model
    When   the speed test runs
    Then   the test measures two steps, and the review is the proofreading's own measurement
    """
    speed_test = _speed_test(fake.url, tmp_path)

    result = speed_test.run(_choices(fake.url, reading="", review=WRITING), hardware=_hardware())

    assert list(result.steps) == [result.step(SpeedStep.PROOFREADING)]
    assert len([chat for chat in _chats(fake, WRITING) if not _is_warm_up(chat)]) == 1


def test_every_step_pays_its_load_before_it_is_measured(tmp_path: Path, fake: FakeOllama) -> None:
    """
    Given  a server that has to load each model in its first request
    When   the speed test runs
    Then   each step is preceded by a warm-up request, whose load time is the step's own
    """
    speed_test = _speed_test(fake.url, tmp_path)

    result = speed_test.run(_choices(fake.url), hardware=_hardware())

    assert _is_warm_up(_chats(fake, READING)[0])
    assert _is_warm_up(_chats(fake, WRITING)[0])
    # Another window would load the model a second time, inside the measured request.
    for model in (READING, WRITING):
        assert len({chat["options"]["num_ctx"] for chat in _chats(fake, model)}) == 1
    assert _chats(fake, READING)[0]["messages"][-1]["content"] == WARMUP_PROMPT
    reading = result.step(SpeedStep.READING)
    assert reading is not None and reading.speed is not None
    assert reading.speed.load_s == pytest.approx(LOAD_SECONDS)


def test_a_model_already_in_memory_pays_no_load(tmp_path: Path, fake: FakeOllama) -> None:
    """
    Given  a server that holds the writing model in memory already
    When   the speed test runs
    Then   no warm-up is sent for it, the measurement carries no load time, and the share of the
           model that sat on the card is recorded
    """
    fake.loaded(WRITING)
    speed_test = _speed_test(fake.url, tmp_path)

    result = speed_test.run(_choices(fake.url, reading=""), hardware=_hardware())

    assert all(not _is_warm_up(chat) for chat in _chats(fake, WRITING))
    proofreading = result.step(SpeedStep.PROOFREADING)
    assert proofreading is not None and proofreading.speed is not None
    assert proofreading.speed.load_s is None
    assert proofreading.speed.on_card == pytest.approx(1.0)


def test_a_model_the_server_does_not_hold_is_skipped(tmp_path: Path, fake: FakeOllama) -> None:
    """
    Given  a server that does not hold the reading model
    When   the speed test runs
    Then   the reading step is skipped and no page is sent anywhere
    """
    reading = "glm-ocr:not-installed"
    speed_test = _speed_test(fake.url, tmp_path)

    result = speed_test.run(_choices(fake.url, reading=reading), hardware=_hardware())

    skipped = result.step(SpeedStep.READING)
    assert skipped is not None
    assert skipped.outcome is StepOutcome.SKIPPED
    assert not any(_image_messages(chat) for chat in fake.chats())


def test_another_model_in_memory_is_reported_as_sharing_the_card(
    tmp_path: Path, fake: FakeOllama
) -> None:
    """
    Given  a server that holds a model the test does not measure
    When   the speed test runs
    Then   the result says so, because another model sharing the card lengthens the times
    """
    fake.loaded("gemma4:12b")
    speed_test = _speed_test(fake.url, tmp_path)

    result = speed_test.run(_choices(fake.url, reading=""), hardware=_hardware())

    assert result.shared is True


# ── the server, and the teacher ────────────────────────────────────────────


def test_a_server_that_cannot_be_reached_says_why(tmp_path: Path) -> None:
    """
    Given  a server at an address where nothing answers
    When   the speed test runs
    Then   the result carries the reason and no step, so nothing is mistaken for a missing model
    """
    speed_test = _speed_test(UNREACHABLE_URL, tmp_path)

    result = speed_test.run(_choices(UNREACHABLE_URL), hardware=_hardware())

    assert result.error is not None
    assert result.steps == ()


def test_the_teacher_is_told_which_step_starts_now(tmp_path: Path, fake: FakeOllama) -> None:
    """
    Given  a speed test of two steps
    When   it runs with a progress callback
    Then   each step is announced once, with its number and how many steps follow
    """
    seen: list[tuple[SpeedStep, str, int, int]] = []
    wake: ProgressFn = lambda step, model, number, total: seen.append(  # noqa: E731
        (step, model, number, total)
    )
    speed_test = _speed_test(fake.url, tmp_path)

    speed_test.run(_choices(fake.url, reading=""), hardware=_hardware(), on_progress=wake)

    assert seen == [(SpeedStep.PROOFREADING, WRITING, 1, 1)]


def test_a_stop_between_two_steps_ends_the_test(tmp_path: Path, fake: FakeOllama) -> None:
    """
    Given  a teacher who presses stop as the proofreading step starts
    When   the speed test runs
    Then   RunStoppedError comes out of it, and the step that would have followed sends nothing
    """
    event = threading.Event()

    def stop(step: SpeedStep, _model: str, _number: int, _total: int) -> None:
        """Press stop when the proofreading step is about to start."""
        if step is SpeedStep.PROOFREADING:
            event.set()

    speed_test = _speed_test(fake.url, tmp_path)

    with pytest.raises(RunStoppedError):
        speed_test.run(
            _choices(fake.url), hardware=_hardware(), cancel_event=event, on_progress=stop
        )

    assert _chats(fake, READING), "the reading step ran before the stop"
    assert all(_is_warm_up(chat) for chat in _chats(fake, WRITING))


# ── steps that could not be measured ───────────────────────────────────────


def test_a_paragraph_that_does_not_fit_the_window_is_too_slow(
    tmp_path: Path, fake: FakeOllama
) -> None:
    """
    Given  a context window too small for the paragraph the test proofreads
    When   the speed test runs
    Then   the step is too slow, not failed: no answer came back, so there is no rate to take
    """
    choices = dataclasses.replace(_choices(fake.url, reading=""), num_ctx=512)
    speed_test = _speed_test(fake.url, tmp_path)

    result = speed_test.run(choices, hardware=_hardware())

    proofreading = result.step(SpeedStep.PROOFREADING)
    assert proofreading is not None
    assert proofreading.outcome is StepOutcome.TOO_SLOW
    assert not [chat for chat in _chats(fake, WRITING) if not _is_warm_up(chat)]


def test_a_step_the_server_reported_no_token_counts_for_is_failed(
    tmp_path: Path, fake: FakeOllama
) -> None:
    """
    Given  a server that reports an answer with no tokens and no seconds
    When   the speed test runs
    Then   the step fails with a sentence that says no rate could be taken from it
    """
    fake.report(
        ChatReport(
            prompt_eval_count=0,
            eval_count=0,
            prompt_eval_duration=0,
            eval_duration=0,
            total_duration=0,
        )
    )
    speed_test = _speed_test(fake.url, tmp_path)

    result = speed_test.run(_choices(fake.url, reading=""), hardware=_hardware())

    proofreading = result.step(SpeedStep.PROOFREADING)
    assert proofreading is not None
    assert proofreading.outcome is StepOutcome.FAILED
    assert proofreading.message is not None
    assert str(proofreading.message)


def _held(model: str, until: threading.Event) -> Callable[[dict[str, Any]], str]:
    """Return answers of which those of *model*, the warm-up apart, wait for *until*."""

    def answer(body: dict[str, Any]) -> str:
        if body.get("model") == model and not _is_warm_up(body):
            until.wait(30)
        return _answer(body)

    return answer


def _refusing(model: str, *, warm_up_only: bool = False) -> Callable[[dict[str, Any]], str]:
    """Return answers of which those of *model* are an HTTP 500."""

    def answer(body: dict[str, Any]) -> str:
        if body.get("model") == model and (_is_warm_up(body) or not warm_up_only):
            raise RuntimeError("model requires more system memory")
        return _answer(body)

    return answer


@pytest.mark.parametrize(
    ("step", "model"),
    [
        (SpeedStep.READING, READING),
        (SpeedStep.PROOFREADING, WRITING),
        (SpeedStep.REVIEW, REVIEW),
    ],
)
def test_a_step_that_gets_no_answer_in_time_is_too_slow(
    tmp_path: Path,
    fake: FakeOllama,
    monkeypatch: pytest.MonkeyPatch,
    step: SpeedStep,
    model: str,
) -> None:
    """
    Given  a model that sends nothing within the time a request waits for its first token
    When   the speed test runs
    Then   the step is too slow rather than failed: the machine, not the model, is the problem
    """
    monkeypatch.setattr(
        "teachers_teammate.application.ai_resources._speed_test.DEFAULTS",
        {**DEFAULTS, "ocr_timeout": 1},
    )
    # A long answer waits longer than the timeout; the test must not wait a minute for it.
    monkeypatch.setattr(ollama_port, "REVIEW_TIMEOUT_CAP", 0.0)
    done = threading.Event()
    fake.answer_chats(_held(model, done))
    speed_test = _speed_test(fake.url, tmp_path, ocr_timeout=1)

    try:
        result = speed_test.run(_choices(fake.url, review=REVIEW), hardware=_hardware())
    finally:
        done.set()

    slow = result.step(step)
    assert slow is not None
    assert slow.outcome is StepOutcome.TOO_SLOW
    assert slow.message is not None


@pytest.mark.parametrize(
    ("step", "model"),
    [
        (SpeedStep.READING, READING),
        (SpeedStep.PROOFREADING, WRITING),
        (SpeedStep.REVIEW, REVIEW),
    ],
)
def test_a_step_the_server_refuses_is_failed_with_its_reason(
    tmp_path: Path, fake: FakeOllama, step: SpeedStep, model: str
) -> None:
    """
    Given  a server that answers a step's request, not its warm-up, with an HTTP error
    When   the speed test runs
    Then   that step fails with the reason, and the other steps are measured
    """

    def answer(body: dict[str, Any]) -> str:
        if body.get("model") == model and not _is_warm_up(body):
            raise RuntimeError("model requires more system memory")
        return _answer(body)

    fake.answer_chats(answer)
    speed_test = _speed_test(fake.url, tmp_path)

    result = speed_test.run(_choices(fake.url, review=REVIEW), hardware=_hardware())

    failed = result.step(step)
    assert failed is not None
    assert failed.outcome is StepOutcome.FAILED
    assert "more system memory" in str(failed.message)
    assert [item.outcome for item in result.steps].count(StepOutcome.MEASURED) == 2


def test_a_model_that_cannot_be_loaded_fails_its_step_alone(
    tmp_path: Path, fake: FakeOllama
) -> None:
    """
    Given  a writing model the server cannot load
    When   the speed test runs
    Then   its step fails with the reason, and the reading measured before it is kept
    """
    fake.answer_chats(_refusing(WRITING, warm_up_only=True))
    speed_test = _speed_test(fake.url, tmp_path)

    result = speed_test.run(_choices(fake.url), hardware=_hardware())

    reading = result.step(SpeedStep.READING)
    assert reading is not None and reading.outcome is StepOutcome.MEASURED
    writing = result.step(SpeedStep.PROOFREADING)
    assert writing is not None and writing.outcome is StepOutcome.FAILED
    assert "more system memory" in str(writing.message)


def test_a_reading_the_privacy_rule_refuses_leaves_the_other_steps(
    tmp_path: Path, fake: FakeOllama
) -> None:
    """
    Given  a reading model that runs in the Ollama cloud
    When   the speed test runs
    Then   the reading step is skipped with the reason, no page is sent, and the writing model
           is measured
    """
    cloud = "glm-ocr:cloud"
    fake.install(cloud, capabilities=("completion", "vision"))
    speed_test = _speed_test(fake.url, tmp_path)

    result = speed_test.run(_choices(fake.url, reading=cloud), hardware=_hardware())

    reading = result.step(SpeedStep.READING)
    assert reading is not None and reading.outcome is StepOutcome.SKIPPED
    assert reading.message is not None
    assert not _chats(fake, cloud)
    writing = result.step(SpeedStep.PROOFREADING)
    assert writing is not None and writing.outcome is StepOutcome.MEASURED


def test_a_server_lost_during_the_test_ends_it_with_the_reason(
    tmp_path: Path, fake: FakeOllama
) -> None:
    """
    Given  a server that goes away before the proofreading step
    When   the speed test runs
    Then   the result carries the reason instead of calling the model broken
    """

    def lose(step: SpeedStep, _model: str, _number: int, _total: int) -> None:
        if step is SpeedStep.PROOFREADING:
            fake.close()

    speed_test = _speed_test(fake.url, tmp_path)

    result = speed_test.run(_choices(fake.url), hardware=_hardware(), on_progress=lose)

    assert result.error is not None
    assert result.steps == ()


def test_a_stop_while_a_model_loads_ends_the_test_at_once(tmp_path: Path, fake: FakeOllama) -> None:
    """
    Given  a writing model that takes long to load
    When   the teacher presses stop during its warm-up
    Then   RunStoppedError comes out without waiting for the load
    """
    fake.loading_for(WRITING, 20.0)
    event = threading.Event()
    press = threading.Timer(0.5, event.set)
    speed_test = _speed_test(fake.url, tmp_path)
    started = time.monotonic()
    press.start()

    with pytest.raises(RunStoppedError):
        speed_test.run(_choices(fake.url, reading=""), hardware=_hardware(), cancel_event=event)

    assert time.monotonic() - started < 10.0


# ── what the test is handed ────────────────────────────────────────────────


def test_the_page_is_drawn_at_the_run_s_render_resolution(tmp_path: Path, fake: FakeOllama) -> None:
    """
    Given  a run that renders its pages at 100 DPI and a drawing that records its ask
    When   the speed test runs
    Then   the page is drawn inside the folder the test was given, at that resolution
    """
    asked: list[tuple[Path, int]] = []

    def draw(path: Path, *, dpi: int) -> Path:
        """Record where and how the page was asked for, and draw the app's own page."""
        asked.append((path, dpi))
        return draw_test_page(path, dpi=dpi)

    choices = dataclasses.replace(
        _choices(fake.url), ocr=OcrConfig(engine="ollama", model=READING, pdf_render_dpi=100)
    )
    speed_test = _speed_test(fake.url, tmp_path, draw_page=draw)

    speed_test.run(choices, hardware=_hardware())

    assert len(asked) == 1
    path, dpi = asked[0]
    assert dpi == 100
    assert path.name == "speed-test-page.png"
    assert path.exists() is False, "the folder is the test's own and is gone afterwards"
