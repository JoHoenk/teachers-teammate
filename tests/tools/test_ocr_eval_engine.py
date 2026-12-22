"""A run's engines, read through the app: the requests they send and what they keep of the answers."""

from __future__ import annotations

import base64
from collections.abc import Iterator
import dataclasses
from pathlib import Path

import pytest

from teachers_teammate.domain.language import Language
from teachers_teammate.domain.ocr_prompt import get_ocr_prompt
from teachers_teammate.exceptions import OCRError
from teachers_teammate import composition
from teachers_teammate.infrastructure.ocr_processor import OllamaOCRProcessor
from teachers_teammate.infrastructure.ollama_client import (
    WARMUP_ANSWER_TOKENS,
    WARMUP_PROMPT,
    OllamaClient,
)
from teachers_teammate.infrastructure.model_files import ModelStore
from teachers_teammate.infrastructure.ppocr.detect import DetectorSettings
from teachers_teammate.messages import MessageKey, detail, message_of
from tools.evaluation.run.measure import ServerProbe
from tools.ocr_eval import engine, records

from ..fakes.fake_ollama import CHAT_ANSWER, MODEL_SIZE, ChatReport, FakeOllama
from ..fakes.fake_page_reader import FakePageReader

TAG = "qwen3-vl:8b"
CARD_TAG = "glm-ocr:q8_0"
"""A catalogued model whose card's prompt is transcribed."""

LAYOUT = '<div data-label="Text"><p>Der Hund bellt</p></div>'
"""A built-in reader's answer: the layout HTML the Chandra models write."""


@pytest.fixture
def fake() -> Iterator[FakeOllama]:
    """Return a server that holds the two reading models, closed after the test."""
    with FakeOllama() as server:
        for tag in (TAG, CARD_TAG):
            server.install(tag, ("completion", "vision"))
        yield server


def _page(root: Path) -> Path:
    """Write one page and return it."""
    image = root / "s01.png"
    image.write_bytes(b"page s01")
    return image


def _chats(fake: FakeOllama) -> list[dict]:
    """Return the bodies of the chat requests the server was sent, in order."""
    return [request.body for request in fake.requests if request.path == "/api/chat"]


def _readings(
    fake: FakeOllama,
    *,
    page: FakePageReader | None = None,
    settings: DetectorSettings | None = None,
    keep_off_card: bool = False,
) -> engine.Readings:
    """Return how pages are read here: the app's engines over the fake, and a scripted reader."""
    return engine.readings_for(
        fake.url,
        store=ModelStore(),
        settings=settings,
        keep_off_card=keep_off_card,
        probe=ServerProbe(fake.url),
        page_reader=page,
    )


def test_the_model_sends_the_request_the_app_sends(tmp_path: Path, fake: FakeOllama) -> None:
    """
    Given  one page and one model
    When   the app's own OCR processor reads it, and this tool's model reads it
    Then   both send the same request — model, prompt, image, options, thinking — so a figure
           measures what a teacher's run would get
    """
    page = _page(tmp_path)

    OllamaOCRProcessor(TAG, OllamaClient(fake.url)).process_image(page, Language("German"))
    engine.Model(_readings(fake), TAG).read(page, "German")

    asked_by_the_app, asked_by_the_tool = _chats(fake)
    assert asked_by_the_tool == asked_by_the_app


def test_a_reading_s_key_holds_the_options_the_request_carries(
    tmp_path: Path, fake: FakeOllama
) -> None:
    """
    Given  a model and a page
    When   the model reads it
    Then   the options the request carries are the ones a reading's key is made of, so a cached
           reading was read by the request its key names
    """
    engine.Model(_readings(fake), TAG).read(_page(tmp_path), "German")

    (body,) = _chats(fake)
    assert body["options"] == dict(engine.LIMITS)


def test_a_model_keeps_what_the_server_said_of_its_answer(tmp_path: Path, fake: FakeOllama) -> None:
    """
    Given  a page and a model the server holds in memory
    When   the model reads the page
    Then   the request holds the page's bytes base64, and the answer keeps the text, its tokens,
           why it stopped and the model's memory
    """
    fake.loaded(TAG)
    page = _page(tmp_path)

    answer = engine.Model(_readings(fake), TAG).read(page, "German")

    (body,) = _chats(fake)
    assert body["messages"][-1]["images"] == [base64.b64encode(page.read_bytes()).decode("utf-8")]
    assert answer.text == CHAT_ANSWER
    assert answer.answer_tokens == 2
    assert answer.seconds > 0
    assert not answer.cut_off
    assert answer.memory_mb == round(MODEL_SIZE / 1024**2)


def test_an_answer_the_token_limit_ended_is_cut_off(tmp_path: Path, fake: FakeOllama) -> None:
    """
    Given  a page of a model whose answer its token limit ended
    When   the model reads it
    Then   the answer says so, and keeps the reason the server gave
    """
    fake.report(ChatReport(done_reason="length"))

    answer = engine.Model(_readings(fake), TAG).read(_page(tmp_path), "German")

    assert answer.done_reason == "length"
    assert answer.cut_off


def test_a_cpu_only_model_asks_the_processor_for_both_requests(
    tmp_path: Path, fake: FakeOllama
) -> None:
    """
    Given  a model kept off the card
    When   it warms up and reads a page
    Then   both requests say it runs on the processor
    """
    model = engine.Model(
        _readings(fake, keep_off_card=True), CARD_TAG, prompt=records.CARD, cpu_only=True
    )

    model.warm_up()
    model.read(_page(tmp_path), "German")

    warm_up, read = _chats(fake)
    assert warm_up["options"] == {"num_predict": WARMUP_ANSWER_TOKENS, "num_gpu": 0}
    assert read["options"] == {**dict(engine.LIMITS), "num_gpu": 0}


def test_a_model_on_the_card_names_no_device(tmp_path: Path, fake: FakeOllama) -> None:
    """
    Given  a model on the card
    When   it warms up and reads a page
    Then   no request says where it runs
    """
    model = engine.Model(_readings(fake), TAG)

    model.warm_up()
    model.read(_page(tmp_path), "German")

    assert all("num_gpu" not in body["options"] for body in _chats(fake))


def test_the_warm_up_is_not_a_page(fake: FakeOllama) -> None:
    """
    Given  a model warmed up
    When   the figures kept since the last page are read
    Then   the warm-up's answer is not among them: only a page's numbers are the page's, though
           the warm-up was a request of the model's own
    """
    readings = _readings(fake)

    engine.Model(readings, TAG).warm_up()

    assert readings.figures.take().answer_tokens is None
    assert [body["messages"][-1]["content"] for body in _chats(fake)] == [WARMUP_PROMPT]


def test_the_reader_s_answer_is_the_text_a_teacher_reads(tmp_path: Path, fake: FakeOllama) -> None:
    """
    Given  a built-in reader whose answer is the layout HTML the Chandra models write
    When   the reader reads a page
    Then   the answer is the app's plain text — the notation gone — read in the page's language,
           and the peak memory of the reader's own models
    """
    page = _page(tmp_path)
    scripted = FakePageReader(texts=(LAYOUT,))

    answer = engine.Reader(_readings(fake, page=scripted)).read(page, "German")

    assert answer.text == "Der Hund bellt"
    assert answer.seconds > 0
    assert answer.memory_mb > 0
    assert scripted.calls == [(page, "German")]


def test_the_reader_keeps_its_detector_numbers_in_its_key(fake: FakeOllama) -> None:
    """
    Given  a detector set to another maximal side
    When   what the reader is asked of a German page is read
    Then   the key holds that number, and no prompt: a page read with it is a reading of its own
    """
    settings = engine.detector_settings((("max_side", 960.0),))

    asked = engine.Reader(_readings(fake, settings=settings)).ask("German")

    assert asked.engine == "ppocr"
    assert asked.model == engine.READER
    assert asked.prompt == ""
    assert dict(asked.detector)["max_side"] == 960
    assert asked.digest != ""


def test_the_reader_warm_up_sends_nothing(fake: FakeOllama) -> None:
    """
    Given  the built-in reader
    When   it is warmed up
    Then   it is only built — no page and no request goes anywhere
    """
    engine.Reader(_readings(fake)).warm_up()

    assert fake.chats() == []


def test_the_reader_is_built_once_for_every_page(
    tmp_path: Path, fake: FakeOllama, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Given  the built-in reader, which loads its models once per instance
    When   it is warmed up and reads pages in two languages
    Then   it is built once, so no page's time carries a load again
    """
    built: list[object] = []
    scripted = FakePageReader(texts=(LAYOUT,))

    def build(*_args: object, **_kwargs: object) -> FakePageReader:
        built.append(scripted)
        return scripted

    monkeypatch.setattr(composition, "PpOcrProcessor", build)
    reader = engine.Reader(_readings(fake))
    page = _page(tmp_path)

    reader.warm_up()
    reader.read(page, "German")
    reader.read(page, "English")

    assert len(built) == 1
    assert len(scripted.calls) == 2


def test_a_page_the_engine_failed_is_the_engine_s_own_error(
    tmp_path: Path, fake: FakeOllama
) -> None:
    """
    Given  a page the engine fails, as an outage or a deadline fails one
    When   the reader reads it
    Then   the engine's own error comes back, not the stage's, so the run's policy for it answers
    """
    scripted = FakePageReader(error=OCRError(detail("the server went away")))

    with pytest.raises(OCRError, match="the server went away"):
        engine.Reader(_readings(fake, page=scripted)).read(_page(tmp_path), "German")


def test_a_page_nothing_was_read_on_is_an_ocr_error(tmp_path: Path, fake: FakeOllama) -> None:
    """
    Given  a page the engine answered with nothing at all
    When   the reader reads it
    Then   it is an OCR error, worded as a run words an empty page
    """
    scripted = FakePageReader(texts=("",))

    with pytest.raises(OCRError) as failed:
        engine.Reader(_readings(fake, page=scripted)).read(_page(tmp_path), "German")

    assert message_of(failed.value).key == MessageKey.EMPTY_OCR_ANSWER


def test_a_model_asks_each_page_in_its_language_and_the_server_once(fake: FakeOllama) -> None:
    """
    Given  a model asked with the app's prompt
    When   it is asked what it sends for a German and an English page
    Then   each prompt names its language, and the server is asked for the digest only once
    """
    model = engine.Model(_readings(fake), TAG)

    german = model.ask("German")
    asked = len(fake.paths())
    english = model.ask("English")

    assert german.prompt == get_ocr_prompt("German")
    assert english.prompt == get_ocr_prompt("English")
    assert german.digest == english.digest != ""
    assert len(fake.paths()) == asked


def test_a_card_prompt_is_the_same_in_every_language(fake: FakeOllama) -> None:
    """
    Given  a model asked with its card's prompt
    When   it is asked what it sends for pages of two languages
    Then   it is the card's prompt both times
    """
    model = engine.Model(_readings(fake), CARD_TAG, prompt=records.CARD)

    assert model.ask("German").prompt == model.ask("English").prompt == "Text Recognition:"


def test_a_card_prompt_nobody_transcribed_is_refused(fake: FakeOllama) -> None:
    """
    Given  a model whose card's prompt is not transcribed
    When   it is built to be asked with its card's prompt
    Then   it is refused, before any page is sent
    """
    with pytest.raises(ValueError, match="no card prompt"):
        engine.Model(_readings(fake), TAG, prompt=records.CARD)

    assert _chats(fake) == []


def test_an_answer_the_deadline_ended_is_cut_off() -> None:
    """
    Given  an answer the run's deadline ended, and one the token limit ended
    When   whether it was cut off is asked
    Then   both were: neither reached the end of the page
    """
    assert engine.Answer("", done_reason=engine.DEADLINE).cut_off
    assert engine.Answer("Der Hund", done_reason="length").cut_off
    assert not engine.Answer("Der Hund", done_reason="stop").cut_off


def test_every_detector_number_can_be_set_by_its_name() -> None:
    """
    Given  every name the detector has, each set to another number
    When   the app's settings are made from them
    Then   each number is carried in its field's own type, and a record spells them all back
    """
    wanted = {name: float(index + 1) for index, name in enumerate(engine.DETECTOR, start=1)}

    settings = engine.detector_settings(tuple(wanted.items()))

    assert isinstance(settings.max_side, int)
    assert dict(engine.numbers_of(settings)) == wanted


def test_a_name_the_detector_has_not_is_refused() -> None:
    """
    Given  an override for a setting the detector does not have
    When   the app's settings are made from it
    Then   it is refused, naming the settings there are
    """
    with pytest.raises(ValueError, match="despeckle"):
        engine.detector_settings((("despeckle", 3.0),))


def test_the_detector_s_numbers_are_the_app_s_fields() -> None:
    """
    Given  the app's detector settings
    When   the names this tool takes overrides by are read
    Then   they are its fields, so a field the app adds is one this tool can set
    """
    assert engine.DETECTOR == tuple(field.name for field in dataclasses.fields(DetectorSettings))
