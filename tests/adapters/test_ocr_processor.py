"""Unit tests for teachers_teammate.infrastructure.ocr_processor."""

from __future__ import annotations

import base64
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from teachers_teammate.domain.language import Language
from teachers_teammate.domain.ocr_prompt import get_ocr_prompt
from teachers_teammate.exceptions import OCRError
from teachers_teammate.infrastructure.ocr_processor import OllamaOCRProcessor, encode_image
from teachers_teammate.infrastructure.ollama_client import OllamaClient
from tests.fakes.fake_ollama import FakeOllama


@pytest.fixture
def fake() -> Iterator[FakeOllama]:
    """A server the processor can be pointed at."""
    with FakeOllama() as server:
        yield server


def _make_ollama_proc(
    url: str,
    model: str = "test-model",
    timeout: int = 10,
    temperature: float = 0.0,
) -> OllamaOCRProcessor:
    return OllamaOCRProcessor(
        model_name=model,
        client=OllamaClient(url),
        timeout=timeout,
        temperature=temperature,
    )


def _page_request(fake: FakeOllama) -> dict:
    """Return the body of the one page request the processor sent."""
    (request,) = [one for one in fake.requests if one.path == "/api/chat"]
    return request.body


# ── encode_image ──────────────────────────────────────────────────────────


def testencode_image_returns_non_empty_string(sample_png: Path) -> None:
    """
    Given  a valid PNG file
    When   encode_image() is called
    Then   a non-empty string is returned
    """
    result = encode_image(sample_png)
    assert isinstance(result, str)
    assert len(result) > 0


def testencode_image_returns_valid_base64(sample_png: Path) -> None:
    """
    Given  a valid PNG file
    When   encode_image() is called and the result is base64-decoded
    Then   the decoded bytes are non-empty (confirming valid base64 encoding)
    """
    result = encode_image(sample_png)
    # Should not raise
    decoded = base64.b64decode(result)
    assert len(decoded) > 0


# ── OllamaOCRProcessor ─────────────────────────────────────────────────────


def test_ollama_process_image_returns_extracted_text(fake: FakeOllama, sample_png: Path) -> None:
    """
    Given  a server that answers a page with "extracted text"
    When   OllamaOCRProcessor.process_image() is called
    Then   the answer the server gave is returned
    """
    fake.answer_chats(lambda _body: "extracted text")

    result = _make_ollama_proc(fake.url).process_image(sample_png, language=Language("English"))

    assert result == "extracted text"


def test_ollama_read_page_returns_the_text_and_no_lines(
    fake: FakeOllama,
    sample_png: Path,
) -> None:
    """
    Given  an Ollama reader, whose reading has no layout
    When   the page is read with read
    Then   the text comes back and the lines are empty
    """
    fake.answer_chats(lambda _body: "extracted text")

    reading = _make_ollama_proc(fake.url).read(sample_png, language=Language("English"))

    assert reading.text == "extracted text"
    assert reading.lines == ()


def test_ollama_process_image_sends_correct_model(fake: FakeOllama, sample_png: Path) -> None:
    """
    Given  an OllamaOCRProcessor constructed with model_name="my-vision-model"
    When   process_image() is called
    Then   the request names that model
    """
    _make_ollama_proc(fake.url, model="my-vision-model").process_image(
        sample_png, language=Language("English")
    )

    assert _page_request(fake)["model"] == "my-vision-model"


def test_ollama_process_image_passes_temperature_in_options(
    fake: FakeOllama,
    sample_png: Path,
) -> None:
    """
    Given  an OllamaOCRProcessor constructed with temperature=0.5
    When   process_image() is called
    Then   the request carries options={"temperature": 0.5, ...}
    """
    _make_ollama_proc(fake.url, model="model", temperature=0.5).process_image(
        sample_png, language=Language("English")
    )

    assert _page_request(fake)["options"]["temperature"] == 0.5


def test_ollama_ocr_processor_default_temperature_is_zero(
    fake: FakeOllama,
    sample_png: Path,
) -> None:
    """
    Given  an OllamaOCRProcessor constructed without an explicit temperature
    When   process_image() is called
    Then   the request carries options={"temperature": 0.0, ...}
    """
    _make_ollama_proc(fake.url).process_image(sample_png, language=Language("English"))

    assert _page_request(fake)["options"]["temperature"] == 0.0


def test_ollama_process_image_propagates_ocr_error_from_client(
    fake: FakeOllama,
    sample_png: Path,
) -> None:
    """
    Given  a server that refuses the page request
    When   OllamaOCRProcessor.process_image() is called
    Then   the client's OCRError is propagated unchanged (the processor adds no error handling)

    The various failure modes (connection refused, HTTP error, empty response,
    timeout) are owned by OllamaClient.chat and tested in test_ollama_client.py and
    test_ollama_stream.py.
    """

    def refuse(_body: dict) -> str:
        raise RuntimeError("connection refused")

    fake.answer_chats(refuse)

    proc = _make_ollama_proc(fake.url)
    with pytest.raises(OCRError):
        proc.process_image(sample_png, language=Language("English"))


# ── OllamaOCRProcessor — payload construction ──────────────────────────────


def test_ollama_bare_url_is_normalized_in_client() -> None:
    """
    Given  url="localhost:11434" with no scheme
    When   OllamaClient is constructed (and passed to OllamaOCRProcessor)
    Then   client.base_url is "http://localhost:11434"
    """
    proc = _make_ollama_proc("localhost:11434")
    assert proc._client.base_url == "http://localhost:11434"


def test_ollama_process_image_includes_language_in_payload(
    fake: FakeOllama,
    sample_png: Path,
) -> None:
    """
    Given  language=Language("German")
    When   OllamaOCRProcessor.process_image() is called
    Then   the word "German" appears in the prompt the request carries
    """
    _make_ollama_proc(fake.url).process_image(sample_png, language=Language("German"))

    (message,) = _page_request(fake)["messages"]
    assert "German" in message["content"]


def test_ollama_process_image_includes_non_empty_base64_image(
    fake: FakeOllama,
    sample_png: Path,
) -> None:
    """
    Given  a valid PNG
    When   OllamaOCRProcessor.process_image() is called
    Then   the request's images hold a non-empty valid base64 string
    """
    _make_ollama_proc(fake.url).process_image(sample_png, language=Language("English"))

    (message,) = _page_request(fake)["messages"]
    b64_str = message["images"][0]
    assert isinstance(b64_str, str) and len(b64_str) > 0
    assert len(base64.b64decode(b64_str)) > 0


# ── get_ocr_prompt ─────────────────────────────────────────────────────────


def test_get_ocr_prompt_embeds_language() -> None:
    """
    Given  a language name
    When   get_ocr_prompt() is called
    Then   the returned prompt contains that language name
    """
    prompt = get_ocr_prompt("German")
    assert "German" in prompt


def test_ollama_process_image_passes_prompt_with_language(
    fake: FakeOllama,
    sample_png: Path,
) -> None:
    """
    Given  an OllamaOCRProcessor
    When   process_image() is called with language='English'
    Then   the request carries a prompt containing 'English'
    """
    _make_ollama_proc(fake.url, model="llava:latest").process_image(
        sample_png, language=Language("English")
    )

    (message,) = _page_request(fake)["messages"]
    assert "English" in message["content"]


def test_ollama_ocr_keeps_the_text_read_when_a_page_hits_the_output_limit(
    monkeypatch, sample_png: Path
) -> None:
    """
    Given  a vision model whose answer stops at the num_predict page limit (done_reason="length")
    When   OllamaOCRProcessor.process_image() is called
    Then   the text read so far is returned, not an error about the model's working memory
    """
    import sys  # noqa: PLC0415

    chunk = MagicMock()
    chunk.message.content = "Seite eins, bis zum Limit"
    chunk.done_reason = "length"
    chunk.prompt_eval_count = 900
    chunk.eval_count = 2048
    mock_ollama = MagicMock()
    mock_ollama.Client.return_value.chat.return_value = iter([chunk])
    mock_ollama.ResponseError = Exception
    monkeypatch.setitem(sys.modules, "ollama", mock_ollama)

    text = _make_ollama_proc("http://localhost:11434").process_image(
        sample_png, language=Language("German")
    )

    assert text == "Seite eins, bis zum Limit"
