"""Every engine's declared facts are what the code that used to branch on its id answered.

``domain/ocr_engines.py`` says, per engine, where a page is read, whether the teacher picks the
model there, which model files the engine brings, what its pages are prepared to and whether it
marks where a line of a page sits.  The rules, the cache keys and the stage builder read those
fields instead of comparing the id.  These properties draw an engine (with a model and a server
the run might ask), and check each fact still shows in the answer the branch gave: the place and
the refusal, the page colour, the reading alongside, and the key of a stored page.
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from hypothesis import given

from teachers_teammate.application.data_flow import ocr_location
from teachers_teammate.cache_keys import ocr_key
from teachers_teammate.config import Config, OcrConfig
from teachers_teammate.domain.data_location import DataLocation, online_ocr_reason
from teachers_teammate.domain.local_models import AUTO_VERSION
from teachers_teammate.domain.ocr_engines import (
    EngineInfo,
    auto_identity,
    engine_info,
    page_output,
)
from teachers_teammate.domain.setting_values import PreprocessMethod
from tests._places import locate
from tests.conftest import config_kwargs, make_key_facts
from tests._properties import OCR_ENGINES, OCR_MODELS, OLLAMA_ADDRESSES

#: The document a key is made for: it is never read, only its suffix is.
_PAGE = Path("worksheet.pdf")


def _config(engine: str, *, model: str = "", language: str = "English") -> Config:
    """Return a run's settings for *engine*, in folders that are never touched."""
    return Config(
        **config_kwargs(
            input_dir=Path("input"),
            output_dir=Path("output"),
            ocr=OcrConfig(engine=engine, model=model, preprocess_method=PreprocessMethod.NONE),
            language=language,
            ollama_url="http://127.0.0.1:11434",
            correction_enabled=False,
            correction_provider="openai",
            correction_model="",
        )
    )


def _info(engine: str) -> EngineInfo:
    """Return what *engine* declares; the strategy draws only engines the table holds."""
    info = engine_info(engine)
    assert info is not None
    return info


@given(engine=OCR_ENGINES, model=OCR_MODELS, address=OLLAMA_ADDRESSES)
def test_where_a_page_is_read_follows_the_engines_place(
    engine: str, model: str, address: str
) -> None:
    """
    Given  an engine of the app, a model and the server a run would ask
    When   text recognition with them is classified, and the privacy rule asked
    Then   the page is refused exactly when its place is not a computer the teacher controls
    """
    location = ocr_location(engine, model, address, locate)

    refused = online_ocr_reason(engine, model, locate(address)) != ""

    assert refused is (location.location is DataLocation.ONLINE)
    if not _info(engine).reads_with_model:
        assert location.location is DataLocation.THIS_COMPUTER
        assert location.service == _info(engine).name


@given(engine=OCR_ENGINES)
def test_the_page_an_engine_gets_follows_the_models_it_reads_with(engine: str) -> None:
    """
    Given  an engine of the app
    When   what the automatic preparation hands it is read, and what decides its pixels
    Then   a vision model on a server reads a gray page, an engine's own model files a colour one
    """
    info = _info(engine)

    output = page_output(engine)

    assert output == ("gray" if info.reads_with_model else "colour")
    assert auto_identity(engine, ("turn",)) == (f"v{AUTO_VERSION}", output, "+turn")


@given(engine=OCR_ENGINES)
def test_the_key_of_a_page_follows_the_model_files_its_engine_reads_with(engine: str) -> None:
    """
    Given  an engine of the app, and the reader fingerprint a stored page was read with
    When   the OCR key is computed for two models and two reader versions
    Then   an engine with its own files ignores the model and follows the reader, and the reverse
    """

    def key(model: str, fingerprint: str) -> str:
        """Return the key of a page read with *model* by a reader of *fingerprint*."""
        with patch("teachers_teammate.cache_keys.reader_fingerprint", lambda: fingerprint):
            return ocr_key(_config(engine, model=model), _PAGE, make_key_facts())

    model_key = key("llava:11b", "reader-a")

    assert (key("llava:7b", "reader-a") != model_key) is not _info(engine).own_models
    assert (key("llava:11b", "reader-b") != model_key) is _info(engine).own_models
