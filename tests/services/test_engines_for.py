"""The engines of one job, as the composition root puts them together.

:func:`~teachers_teammate.composition.run_dependencies` is the one assembly of a run: it hands a
run its ports and the builder of its engines, and the builder puts the preparation of a page, the
reader of each engine, the notation and the connections together.  A test replaces one of those
parts to hold what a job sends, so the requests a run, a comparison and a tool make are one.
"""

from __future__ import annotations

import functools
from pathlib import Path
import threading
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from teachers_teammate import composition
from teachers_teammate.application.ports import PageReader
from teachers_teammate.composition import page_readers, run_dependencies
from teachers_teammate.config import Config, OcrConfig
from teachers_teammate.domain.engine_specs import ReadSpec
from teachers_teammate.domain.page_preparation import PreparationRecipe
from teachers_teammate.domain.setting_values import PreprocessMethod
from teachers_teammate.exceptions import OnlineOcrNotAllowedError
from teachers_teammate.infrastructure.ollama_client import OllamaClient
from teachers_teammate.infrastructure.onnx.store import ModelStore
from teachers_teammate.infrastructure.ppocr.detect import DetectorSettings
from teachers_teammate.infrastructure.preprocessing.recipes import RecipePreparer, steps_for
from teachers_teammate.infrastructure.speed_store import FileSpeedStore
from tests.conftest import job_builder, make_config, text_engines
from tests.fakes.fake_page_reader import FakePageReader
from tests.fakes.recorded_events import RecordedEvents


def _dependencies(tmp_path: Path, *, store: ModelStore):
    """What a run is handed from outside, over a model folder inside the test."""
    from teachers_teammate.application.engines import (  # noqa: PLC0415
        APP_EXCHANGES,
        exchange_identity,
    )
    from teachers_teammate.composition import RunPorts  # noqa: PLC0415
    from teachers_teammate.infrastructure.key_facts import MachineKeyFacts  # noqa: PLC0415

    names_for = MagicMock(return_value=(MagicMock(), None))
    return run_dependencies(
        RunPorts(
            names_for=names_for,
            facts=MachineKeyFacts(
                store, functools.partial(exchange_identity, exchanges=APP_EXCHANGES)
            ),
            model_files=store,
        ),
        events=RecordedEvents(),
        jobs=job_builder(
            names_for,
            samples=FileSpeedStore(tmp_path),
            model_store=store,
        ),
    )


def _engines(config: Config, *, store: ModelStore, tmp_dir: Path | None = None, **parts: Any):
    """The engines of a run with *config*, over a model folder inside the test."""
    return text_engines(
        config,
        events=parts.pop("events", None),
        samples=FileSpeedStore(config.output_dir.parent),
        model_store=store,
        tmp_dir=tmp_dir,
        **parts,
    )


def _reading(
    config: Config,
    *,
    store: ModelStore,
    stop_event: threading.Event | None = None,
    **parts: Any,
):
    """Return the page reading a run with *config* gets: the engines' reader of its spec."""
    engines = _engines(
        config,
        store=store,
        tmp_dir=config.output_dir.parent / "tmp",
        stop_event=stop_event,
        **parts,
    )
    return engines.reader(engines.read_spec(config))


@pytest.mark.use_case("Batch_OCR_Processing")
@pytest.mark.parametrize(
    ("method", "first_step"),
    [(PreprocessMethod.AUTO, "measure"), (PreprocessMethod.NONE, None)],
)
def test_the_run_prepares_its_pages_by_the_chosen_method(
    tmp_path: Path, method: PreprocessMethod, first_step: str | None
) -> None:
    """
    Given  a Config whose OcrConfig chooses the automatic preparation, or "Original page"
    When   the run's page preparer is built
    Then   the recipe names that method, and runs the automatic steps or none at all
    """
    config = make_config(tmp_path, ocr=OcrConfig(engine="ppocr", preprocess_method=method))
    store = ModelStore(tmp_path / "models")

    preparer = _dependencies(tmp_path, store=store).preparer_for(tmp_path, config.debug)

    recipe = config.ocr.recipe
    assert recipe == PreparationRecipe(method=method, engine="ppocr")
    assert isinstance(preparer, RecipePreparer)
    steps = steps_for(recipe, preparer.store)
    assert [step.name for step in steps][:1] == ([first_step] if first_step else [])


@pytest.mark.use_case("Batch_OCR_Processing")
def test_the_page_preparer_gets_the_run_s_model_store(tmp_path: Path) -> None:
    """
    Given  a run's dependencies over a model store
    When   preparer_for() is called
    Then   the preparer writes into that folder and loads its recipe from that store
    """
    store = ModelStore(tmp_path / "models")

    preparer = _dependencies(tmp_path, store=store).preparer_for(tmp_path, False)

    assert preparer.tmp_dir == tmp_path
    assert preparer.store is store


@pytest.mark.parametrize("engine", ["langchain", "openai"])
def test_the_run_reading_refuses_online_engines(tmp_path: Path, engine: str) -> None:
    """
    Given  a Config whose OCR engine is an online vision model
    When   the run's page reading is built
    Then   it raises OnlineOcrNotAllowedError before any LLM is built
    """
    build_llm = MagicMock()
    config = make_config(tmp_path, ocr=OcrConfig(engine=engine, model="gpt-4o"))
    store = ModelStore(tmp_path / "models")

    with pytest.raises(OnlineOcrNotAllowedError, match="whole page"):
        _reading(config, store=store, llm=build_llm)

    build_llm.assert_not_called()


@pytest.mark.parametrize(
    ("model", "url"),
    [
        ("qwen3-vl:235b-cloud", "http://127.0.0.1:11434"),
        ("deepseek-ocr:latest", "https://ollama.com"),
    ],
)
def test_the_run_reading_refuses_ollama_cloud(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model: str, url: str
) -> None:
    """
    Given  Ollama OCR with a cloud model, or pointed at Ollama's hosted API
    When   the run's page reading is built
    Then   it raises OnlineOcrNotAllowedError and builds no OCR processor
    """
    build_ollama_ocr = MagicMock()
    monkeypatch.setattr(composition, "_build_ollama_reader", build_ollama_ocr)
    config = make_config(tmp_path, ocr=OcrConfig(engine="ollama", model=model), ollama_url=url)
    store = ModelStore(tmp_path / "models")

    with pytest.raises(OnlineOcrNotAllowedError, match="Ollama's servers"):
        _reading(config, store=store)

    build_ollama_ocr.assert_not_called()


@pytest.mark.parametrize(
    "url", ["http://203.0.113.7:11434", "https://ollama.example.com", "ollama.example.com:11434"]
)
def test_the_run_reading_refuses_ollama_on_the_internet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, url: str
) -> None:
    """
    Given  Ollama OCR with a downloaded model, pointed at a server on the internet
    When   the run's page reading is built
    Then   it raises OnlineOcrNotAllowedError naming the internet and builds no OCR processor
    """
    build_ollama_ocr = MagicMock()
    monkeypatch.setattr(composition, "_build_ollama_reader", build_ollama_ocr)
    config = make_config(
        tmp_path, ocr=OcrConfig(engine="ollama", model="deepseek-ocr:latest"), ollama_url=url
    )
    store = ModelStore(tmp_path / "models")

    with pytest.raises(OnlineOcrNotAllowedError, match="over the internet"):
        _reading(config, store=store)

    build_ollama_ocr.assert_not_called()


@pytest.mark.parametrize(
    "url",
    [
        "http://school-server:11434",
        "http://nas.fritz.box:11434",
        "http://192.168.1.5:11434",
        "http://[fd00::1]:11434",
    ],
)
def test_the_run_reading_allows_downloaded_ollama_model_on_another_computer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, url: str
) -> None:
    """
    Given  Ollama OCR with a downloaded model on a server in the school's own network
    When   the run's page reading is built
    Then   the Ollama OCR processor is built (a server you run is allowed)
    """
    build_ollama_ocr = MagicMock()
    monkeypatch.setattr(composition, "_build_ollama_reader", build_ollama_ocr)
    config = make_config(
        tmp_path, ocr=OcrConfig(engine="ollama", model="deepseek-ocr:latest"), ollama_url=url
    )
    store = ModelStore(tmp_path / "models")

    _reading(config, store=store)

    build_ollama_ocr.assert_called_once()


def test_the_run_reading_builds_the_built_in_reader_with_the_stop_event(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Given  the built-in reader chosen and a run's stop event
    When   the run's page reading is built
    Then   the builder of that reader is given a model store and that event, and no Ollama
           processor is built
    """
    build_ppocr = MagicMock(return_value=MagicMock())
    build_ollama_ocr = MagicMock()
    monkeypatch.setattr(composition, "_build_ppocr_reader", build_ppocr)
    monkeypatch.setattr(composition, "_build_ollama_reader", build_ollama_ocr)
    store = ModelStore(tmp_path / "models")
    config = make_config(tmp_path, ocr_engine="ppocr")
    stop = threading.Event()

    _reading(config, store=store, stop_event=stop)

    build_ppocr.assert_called_once()
    assert build_ppocr.call_args.kwargs["store"] is store
    assert build_ppocr.call_args.kwargs["stop_event"] is stop
    build_ollama_ocr.assert_not_called()


class _Recording:
    """A reader builder that answers with the processor it was given and keeps what it was asked.

    A tool's measurement hands its own detector numbers and its own device options to the app's
    readers, so what the builder was called with is what the test has to read.
    """

    def __init__(self, processor: PageReader) -> None:
        self.processor = processor
        self.calls: list[dict[str, object]] = []

    def __call__(self, **kwargs: object) -> PageReader:
        """Return the processor, keeping the arguments a call carries."""
        self.calls.append(kwargs)
        return self.processor


def test_a_tool_s_reader_carries_its_detector_and_its_device(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Given  a measurement's own detector numbers and request options, and a scripted reader
    When   the readers of the engines are built for it
    Then   the built-in reader is built with those numbers and the vision reader with those
           options, and both answer with the scripted reader instead
    """
    scripted = FakePageReader()
    build_ppocr = _Recording(MagicMock(spec=PageReader))
    build_ollama_ocr = _Recording(MagicMock(spec=PageReader))
    monkeypatch.setattr(composition, "_build_ppocr_reader", build_ppocr)
    monkeypatch.setattr(composition, "_build_ollama_reader", build_ollama_ocr)
    store = ModelStore(tmp_path / "models")
    settings = DetectorSettings(max_side=960)
    spec = ReadSpec(
        engine="ollama",
        model="qwen3-vl:8b",
        recipe=None,
        language="German",
        timeout=300,
        temperature=0.0,
        prompt="Read the page.",
        deadline=900.0,
    )

    readers = page_readers(
        client=MagicMock(spec=OllamaClient),
        store=store,
        settings=settings,
        options={"num_gpu": 0},
        page_reader=scripted,
    )

    for engine, build in (("ppocr", build_ppocr), ("ollama", build_ollama_ocr)):
        assert readers[engine](spec) is scripted
        assert build.calls == []
    without_stand_in = page_readers(
        client=MagicMock(spec=OllamaClient),
        store=store,
        settings=settings,
        options={"num_gpu": 0},
    )
    without_stand_in["ppocr"](spec)
    without_stand_in["ollama"](spec)
    assert build_ppocr.calls == [{"store": store, "stop_event": None, "settings": settings}]
    assert build_ollama_ocr.calls[0]["options"] == {"num_gpu": 0}
    assert build_ollama_ocr.calls[0]["prompt"] == "Read the page."
    assert build_ollama_ocr.calls[0]["deadline"] == 900.0


def test_the_default_reader_builder_constructs_the_processor(tmp_path: Path) -> None:
    """
    Given  the app's own reader builder and the built-in reader chosen
    When   the run's page reading is built (the processor class patched at the import site)
    Then   PpOcrProcessor is constructed with the store and the stop event, and with the app's
           own detector numbers, because a run names none
    """
    store = ModelStore(tmp_path / "models")
    config = make_config(tmp_path, ocr_engine="ppocr")

    with patch("teachers_teammate.composition.PpOcrProcessor") as processor:
        _reading(config, store=store)

    processor.assert_called_once()
    assert processor.call_args.kwargs == {"stop_event": None, "settings": None}
