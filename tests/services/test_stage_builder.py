"""Unit tests for teachers_teammate.infrastructure.stage_builder wiring."""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from teachers_teammate.config import OcrConfig
from teachers_teammate.domain.page_preparation import PreparationRecipe
from teachers_teammate.domain.setting_values import PreprocessMethod
from teachers_teammate.domain.hardware_profile import (
    DetectionReason,
    HardwareDetection,
    HardwareProfile,
)
from teachers_teammate.domain.engine_specs import ReadSpec
from teachers_teammate.domain.ollama_address import (
    ServerAddress,
    ServerLocator,
    ServerPlace,
    ollama_host,
)
from teachers_teammate.domain.providers import OLLAMA_PROVIDER
from teachers_teammate.infrastructure.ollama_client import OllamaClient
from teachers_teammate.infrastructure.onnx.store import ModelStore
from teachers_teammate.infrastructure.ppocr.detect import DetectorSettings
from teachers_teammate.exceptions import OnlineOcrNotAllowedError
from teachers_teammate.interfaces import OCRProcessor
from teachers_teammate.infrastructure.preprocessing.recipes import RecipePreparer, steps_for
from teachers_teammate.infrastructure.stage_builder import (
    JobAdditions,
    PipelineComponentFactory,
    StageBuilder,
)
from tests._places import locate
from tests.conftest import fake_reader_store, make_config
from tests.fakes.fake_page_reader import FakePageReader


def _stage_builder(tmp_path: Path, *args: Any, **kwargs: Any) -> StageBuilder:
    """A stage builder whose model folder stays inside the test, unless the test names one.

    It reads an address with the same locator every other service of the app is given, so a
    place the badge shows is the place the run's stages decide on.
    """
    kwargs.setdefault("model_store", ModelStore(tmp_path / "models"))
    kwargs.setdefault("locate", locate)
    return StageBuilder(*args, **kwargs)


def _reading(builder: StageBuilder, *, stop_event: threading.Event | None = None):
    """Return the page reading a run with *builder* gets: the engines' reader of its spec."""
    engines = builder.build_text_engines(
        MagicMock(),
        online=lambda _provider, _model: False,
        tmp_dir=builder.model_store.root().parent,
        added=JobAdditions(stop_event=stop_event),
    )
    return engines.reader(engines.read_spec(builder.config))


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
    When   the run's reading spec and page preparer are built
    Then   the recipe names that method, and runs the automatic steps or none at all
    """
    config = make_config(tmp_path, ocr=OcrConfig(engine="ppocr", preprocess_method=method))
    builder = _stage_builder(tmp_path, config=config, factory=PipelineComponentFactory())

    recipe = config.ocr.recipe
    preparer = builder.build_page_preparer(tmp_path)

    assert recipe == PreparationRecipe(method=method, engine="ppocr")
    assert isinstance(preparer, RecipePreparer)
    steps = steps_for(recipe, preparer.store)
    assert [step.name for step in steps][:1] == ([first_step] if first_step else [])


@pytest.mark.use_case("Batch_OCR_Processing")
def test_the_page_preparer_gets_the_run_s_model_store_from_the_factory(tmp_path: Path) -> None:
    """
    Given  a StageBuilder with a model store and a factory with its own page preparer builder
    When   build_page_preparer() is called
    Then   the builder receives the output folder, the debug flag and the store
    """
    store = ModelStore(tmp_path / "models")
    build = MagicMock()
    config = make_config(tmp_path)
    builder = _stage_builder(
        tmp_path,
        config=config,
        factory=PipelineComponentFactory(build_page_preparer=build),
        model_store=store,
    )

    builder.build_page_preparer(tmp_path)

    build.assert_called_once_with(tmp_dir=tmp_path, save_steps=config.debug, store=store)


@pytest.mark.use_case("Batch_OCR_Processing")
def test_build_preprocessor_service_uses_configured_pdf_dpi(tmp_path: Path) -> None:
    """
    Given  a Config with a non-default OCR pdf_render_dpi
    When   the preprocessor service builds a PDF input provider
    Then   that provider is constructed with the configured DPI
    """
    from teachers_teammate.infrastructure.input_providers import (  # noqa: PLC0415
        PdfInputProvider,
    )

    config = make_config(tmp_path, ocr=OcrConfig(engine="ppocr", pdf_render_dpi=150))
    builder = _stage_builder(tmp_path, config=config, factory=PipelineComponentFactory())

    service = builder.build_preprocessor_service(tmp_path, prepare=MagicMock())
    provider = service._provider_factory(".pdf", tmp_path)

    assert isinstance(provider, PdfInputProvider)
    assert provider._pdf_dpi == 150


@pytest.mark.use_case("Batch_OCR_Processing")
def test_build_preprocessor_service_passes_configured_pdf_text_layer(
    tmp_path: Path,
) -> None:
    """
    Given  a Config with pdf_text_layer="always"
    When   the preprocessor service is built
    Then   the PDF provider uses the configured mode
    """
    config = make_config(tmp_path, ocr=OcrConfig(engine="ppocr", pdf_text_layer="always"))
    builder = _stage_builder(tmp_path, config=config, factory=PipelineComponentFactory())

    provider = builder.build_preprocessor_service(tmp_path, prepare=MagicMock())._provider_factory(
        ".pdf", tmp_path
    )

    assert provider._text_layer == "always"


def test_the_run_reading_postprocessor_uses_factory_callable(tmp_path: Path) -> None:
    """
    Given  a PipelineComponentFactory whose build_ocr_postprocessor is overridden
    When   StageBuilder.build_ocr_postprocessor() is called
    Then   the injected instance is returned (so adapters/tests can swap the notation stage)
    """
    import dataclasses  # noqa: PLC0415

    sentinel = object()
    factory = dataclasses.replace(
        PipelineComponentFactory(), build_ocr_postprocessor=lambda: sentinel
    )
    builder = _stage_builder(tmp_path, make_config(tmp_path), factory)

    assert builder.build_ocr_postprocessor() is sentinel


def test_default_ocr_postprocessor_understands_layout_html(tmp_path: Path) -> None:
    """
    Given  the default factory
    When   its postprocessor processes Chandra-style HTML
    Then   Markdown is produced
    """
    builder = _stage_builder(tmp_path, make_config(tmp_path), PipelineComponentFactory())

    result = builder.build_ocr_postprocessor().process_pages(
        ['<div data-label="Text"><p><b>x</b></p></div>']
    )

    assert (result.text, result.text_format) == ("**x**", "markdown")


@pytest.mark.parametrize("engine", ["langchain", "openai"])
def test_the_run_reading_refuses_online_engines(tmp_path: Path, engine: str) -> None:
    """
    Given  a Config whose OCR engine is an online vision model
    When   the run's page reading is built
    Then   it raises OnlineOcrNotAllowedError before any LLM is built
    """
    build_llm = MagicMock()
    factory = PipelineComponentFactory(build_llm=build_llm)
    config = make_config(tmp_path, ocr=OcrConfig(engine=engine, model="gpt-4o"))
    builder = _stage_builder(tmp_path, config=config, factory=factory)

    with pytest.raises(OnlineOcrNotAllowedError, match="whole page"):
        _reading(builder)

    build_llm.assert_not_called()


@pytest.mark.parametrize(
    ("model", "url"),
    [
        ("qwen3-vl:235b-cloud", "http://127.0.0.1:11434"),
        ("deepseek-ocr:latest", "https://ollama.com"),
    ],
)
def test_the_run_reading_refuses_ollama_cloud(tmp_path: Path, model: str, url: str) -> None:
    """
    Given  Ollama OCR with a cloud model, or pointed at Ollama's hosted API
    When   the run's page reading is built
    Then   it raises OnlineOcrNotAllowedError and builds no OCR processor
    """
    build_ollama_ocr = MagicMock()
    factory = PipelineComponentFactory(build_ollama_ocr=build_ollama_ocr)
    config = make_config(tmp_path, ocr=OcrConfig(engine="ollama", model=model), ollama_url=url)
    builder = _stage_builder(tmp_path, config=config, factory=factory)

    with pytest.raises(OnlineOcrNotAllowedError, match="Ollama's servers"):
        _reading(builder)

    build_ollama_ocr.assert_not_called()


@pytest.mark.parametrize(
    "url", ["http://203.0.113.7:11434", "https://ollama.example.com", "ollama.example.com:11434"]
)
def test_the_run_reading_refuses_ollama_on_the_internet(tmp_path: Path, url: str) -> None:
    """
    Given  Ollama OCR with a downloaded model, pointed at a server on the internet
    When   the run's page reading is built
    Then   it raises OnlineOcrNotAllowedError naming the internet and builds no OCR processor
    """
    build_ollama_ocr = MagicMock()
    factory = PipelineComponentFactory(build_ollama_ocr=build_ollama_ocr)
    config = make_config(
        tmp_path, ocr=OcrConfig(engine="ollama", model="deepseek-ocr:latest"), ollama_url=url
    )

    with pytest.raises(OnlineOcrNotAllowedError, match="over the internet"):
        _reading(_stage_builder(tmp_path, config=config, factory=factory))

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
    tmp_path: Path, url: str
) -> None:
    """
    Given  Ollama OCR with a downloaded model on a server in the school's own network
    When   the run's page reading is built
    Then   the Ollama OCR processor is built (a server you run is allowed)
    """
    build_ollama_ocr = MagicMock()
    factory = PipelineComponentFactory(build_ollama_ocr=build_ollama_ocr)
    config = make_config(
        tmp_path, ocr=OcrConfig(engine="ollama", model="deepseek-ocr:latest"), ollama_url=url
    )

    _reading(_stage_builder(tmp_path, config=config, factory=factory))

    build_ollama_ocr.assert_called_once()


def test_the_run_reading_builds_the_built_in_reader_with_the_stop_event(tmp_path: Path) -> None:
    """
    Given  the built-in reader chosen and a run's stop event
    When   the run's page reading is built
    Then   the factory builds the reader with a model store and that event, and no Ollama
           processor is built
    """

    build_ppocr = MagicMock(return_value=MagicMock())
    build_ollama_ocr = MagicMock()
    factory = PipelineComponentFactory(
        build_ppocr_ocr=build_ppocr, build_ollama_ocr=build_ollama_ocr
    )
    store = ModelStore(tmp_path / "models")
    builder = _stage_builder(
        tmp_path,
        config=make_config(tmp_path, ocr_engine="ppocr"),
        factory=factory,
        model_store=store,
    )
    stop = threading.Event()

    _reading(builder, stop_event=stop)

    build_ppocr.assert_called_once()
    assert build_ppocr.call_args.kwargs["store"] is store
    assert build_ppocr.call_args.kwargs["stop_event"] is stop
    build_ollama_ocr.assert_not_called()


class _Recording:
    """A reader builder that answers with the processor it was given and keeps what it was asked.

    A tool's measurement hands its own detector numbers and its own device options to the app's
    readers, so what the builder was called with is what the test has to read.
    """

    def __init__(self, processor: OCRProcessor) -> None:
        self.processor = processor
        self.calls: list[dict[str, object]] = []

    def __call__(self, **kwargs: object) -> OCRProcessor:
        """Return the processor, keeping the arguments a call carries."""
        self.calls.append(kwargs)
        return self.processor


def test_a_tool_s_reader_carries_its_detector_and_its_device(tmp_path: Path) -> None:
    """
    Given  a measurement's own detector numbers and request options, and a scripted reader
    When   the factory's readers are built for it
    Then   the built-in reader is built with those numbers and the vision reader with those
           options, and both answer with the scripted reader instead
    """
    scripted = FakePageReader()
    build_ppocr = _Recording(MagicMock(spec=OCRProcessor))
    build_ollama_ocr = _Recording(MagicMock(spec=OCRProcessor))
    factory = PipelineComponentFactory(
        build_ppocr_ocr=build_ppocr, build_ollama_ocr=build_ollama_ocr
    )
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

    readers = factory.build_readers(
        MagicMock(spec=OllamaClient),
        store=store,
        settings=settings,
        options={"num_gpu": 0},
        page_reader=scripted,
    )

    for engine, build in (("ppocr", build_ppocr), ("ollama", build_ollama_ocr)):
        assert readers[engine](spec) is scripted
        assert build.calls == []
    without_stand_in = factory.build_readers(
        MagicMock(spec=OllamaClient), store=store, settings=settings, options={"num_gpu": 0}
    )
    without_stand_in["ppocr"](spec)
    without_stand_in["ollama"](spec)
    assert build_ppocr.calls == [{"store": store, "stop_event": None, "settings": settings}]
    assert build_ollama_ocr.calls[0]["options"] == {"num_gpu": 0}
    assert build_ollama_ocr.calls[0]["prompt"] == "Read the page."
    assert build_ollama_ocr.calls[0]["deadline"] == 900.0


def test_the_default_reader_builder_constructs_the_processor(tmp_path: Path) -> None:
    """
    Given  the default factory and the built-in reader chosen
    When   the run's page reading is built (the processor class patched at the import site)
    Then   PpOcrProcessor is constructed with the store and the stop event, and with the app's
           own detector numbers, because a run names none
    """
    with patch("teachers_teammate.infrastructure.stage_builder.PpOcrProcessor") as processor:
        builder = _stage_builder(
            tmp_path,
            config=make_config(tmp_path, ocr_engine="ppocr"),
            factory=PipelineComponentFactory(),
        )
        _reading(builder)

    processor.assert_called_once()
    assert processor.call_args.kwargs == {"stop_event": None, "settings": None}


def test_the_built_in_reader_is_not_built_alongside_itself(tmp_path: Path) -> None:
    """
    Given  the built-in reader chosen, and a store that holds its models
    When   StageBuilder.build_scan_places() is called
    Then   the places are kept with no reader alongside: the run's own lines are the places
    """
    build_ppocr = MagicMock()
    builder = _stage_builder(
        tmp_path,
        config=make_config(tmp_path, ocr_engine="ppocr"),
        factory=PipelineComponentFactory(build_ppocr_ocr=build_ppocr),
        model_store=fake_reader_store(tmp_path),
    )

    places = builder.build_scan_places()

    assert places is not None
    assert places._alongside is None
    build_ppocr.assert_not_called()


@pytest.mark.parametrize(
    "overrides",
    [
        {"ocr_engine": "ppocr", "scan_marks": False},
        {"ocr_engine": "ollama", "scan_marks": False},
        {"ocr_engine": "ppocr", "recognition_enabled": False},
    ],
)
def test_no_places_when_the_run_keeps_none(tmp_path: Path, overrides: dict) -> None:
    """
    Given  the scan's marks switched off, or a run that reads no page
    When   StageBuilder.build_scan_places() is called
    Then   it returns None and builds no reader
    """
    build_ppocr = MagicMock()
    builder = _stage_builder(
        tmp_path,
        config=make_config(tmp_path, **overrides),
        factory=PipelineComponentFactory(build_ppocr_ocr=build_ppocr),
        model_store=fake_reader_store(tmp_path),
    )

    assert builder.build_scan_places() is None
    build_ppocr.assert_not_called()


def test_no_reader_alongside_an_online_reader_when_its_models_are_absent(
    tmp_path: Path,
) -> None:
    """
    Given  an Ollama reader and a store without the built-in reader's models
    When   StageBuilder.build_scan_places() is called
    Then   it returns None and builds nothing: no mark, no message, and nothing downloaded
    """
    build_ppocr = MagicMock()
    builder = _stage_builder(
        tmp_path,
        config=make_config(tmp_path, ocr_engine="ollama"),
        factory=PipelineComponentFactory(build_ppocr_ocr=build_ppocr),
        model_store=fake_reader_store(tmp_path, installed=False),
    )

    assert builder.build_scan_places() is None

    build_ppocr.assert_not_called()


def test_the_built_in_reader_reads_alongside_an_online_reader(tmp_path: Path) -> None:
    """
    Given  an Ollama reader and a store that holds the built-in reader's models
    When   StageBuilder.build_scan_places() is called with a stop event
    Then   the factory builds the built-in reader with the store and that event, to read alongside
    """

    reader = MagicMock()
    build_ppocr = MagicMock(return_value=reader)
    store = fake_reader_store(tmp_path)
    builder = _stage_builder(
        tmp_path,
        config=make_config(tmp_path, ocr_engine="ollama"),
        factory=PipelineComponentFactory(build_ppocr_ocr=build_ppocr),
        model_store=store,
    )
    stop = threading.Event()

    places = builder.build_scan_places(stop)

    assert places is not None
    assert places._alongside is reader
    assert build_ppocr.call_args.kwargs["store"] is store
    assert build_ppocr.call_args.kwargs["stop_event"] is stop


def test_build_text_anonymizer_only_when_enabled(tmp_path: Path) -> None:
    """
    Given  anonymized text files off, then on
    When   build_text_anonymizer() is called
    Then   it returns None when off, and builds an anonymizer from the factory when on
    """
    anonymizer = MagicMock()
    build_anonymizer = MagicMock(return_value=anonymizer)
    factory = PipelineComponentFactory(build_anonymizer=build_anonymizer)

    off = _stage_builder(tmp_path, config=make_config(tmp_path), factory=factory)
    on = _stage_builder(
        tmp_path, config=make_config(tmp_path, text_anonymized_enabled=True), factory=factory
    )

    assert off.build_text_anonymizer() is None
    assert on.build_text_anonymizer() is anonymizer
    build_anonymizer.assert_called_once()


def test_build_text_anonymizer_reuses_shared_anonymizer(tmp_path: Path) -> None:
    """
    Given  anonymized text files on and an anonymizer already built for proofreading
    When   build_text_anonymizer(shared) is called
    Then   the shared instance is returned and no second one is built
    """
    build_anonymizer = MagicMock()
    factory = PipelineComponentFactory(build_anonymizer=build_anonymizer)
    shared = MagicMock()
    builder = _stage_builder(
        tmp_path, config=make_config(tmp_path, text_anonymized_enabled=True), factory=factory
    )

    assert builder.build_text_anonymizer(shared) is shared
    build_anonymizer.assert_not_called()


def test_anonymizer_receives_models_and_current_default_patterns(tmp_path: Path) -> None:
    """
    Given  a config with primary and secondary models and the earlier IBAN / EMAIL / PHONE list
    When   the stage anonymizer and the anonymized-text anonymizer are built
    Then   both get the models and the current default patterns instead of the old list
    """
    from teachers_teammate.domain.anonymization import (  # noqa: PLC0415
        _LEGACY_DEFAULT_PATTERNS,
        DEFAULT_PATTERNS,
    )

    build_anonymizer = MagicMock()
    factory = PipelineComponentFactory(build_anonymizer=build_anonymizer)
    config = make_config(
        tmp_path,
        text_anonymized_enabled=True,
        anonymizer_primary_model="de_core_news_sm",
        anonymizer_secondary_model="xx_ent_wiki_sm",
        anonymizer_patterns=list(_LEGACY_DEFAULT_PATTERNS),
    )

    _stage_builder(tmp_path, config=config, factory=factory).build_text_anonymizer()

    anon_config = build_anonymizer.call_args.kwargs["config"]
    assert build_anonymizer.call_args.kwargs["language"] == config.language
    assert anon_config.primary_model == "de_core_news_sm"
    assert anon_config.secondary_model == "xx_ent_wiki_sm"
    assert anon_config.patterns == tuple(DEFAULT_PATTERNS)


def test_anonymizer_keeps_custom_and_empty_pattern_lists(tmp_path: Path) -> None:
    """
    Given  a config with a custom pattern list, and one with an empty list
    When   the anonymizer is built for each
    Then   the custom list is kept and the empty list stays empty (no regex anonymization)
    """
    build_anonymizer = MagicMock()
    factory = PipelineComponentFactory(build_anonymizer=build_anonymizer)

    for patterns in ([("ID", r"\d+")], []):
        config = make_config(tmp_path, text_anonymized_enabled=True, anonymizer_patterns=patterns)
        _stage_builder(tmp_path, config=config, factory=factory).build_text_anonymizer()
        assert build_anonymizer.call_args.kwargs["config"].patterns == tuple(patterns)


def test_anonymizer_is_built_when_only_anonymization_is_on(tmp_path: Path) -> None:
    """
    Given  a config with "Remove personal info" on and proofreading off
    When   build_anonymizer_for_run() is called
    Then   the anonymizer is built anyway and no warning says it needs proofreading
    """
    anonymizer = MagicMock()
    factory = PipelineComponentFactory(build_anonymizer=MagicMock(return_value=anonymizer))
    config = make_config(
        tmp_path,
        correction_enabled=False,
        anonymization_enabled=True,
        text_anonymized_enabled=False,
    )

    built = _stage_builder(tmp_path, config=config, factory=factory).build_anonymizer_for_run()

    assert built is anonymizer


def test_anonymizer_is_not_built_without_anonymization(tmp_path: Path) -> None:
    """
    Given  a config with anonymization off
    When   build_anonymizer_for_run() is called
    Then   no anonymizer is built at all
    """
    build_anonymizer = MagicMock()
    factory = PipelineComponentFactory(build_anonymizer=build_anonymizer)
    config = make_config(tmp_path, correction_enabled=False, anonymization_enabled=False)

    built = _stage_builder(tmp_path, config=config, factory=factory).build_anonymizer_for_run()

    assert built is None
    build_anonymizer.assert_not_called()


def _failing_anonymizer_factory() -> PipelineComponentFactory:
    """A factory whose anonymizer cannot start (spaCy or its model is missing)."""
    return PipelineComponentFactory(
        build_anonymizer=MagicMock(side_effect=ImportError("No module named 'spacy'")),
        build_llm=MagicMock(),
    )


def test_missing_spacy_without_proofreading_warns_and_continues(tmp_path: Path) -> None:
    """
    Given  "Remove personal info" on, proofreading off and spaCy missing
    When   build_anonymizer_for_run() is called
    Then   no error is raised (nothing is sent anywhere) and a warning says names stay
    """
    reporter = MagicMock()
    config = make_config(tmp_path, correction_enabled=False, anonymization_enabled=True)

    built = _stage_builder(
        tmp_path, config=config, factory=_failing_anonymizer_factory(), reporter=reporter
    ).build_anonymizer_for_run()

    assert built is None
    assert "No module named 'spacy'" in reporter.warn.call_args.args[0]


def test_missing_spacy_with_proofreading_stops_the_run(tmp_path: Path) -> None:
    """
    Given  "Remove personal info" on, proofreading on and spaCy missing
    When   build_anonymizer_for_run() is called
    Then   it raises, because the text would be sent with its names
    """
    from teachers_teammate.exceptions import ProviderNotAvailableError  # noqa: PLC0415

    config = make_config(
        tmp_path,
        correction_enabled=True,
        correction_provider="openai",
        anonymization_enabled=True,
    )

    with pytest.raises(ProviderNotAvailableError):
        _stage_builder(
            tmp_path, config=config, factory=_failing_anonymizer_factory()
        ).build_anonymizer_for_run()


def _hardware() -> HardwareDetection:
    """A computer with a 16 GB graphics card (13.6 GB usable) and 32 GB of main memory."""
    return HardwareDetection(
        profile=HardwareProfile.CARD_16GB,
        reason=DetectionReason.GPU_DETECTED,
        memory_gb=12.0,
        system_memory_gb=32.0,
    )


def test_without_hardware_the_window_stays_at_the_base_step(tmp_path: Path) -> None:
    """
    Given  a builder that was given no hardware (a preview run, or a test double)
    When   the run windows are resolved
    Then   both stages keep the base window instead of guessing one
    """
    config = make_config(tmp_path, correction_provider="ollama")

    windows = _stage_builder(
        tmp_path, config=config, factory=PipelineComponentFactory()
    ).resolved_windows()

    assert windows.proofreading == windows.evaluation == 8192


def test_an_online_provider_keeps_the_base_window(tmp_path: Path) -> None:
    """
    Given  a correction provider and a content-review provider that bring their own window
    When   the run windows are resolved with hardware at hand
    Then   the app still reports the base window and never pretends to set one
    """
    config = make_config(
        tmp_path,
        correction_provider="openai",
        correction_model="gpt-4o",
        evaluate_provider="openai",
        evaluate_model="gpt-4o",
    )

    windows = _stage_builder(
        tmp_path,
        config=config,
        factory=PipelineComponentFactory(),
        hardware=_hardware(),
    ).resolved_windows()

    assert windows.proofreading == windows.evaluation == 8192


def _measured_specs(monkeypatch) -> None:
    """Make the catalog know a small unmeasured and a larger measured model."""
    from teachers_teammate.domain.model_catalog import OllamaModelSpec  # noqa: PLC0415

    specs = {
        "small:1b": OllamaModelSpec(
            tag="small:1b", category="general", memory_gb=1.0, download_gb=1.0, note=""
        ),
        "large:9b": OllamaModelSpec(
            tag="large:9b",
            category="general",
            memory_gb=2.0,
            download_gb=2.0,
            note="",
            context_gb_per_8k=0.1,
        ),
    }
    monkeypatch.setattr(
        "teachers_teammate.domain.context_budget.find_spec", lambda tag: specs.get(tag)
    )


def test_content_review_is_sized_from_its_own_model(tmp_path: Path, monkeypatch) -> None:
    """
    Given  proofreading on a model with unmeasured context growth and a content review on a
           larger model with measured growth, both on Ollama, on a big card
    When   the run windows are resolved
    Then   proofreading keeps the base window and content review gets its own larger window
    """
    _measured_specs(monkeypatch)
    config = make_config(
        tmp_path,
        correction_enabled=True,
        correction_provider="ollama",
        correction_model="small:1b",
        evaluation_enabled=True,
        evaluate_provider="ollama",
        evaluate_model="large:9b",
    )

    windows = _stage_builder(
        tmp_path, config=config, factory=PipelineComponentFactory(), hardware=_hardware()
    ).resolved_windows()

    assert windows.proofreading == 8192
    assert windows.evaluation > windows.proofreading


def test_the_window_setting_reaches_a_local_review_behind_an_online_proofreader(
    tmp_path: Path,
) -> None:
    """
    Given  proofreading with an online provider, a content review on Ollama and a pinned window
    When   the run windows are resolved
    Then   the review gets the pinned window, and the online proofreader reports the base one
    """
    config = make_config(
        tmp_path,
        correction_enabled=True,
        correction_provider="openai",
        correction_model="gpt-4o",
        evaluation_enabled=True,
        evaluate_provider="ollama",
        evaluate_model="qwen3:4b",
        proofreading_context="32768",
    )

    windows = _stage_builder(
        tmp_path, config=config, factory=PipelineComponentFactory()
    ).resolved_windows()

    assert windows.proofreading == 8192
    assert windows.evaluation == 32768
