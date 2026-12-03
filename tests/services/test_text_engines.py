"""The engines' API: the spec a config gives, and the unit a run and a comparison proofread with.

A spec is what a job asks for, decided once from the settings; every caller that builds it the
same way sends the same requests.  These tests hold the two together: the spec of a config, and
the requests a run and a comparison make for it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from teachers_teammate.application.engines import (
    ChunkingCorrector,
    EngineSinks,
    ExchangeCorrector,
    PagePorts,
    TextEngines,
)
from teachers_teammate.domain.context_budget import RunWindows
from teachers_teammate.domain.correction_policy import CorrectionOutput
from teachers_teammate.domain.engine_specs import (
    CORRECTIONS_ONLY,
    FULL_REVIEW,
    ProofreadSpec,
    ReadSpec,
)
from teachers_teammate.domain.hardware_profile import (
    DetectionReason,
    HardwareDetection,
    HardwareProfile,
)
from teachers_teammate.domain.request_profile import request_profile
from teachers_teammate.domain.ocr_engines import ENGINE_OLLAMA, ENGINE_PPOCR
from teachers_teammate.domain.ollama_address import (
    ServerAddress,
    ServerLocator,
    ServerPlace,
    ollama_host,
)
from teachers_teammate.domain.page_preparation import PreparationRecipe
from teachers_teammate.domain.providers import ProviderInfo
from teachers_teammate.domain.setting_values import PreprocessMethod
from teachers_teammate.exceptions import OnlineOcrNotAllowedError
from teachers_teammate.infrastructure.file_discovery import FileDiscovery
from teachers_teammate.infrastructure.ocr_formats import OcrOutputPostprocessor
from teachers_teammate.infrastructure.onnx.store import ModelStore
from teachers_teammate.infrastructure.pipeline import OCRPipeline
from teachers_teammate.infrastructure.proofreading.langchain_port import LangChainPort
from teachers_teammate.infrastructure.proofreading.ollama_port import OllamaPort
from teachers_teammate.infrastructure.speed_store import SampleStore
from teachers_teammate.infrastructure.stage_builder import PipelineComponentFactory, StageBuilder
from teachers_teammate.infrastructure.state_repository import StateRepository
from teachers_teammate.infrastructure.storage_root import resolve_artifact_dir
from teachers_teammate.interfaces import Corrector
from tests._places import locate
from tests.conftest import make_config, pipeline_dependencies, proofreading_unit, text_engines
from tests.fakes.fake_ollama import FakeOllama
from tests.fakes.fake_page_reader import FakePagePreparer, FakePageReader

TEXT = "Anna Weber hat ein grosse Hund."


def _config(tmp_path: Path, url: str, **overrides: object):
    """Return a proofreading config on *url*, without names removed and without a DOCX."""
    values: dict[str, object] = {
        "correction_enabled": True,
        "correction_provider": "ollama",
        "correction_model": "qwen3:8b",
        "ollama_url": url,
        "anonymization_enabled": False,
        "docx_enabled": False,
    }
    values.update(overrides)
    return make_config(tmp_path, **values)


def _engines(config, **overrides: Any) -> TextEngines:
    """Return the run's text engines for *config*, over a model folder inside the test."""
    values: dict[str, Any] = {
        "reporter": MagicMock(),
        "samples": SampleStore(config.output_dir.parent / "samples.json"),
        "model_store": ModelStore(config.output_dir.parent / "models"),
    }
    values.update(overrides)
    return text_engines(config, **values)


def _corrector(config, **overrides: Any) -> Corrector:
    """Return the corrector inside the proofreading step a run of *config* builds."""
    built = _engines(config, **overrides)
    return built.proofreader(built.proofread_spec(config))._corrector


def _hardware() -> HardwareDetection:
    """A computer with a 16 GB graphics card (13.6 GB usable) and 32 GB of main memory."""
    return HardwareDetection(
        profile=HardwareProfile.CARD_16GB,
        reason=DetectionReason.GPU_DETECTED,
        memory_gb=12.0,
        system_memory_gb=32.0,
    )


def _windows(config, *, hardware: HardwareDetection | None = None):
    """Return the context windows a run of *config* resolves."""
    builder = StageBuilder(
        config=config,
        factory=PipelineComponentFactory(),
        model_store=ModelStore(config.output_dir.parent / "models"),
        reporter=MagicMock(),
        hardware=hardware,
        locate=locate,
    )
    return builder.resolved_windows()


@pytest.mark.parametrize(
    ("overrides", "steps", "online"),
    [
        ({}, FULL_REVIEW, False),
        ({"correction_output": CorrectionOutput.TEXT}, CORRECTIONS_ONLY, False),
        ({"correction_provider": "openai", "correction_model": "gpt-4o-mini"}, FULL_REVIEW, True),
    ],
)
def test_the_spec_of_a_config_is_what_the_run_asks(
    tmp_path: Path,
    overrides: dict[str, object],
    steps: tuple[str, ...],
    online: bool,
) -> None:
    """
    Given  a config that proofreads, in each of the ways a teacher sets it up
    When   the engines of that config are asked for its proofreading spec
    Then   the spec names the model, the steps, the level and the language of those settings,
           and says whether the requests leave this computer
    """
    config = _config(tmp_path, "http://127.0.0.1:11434", **overrides)

    spec = _engines(config).proofread_spec(config)

    assert spec.provider == config.correction_provider
    assert spec.model == config.effective_correction_model
    assert spec.steps == steps
    assert spec.level == config.correction_level
    assert spec.language == config.language
    assert spec.explanation_language == config.explanation_language
    assert spec.teacher_notes == config.correction_notes
    assert spec.online is online


def test_the_review_spec_of_a_config_names_the_review_model(tmp_path: Path) -> None:
    """
    Given  a config with a content review
    When   the engines of that config are asked for its review spec
    Then   the spec names the review's provider, model, prompt and temperature
    """
    config = _config(
        tmp_path,
        "http://127.0.0.1:11434",
        evaluation_enabled=True,
        evaluate_provider="openai",
        evaluate_model="gpt-4o-mini",
        evaluate_prompt="Say what to improve.",
    )

    spec = _engines(config).review_spec(config)

    assert (spec.provider, spec.model) == ("openai", config.effective_evaluate_model)
    assert spec.prompt == "Say what to improve."
    assert spec.temperature == config.evaluate_temperature


def test_a_run_and_a_comparison_send_the_same_requests(tmp_path: Path) -> None:
    """
    Given  one config, a text, and a server that records what it is asked
    When   a run proofreads the text and a comparison's unit proofreads the same text
    Then   both sent byte-identical request bodies, so what a comparison measures is the run's
    """
    with FakeOllama() as fake:
        fake.install("qwen3:8b")
        config = _config(tmp_path, fake.url)
        (config.input_dir / "note.txt").write_text(TEXT, encoding="utf-8")

        OCRPipeline(
            config,
            FileDiscovery().collect_input_files(config),
            dependencies=pipeline_dependencies(tmp_path),
        ).run()
        of_the_run = list(fake.chats())

        unit = proofreading_unit(
            config,
            reporter=MagicMock(),
            samples=SampleStore(tmp_path / "samples.json"),
        )
        unit(TEXT, "plain")
        of_the_comparison = fake.chats()[len(of_the_run) :]

    assert len(of_the_run) >= len(FULL_REVIEW), "the run sends every step of the review"
    assert of_the_comparison == of_the_run


def test_a_step_the_teacher_did_not_ask_is_not_sent(tmp_path: Path) -> None:
    """
    Given  *Corrections only*, so only step ① runs
    When   the run proofreads a text
    Then   it sends one request and stores no warning about a step it never asked for
    """
    with FakeOllama() as fake:
        fake.install("qwen3:8b")
        config = _config(tmp_path, fake.url, correction_output=CorrectionOutput.TEXT)
        source = config.input_dir / "note.txt"
        source.write_text(TEXT, encoding="utf-8")

        OCRPipeline(
            config,
            FileDiscovery().collect_input_files(config),
            dependencies=pipeline_dependencies(tmp_path),
        ).run()
        chats = fake.chats()

    state = StateRepository(resolve_artifact_dir(config.output_dir) / "state").load(source)
    assert len(chats) == len(CORRECTIONS_ONLY)
    assert state is not None
    assert not state.answer_warning


# ── where the requests go ───────────────────────────────────────────────────

#: One address of each place, as the settings would hold it.
_PLACE_URLS = {
    ServerPlace.THIS_COMPUTER: "http://127.0.0.1:11434",
    ServerPlace.WINDOWS_HOST: "http://172.28.0.1:11434",
    ServerPlace.PRIVATE_NETWORK: "http://school-server:11434",
    ServerPlace.PUBLIC: "http://203.0.113.7:11434",
}


def _fake_provider(monkeypatch: pytest.MonkeyPatch, name: str, info: ProviderInfo) -> None:
    """Register a provider declaration in the domain's table."""
    from teachers_teammate.domain import providers  # noqa: PLC0415

    monkeypatch.setitem(providers.PROVIDERS, name, info)


def _server_at(place: ServerPlace) -> ServerLocator:
    """Return a locator that says every address is the server of a computer at *place*."""
    return lambda url: ServerAddress(host=ollama_host(url), place=place)


@pytest.mark.parametrize(
    ("provider", "url", "online"),
    [
        ("ollama", "http://127.0.0.1:11434", False),
        ("ollama", "http://192.168.1.5:11434", False),
        ("ollama", "http://nas.fritz.box:11434", False),
        ("ollama", "http://203.0.113.7:11434", True),
        ("ollama", "https://ollama.example.com", True),
        ("openai", "http://127.0.0.1:11434", True),
    ],
)
def test_proofreading_is_online_by_where_its_server_is(
    tmp_path: Path, provider: str, url: str, online: bool
) -> None:
    """
    Given  proofreading with a provider and an Ollama address
    When   the engines work out the spec of those settings (it decides the tries of a cut-off
           answer)
    Then   an Ollama server on this computer or the school's network is not online, one on the
           internet is, and a vendor's service always is, as the privacy badge says
    """
    config = make_config(
        tmp_path,
        correction_enabled=True,
        correction_provider=provider,
        correction_model="m",
        ollama_url=url,
    )

    spec = _engines(config).proofread_spec(config)

    assert spec.online is online


@pytest.mark.parametrize(
    ("place", "model", "self_hosted", "online"),
    [
        # This computer, the Windows PC behind WSL and the school's own server: a downloaded
        # model stays there, a cloud model and a provider of its own do not.
        (ServerPlace.THIS_COMPUTER, "qwen3.5:9b", True, False),
        (ServerPlace.THIS_COMPUTER, "gpt-oss:120b-cloud", True, True),
        (ServerPlace.THIS_COMPUTER, "qwen3.5:9b", False, True),
        (ServerPlace.WINDOWS_HOST, "qwen3.5:9b", True, False),
        (ServerPlace.WINDOWS_HOST, "gpt-oss:120b-cloud", True, True),
        (ServerPlace.PRIVATE_NETWORK, "qwen3.5:9b", True, False),
        (ServerPlace.PRIVATE_NETWORK, "gpt-oss:120b-cloud", True, True),
        # A server on the internet takes the text away, whatever the model.
        (ServerPlace.PUBLIC, "qwen3.5:9b", True, True),
        (ServerPlace.PUBLIC, "gpt-oss:120b-cloud", True, True),
        (ServerPlace.PUBLIC, "qwen3.5:9b", False, True),
    ],
)
def test_the_badge_and_the_run_tries_agree_on_every_place(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    place: ServerPlace,
    model: str,
    self_hosted: bool,
    online: bool,
) -> None:
    """
    Given  a server at each place (this computer, the Windows PC behind WSL, the school's own
           network, the internet), a downloaded model or a cloud tag, and a provider that does
           or does not declare itself self-hosted
    When   the privacy badge and the run's own spec are worked out from the same address
    Then   both say the same thing, so a teacher is never shown "stays here" for a step that is
           sent out, nor asked to wait for tries that will never come
    """
    from teachers_teammate.application.data_flow import DataFlowService  # noqa: PLC0415
    from teachers_teammate.domain.data_location import DataLocation  # noqa: PLC0415
    from teachers_teammate.domain.stages import Stage  # noqa: PLC0415
    from teachers_teammate.domain.providers import provider_info  # noqa: PLC0415

    info = ProviderInfo(
        name="ownserver",
        display_name="Own server",
        default_model="own:1b",
        self_hosted=self_hosted,
    )
    _fake_provider(monkeypatch, "ownserver", info)
    config = make_config(
        tmp_path,
        correction_enabled=True,
        correction_provider="ownserver",
        correction_model=model,
        ollama_url=_PLACE_URLS[place],
    )
    locate_at = _server_at(place)

    badge = DataFlowService(
        provider_info=provider_info,
        locate=locate_at,
        effective_model=lambda _provider, model: model,
    )
    correction = badge.describe_data_flow(config).stage(Stage.CORRECTION)
    assert correction is not None
    assert (correction.location.location is DataLocation.ONLINE) is online

    spec = _engines(config, locate=locate_at).proofread_spec(config)

    assert spec.online is online


@pytest.mark.parametrize(
    ("info", "expected_online"),
    [
        (
            ProviderInfo(
                name="ownserver",
                display_name="Own server",
                default_model="own:1b",
                self_hosted=True,
            ),
            False,
        ),
        (ProviderInfo(name="ownserver", display_name="Vendor", default_model="own:1b"), True),
    ],
)
def test_the_privacy_badge_and_the_number_of_tries_agree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, info: ProviderInfo, expected_online: bool
) -> None:
    """
    Given  a provider module that declares itself self-hosted, and one that does not, both
           pointed at a local Ollama URL
    When   the privacy badge and the spec of the run are worked out
    Then   both say the same thing: a self-hosted provider is local and gets the local tries, a
           provider that does not declare it is online and gets one
    """
    from teachers_teammate.application.data_flow import llm_location  # noqa: PLC0415
    from teachers_teammate.domain.data_location import DataLocation  # noqa: PLC0415
    from teachers_teammate.domain.providers import provider_info  # noqa: PLC0415

    _fake_provider(monkeypatch, "ownserver", info)
    url = "http://127.0.0.1:11434"
    config = make_config(
        tmp_path, correction_provider="ownserver", correction_model="m", ollama_url=url
    )

    where = llm_location("ownserver", "m", url, provider_info, locate)
    spec = _engines(config).proofread_spec(config)

    assert (where.location is DataLocation.ONLINE) is expected_online
    assert spec.online is expected_online


# ── the connection a step asks ──────────────────────────────────────────────


def test_the_resolved_window_reaches_the_correction_request(tmp_path: Path) -> None:
    """
    Given  a computer whose graphics card is known and an Ollama writing model
    When   the proofreading step is built
    Then   the port the exchange asks carries the resolved proofreading window
    """
    config = _config(tmp_path, "http://127.0.0.1:11434", correction_model="qwen3:4b")

    corrector = _corrector(config, hardware=_hardware())

    windows = _windows(config, hardware=_hardware())
    assert isinstance(corrector, ChunkingCorrector)
    port = corrector.inner.exchange._port
    assert isinstance(port, OllamaPort)
    budget = port.window()
    assert budget is not None
    assert budget.num_ctx == windows.proofreading
    assert windows.proofreading >= 8192


def test_the_resolved_window_reaches_the_evaluator(tmp_path: Path) -> None:
    """
    Given  the same computer and an enabled content review that uses another model
    When   the review is built
    Then   the port it asks carries the resolved evaluation window
    """
    config = _config(
        tmp_path,
        "http://127.0.0.1:11434",
        correction_model="qwen3:4b",
        evaluation_enabled=True,
        evaluate_provider="ollama",
        evaluate_model="gemma4:12b",
    )
    built = _engines(config, hardware=_hardware())

    evaluator = built.reviewer(built.review_spec(config))

    windows = _windows(config, hardware=_hardware())
    port = evaluator._port
    assert isinstance(port, OllamaPort)
    budget = port.window()
    assert budget is not None
    assert budget.num_ctx == windows.evaluation


def test_a_local_corrector_runs_the_exchange_on_the_local_server(tmp_path: Path) -> None:
    """
    Given  a config with an Ollama proofreading provider
    When   the proofreading step is built
    Then   the exchange runs on an Ollama port with the run's window and the OCR timeout, and
           the chunking decorator wraps it so a long text goes out in pieces
    """
    config = _config(tmp_path, "http://127.0.0.1:11434", ocr_timeout=90)

    corrector = _corrector(config)

    assert isinstance(corrector, ChunkingCorrector)
    assert isinstance(corrector.inner, ExchangeCorrector)
    port = corrector.inner.exchange._port
    assert isinstance(port, OllamaPort)
    assert port.window().num_ctx == _windows(config).proofreading
    assert port._timeout == 90.0


def test_an_online_corrector_runs_the_exchange_on_the_provider(tmp_path: Path) -> None:
    """
    Given  a config with an online proofreading provider, whose window fits any text
    When   the proofreading step is built
    Then   the exchange runs unwrapped on a LangChain port with the provider's strict schema
    """
    config = _config(
        tmp_path,
        "http://127.0.0.1:11434",
        correction_provider="openai",
        correction_model="gpt-4o-mini",
    )

    corrector = _corrector(config, factory=PipelineComponentFactory(build_llm=MagicMock()))

    assert isinstance(corrector, ExchangeCorrector)
    assert not isinstance(corrector, ChunkingCorrector)
    port = corrector.exchange._port
    assert isinstance(port, LangChainPort)
    assert port._strict is True


def test_a_provider_without_a_strict_schema_is_asked_without_one(tmp_path: Path) -> None:
    """
    Given  a config with an online provider that has no strict structured output
    When   the proofreading step is built
    Then   the LangChain port is not strict, so the provider's own mechanism is used
    """
    config = _config(
        tmp_path,
        "http://127.0.0.1:11434",
        correction_provider="anthropic",
        correction_model="claude-sonnet-4-5",
    )

    corrector = _corrector(config, factory=PipelineComponentFactory(build_llm=MagicMock()))

    port = corrector.exchange._port
    assert isinstance(port, LangChainPort)
    assert port._strict is False


@pytest.mark.parametrize(
    ("provider", "model", "url", "tries"),
    [
        ("ollama", "gemma4:e4b", "http://127.0.0.1:11434", 2),
        ("ollama", "gemma4:e4b", "http://school-server:11434", 2),
        ("ollama", "gpt-oss:120b-cloud", "http://127.0.0.1:11434", 1),
        ("ollama", "gemma4:e4b", "https://ollama.com", 1),
        ("openai", "gpt-4o", "http://127.0.0.1:11434", 1),
    ],
)
def test_only_a_model_that_is_not_billed_is_asked_again_after_a_cut_off(
    tmp_path: Path, provider: str, model: str, url: str, tries: int
) -> None:
    """
    Given  proofreading on a local model, the school's server, an Ollama cloud model, Ollama's
           hosted API and an online provider
    When   the proofreading step is built
    Then   only the first two are asked again after a cut-off answer; the others are billed
    """
    config = _config(tmp_path, url, correction_provider=provider, correction_model=model)

    corrector = _corrector(config, factory=PipelineComponentFactory(build_llm=MagicMock()))

    inner = corrector.inner if isinstance(corrector, ChunkingCorrector) else corrector
    assert isinstance(inner, ExchangeCorrector)
    assert inner.exchange._runner._cut_off_tries == tries


def test_the_request_profile_reaches_every_kind_of_corrector(tmp_path: Path) -> None:
    """
    Given  a catalog model proofread locally and an online model
    When   the proofreading step is built for each path
    Then   both exchanges receive the model's profile, and the online model is built at the
           temperature of its first step
    """
    llm = MagicMock()
    factory = PipelineComponentFactory(build_llm=llm)
    local = _config(tmp_path, "http://127.0.0.1:11434", correction_model="gemma4:e4b")
    online = _config(
        tmp_path,
        "http://127.0.0.1:11434",
        correction_provider="openai",
        correction_model="gpt-4o",
    )

    local_corrector = _corrector(local, factory=factory)
    online_corrector = _corrector(online, factory=factory)

    assert isinstance(local_corrector, ChunkingCorrector)
    assert local_corrector.inner._spec.profile == request_profile("gemma4:e4b", "ollama")
    assert online_corrector._spec.profile == request_profile("gpt-4o", "openai")
    assert (
        llm.call_args.kwargs["temperature"]
        == request_profile("gpt-4o", "openai").review_temperature
    )


def test_the_teacher_settings_reach_the_exchange(tmp_path: Path) -> None:
    """
    Given  a config with a level, an explanation language, notes and corrections only
    When   the proofreading step is built and asked for its context
    Then   all four arrive in the context the exchange sends its requests with
    """
    config = _config(
        tmp_path,
        "http://127.0.0.1:11434",
        correction_level="B2",
        explanation_language="German",
        correction_notes="Year 9, second foreign language.",
        correction_output="text",
    )

    corrector = _corrector(config)

    assert isinstance(corrector, ChunkingCorrector)
    inner = corrector.inner
    assert isinstance(inner, ExchangeCorrector)
    context = inner._context("English", "plain")
    assert context.level == "B2"
    assert context.explanation_language == "German"
    assert context.teacher_notes == "Year 9, second foreign language."
    assert context.corrections_only is True


# ── the reader ────────────────────────────────────────────────────────────────


def _reading_engines(refusal: str, reader: FakePageReader, preparer: FakePagePreparer):
    """Return engines whose page ports are fakes, and whose privacy rule answers *refusal*."""
    built: list[ReadSpec] = []

    def build(spec: ReadSpec) -> FakePageReader:
        built.append(spec)
        return reader

    engines = TextEngines(
        connections=MagicMock(),
        online=lambda _provider, _model: False,
        notation=OcrOutputPostprocessor(),
        windows=RunWindows(proofreading=4096, evaluation=4096),
        sinks=EngineSinks(reporter=MagicMock()),
        pages=PagePorts(
            preparer=preparer,
            readers={ENGINE_OLLAMA: build, ENGINE_PPOCR: build},
            refusal=lambda _spec: refusal,
        ),
    )
    return engines, built


def test_the_reader_meets_the_privacy_rule_before_any_reader_is_built() -> None:
    """
    Given  engines whose privacy rule refuses reading pages with the spec's model
    When   the engines are asked for a reader
    Then   the refusal is raised with its reason, and no reader was built
    """
    engines, built = _reading_engines("online", FakePageReader(), FakePagePreparer())

    with pytest.raises(OnlineOcrNotAllowedError, match="online"):
        engines.reader(ReadSpec(engine="ollama", model="vision:cloud", language="English"))

    assert built == []


def test_the_reader_prepares_and_reads_as_the_spec_asks(tmp_path: Path) -> None:
    """
    Given  engines whose privacy rule allows the spec, and a spec with a recipe and a language
    When   the reader prepares one page and reads it
    Then   the page is prepared by the spec's recipe and read in the spec's language
    """
    reader, preparer = FakePageReader(texts=("Hallo Welt",)), FakePagePreparer()
    engines, built = _reading_engines("", reader, preparer)
    recipe = PreparationRecipe(method=PreprocessMethod.AUTO, engine="ppocr")
    spec = ReadSpec(engine="ppocr", recipe=recipe, language="German")
    page = tmp_path / "page.png"

    reading = engines.reader(spec)
    read = reading.read_pages([reading.prepare(page).path])

    assert built == [spec]
    assert preparer.calls == [(page, recipe)]
    assert reader.calls == [(page, "German")]
    assert read.text.source == "Hallo Welt"


def test_engines_without_page_ports_read_no_pages() -> None:
    """
    Given  engines built without page ports, as the evaluation tools build them
    When   they are asked for a reader
    Then   they refuse instead of reading with a reader nobody chose
    """
    engines = TextEngines(
        connections=MagicMock(),
        online=lambda _provider, _model: False,
        notation=OcrOutputPostprocessor(),
        windows=RunWindows(proofreading=4096, evaluation=4096),
        sinks=EngineSinks(reporter=MagicMock()),
        pages=None,
    )

    with pytest.raises(RuntimeError, match="read no pages"):
        engines.reader(ReadSpec(engine="ppocr", language="English"))
