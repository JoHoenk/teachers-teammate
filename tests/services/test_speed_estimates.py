"""Unit tests for teachers_teammate.application.speed_estimates."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import dataclasses
import threading
from pathlib import Path
from typing import cast
from unittest.mock import MagicMock

import pytest

from .._places import locate
from teachers_teammate.application.ollama_server import OllamaServerService
from teachers_teammate.application.speed_estimates import (
    CLASS_SET_FILES,
    CLASS_SET_PAGES,
    MeasuringConditions,
    SpeedChoices,
    SpeedEstimateService,
    SpeedSource,
)
from teachers_teammate.application.ports import OllamaServer
from teachers_teammate.domain.context_budget import BASE_NUM_CTX
from teachers_teammate.domain.ollama_snapshot import InstalledModel, ServerSnapshot
from teachers_teammate.domain.hardware_profile import (
    HardwareDetection,
    DetectionReason,
    HardwareProfile,
)
from teachers_teammate.domain.model_catalog import request_profile
from teachers_teammate.domain.providers import OLLAMA_PROVIDER
from teachers_teammate.domain.system_facts import ServerFacts
from teachers_teammate.domain.performance_estimate import (
    AnswerLength,
    ModelSpeed,
    ProbeResult,
    SpeedBand,
    SpeedStep,
    StepOutcome,
    StepResult,
    TYPICAL_PAGE_WORDS,
    TimeRange,
    proofreading_time,
)
from teachers_teammate.domain.proofreading.result import StepName
from teachers_teammate.infrastructure.ollama_client import OllamaClient
from teachers_teammate.infrastructure.ollama_server_client import OllamaServerClient
from teachers_teammate.infrastructure.ollama_request import ChatStats
from teachers_teammate.application.engines import exchange_cost
from teachers_teammate.infrastructure.performance_probe import PerformanceProbe
from teachers_teammate.domain.speed_records import (
    RunSample,
    SampleKey,
    SpeedKey,
    SpeedRecord,
    StepRecord,
)
from teachers_teammate.infrastructure.speed_store import SampleStore, SpeedStore

from tests.fakes.fake_ollama import FakeOllama
from tests.fakes.fake_ollama_program import FakeOllamaProgram
from tests.fakes.fake_ollama_server import FakeOllamaServer, service_over, snapshot_of
from tests.fakes.fake_server_discovery import FakeServerDiscovery

_URL = "http://127.0.0.1:11434"


def _clock() -> str:
    """Return a fixed stamp: when a measurement was taken is a value of one test only."""
    return "2026-11-13T10:00:00+00:00"


def _speed(*, write_tps: float = 100.0, on_card: float | None = 0.8) -> ModelSpeed:
    """Return a measured speed of 1000 tokens read and *write_tps* written per second."""
    return ModelSpeed(
        read_tps=1000.0,
        write_tps=write_tps,
        load_s=3.0,
        on_card=on_card,
        image_tokens=1500,
        chars_per_token=4.2,
    )


def _hardware(*, gpu: str | None = "AMD Radeon RX 9070 XT") -> HardwareDetection:
    """Return a detection of a computer with (or without) a graphics card."""
    return HardwareDetection(
        profile=HardwareProfile.CARD_16GB,
        reason=DetectionReason.GPU_DETECTED if gpu else DetectionReason.NO_GPU_FOUND,
        gpu_name=gpu,
        memory_gb=16.0 if gpu else None,
    )


def _effective_model(provider: str, model: str) -> str:
    """Resolve a model the way the provider service does when nothing is left to fill in."""
    return model or f"{provider}-default"


def _plugged_in() -> bool | None:
    """Report the computer as plugged in, so a measured record is not marked as throttled."""
    return False


def _choices(
    *,
    reading_model: str = "glm-ocr:q8_0",
    writing_model: str = "gemma4:e4b",
    review_model: str = "",
    language: str = "English",
    num_ctx: int = BASE_NUM_CTX,
    ollama_url: str = _URL,
) -> SpeedChoices:
    """Return the choices of a page that reads and proofreads on Ollama."""
    return SpeedChoices(
        ollama_url=ollama_url,
        reading_model=reading_model,
        writing_model=writing_model,
        review_model=review_model,
        language=language,
        num_ctx=num_ctx,
    )


def _record(  # noqa: PLR0913  # a record is many independent facts, all keyword-only
    *,
    tag: str = "gemma4:e4b",
    digest: str = "sha256:aaa",
    version: str = "0.40.15",
    gpu: str = "AMD Radeon RX 9070 XT",
    steps: tuple[StepRecord, ...] | None = None,
    measured_at: str = "2026-11-13T10:00:00+00:00",
    shared: bool = False,
    swaps: bool = False,
    on_battery: bool | None = False,
) -> SpeedRecord:
    """Return a stored measurement of *tag*."""
    return SpeedRecord(
        key=SpeedKey(server=_URL, tag=tag, digest=digest, ollama_version=version, gpu=gpu),
        measured_at=measured_at,
        steps=steps
        if steps is not None
        else (
            StepRecord(SpeedStep.PROOFREADING, StepOutcome.MEASURED, speed=_speed()),
            StepRecord(SpeedStep.READING, StepOutcome.MEASURED, speed=_speed()),
        ),
        on_battery=on_battery,
        shared=shared,
        swaps=swaps,
    )


def _sample(
    *,
    read_tps: float = 1000.0,
    write_tps: float = 100.0,
    load_s: float = 0.0,
    image_tokens: int = 0,
    answer_tokens: int = 1000,
    words: int = TYPICAL_PAGE_WORDS,
    at: str = "2026-11-13T10:00:00+00:00",
) -> RunSample:
    """Return one sample of a run: a page read, or a document proofread."""
    return RunSample(
        read_tps=read_tps,
        write_tps=write_tps,
        load_s=load_s,
        image_tokens=image_tokens,
        answer_tokens=answer_tokens,
        words=words,
        pieces=1,
        at=at,
    )


def _answer(tokens: int) -> AnswerLength:
    """Return an answer length of *tokens* with no spread, as a run that measured exactly that."""
    return AnswerLength(low=tokens, typical=tokens, high=tokens)


def _add_samples(
    samples: SampleStore,
    step: SpeedStep,
    values: Sequence[RunSample],
    *,
    tag: str = "gemma4:e4b",
    mode: str = "exchange",
) -> None:
    """Store *values* as samples of *tag* for *step*."""
    for sample in values:
        samples.add(SampleKey(server=_URL, tag=tag, step=step, mode=mode), sample)


def _exchange_time(
    answer: AnswerLength | None = None,
    *,
    corrections_only: bool = False,
    chars_per_token: float | None = None,
    words: int = TYPICAL_PAGE_WORDS,
) -> TimeRange:
    """Return the estimate the panel makes for the default writing model.

    The steps are the ones a run of that model sends: step ① alone for corrections only, and
    step ③ only when the model's profile has an unclear check.  *chars_per_token* is the rate
    the speed came with: a stored measurement carries one, a sample does not.
    """
    profile = request_profile("gemma4:e4b", OLLAMA_PROVIDER)
    if corrections_only:
        steps: tuple[StepName, ...] = ("correct",)
    elif profile.unclear_check:
        steps = ("correct", "explain", "unclear")
    else:
        steps = ("correct", "explain")
    return proofreading_time(
        ModelSpeed(read_tps=1000.0, write_tps=100.0, chars_per_token=chars_per_token),
        words,
        exchange_cost(profile.exchange.value),
        steps,
        answer=answer,
    )


def _server(facts: ServerFacts | None = None) -> FakeOllamaServer:
    """Return a server that answers the facts a test scripted."""
    facts = facts if facts is not None else ServerFacts()
    return FakeOllamaServer(answer=snapshot_of(facts.version, facts.digests))


class _FakeClient:
    """A stand-in for the client the probe drives; a fake probe never uses it."""


def _client_factory(
    url: str,
    *,
    cancel_event: threading.Event | None = None,
    timeout: float | None = None,
    stats_sink: Callable[[str, ChatStats], None] | None = None,
) -> object:
    """Return the client the probe of a speed test drives; a fake probe never reads it."""
    _ = url, cancel_event, timeout, stats_sink
    return _FakeClient()


def _no_probe_built(*_args: object, **_kwargs: object) -> PerformanceProbe:
    """Fail a test that measures the machine without a probe of its own."""
    raise AssertionError("this test uses no probe")


class _FakeProbe:
    """A stand-in for :class:`PerformanceProbe` that returns a scripted result."""

    def __init__(self, result: ProbeResult) -> None:
        self.result = result
        self.requests: list[object] = []

    def run(self, request: object) -> ProbeResult:
        """Record the request and return the scripted result."""
        self.requests.append(request)
        return self.result


def _service(
    tmp_path: Path,
    *,
    facts: ServerFacts | None = None,
    probe: _FakeProbe | None = None,
    samples: SampleStore | None = None,
    server: FakeOllamaServer | None = None,
) -> tuple[SpeedEstimateService, SpeedStore, OllamaServerService]:
    """Return a service over a temporary store, with a fake server and the real server service.

    Both stores live under *tmp_path*, so a test never reads the samples of the machine it runs
    on.  The third answer is the service that keeps what the server said, as the app builds it.
    """
    store = SpeedStore(tmp_path / "measurements.json")
    servers = service_over(server if server is not None else _server(facts))
    if facts is not None:
        # What the app holds once it looked at the server, which the summary reads.
        servers.hold(_URL, snapshot_of(facts.version, facts.digests), generation=0)
    service = SpeedEstimateService(
        effective_model=_effective_model,
        ollama=servers,
        client_factory=_client_factory,
        store=store,
        samples=samples if samples is not None else SampleStore(tmp_path / "samples.json"),
        probe_factory=(
            (lambda *_a, **_k: cast(PerformanceProbe, probe))
            if probe is not None
            else _no_probe_built
        ),
        conditions=MeasuringConditions(now=_clock, on_battery=_plugged_in),
    )
    return service, store, servers


def _real_probe_service(tmp_path: Path) -> SpeedEstimateService:
    """Return a service that measures with the app's own probe and client.

    Only the stores live under *tmp_path*: the requests are the ones the app really sends, so a
    test sees what the server is asked.
    """
    return SpeedEstimateService(
        effective_model=_effective_model,
        ollama=OllamaServerService(
            server=OllamaServerClient(OllamaClient),
            program=FakeOllamaProgram(found=False),
            discovery=FakeServerDiscovery(),
            locate=locate,
        ),
        client_factory=OllamaClient,
        store=SpeedStore(tmp_path / "measurements.json"),
        samples=SampleStore(tmp_path / "samples.json"),
        probe_factory=lambda client, **kwargs: PerformanceProbe(
            client, model_store=MagicMock(), **kwargs
        ),
        conditions=MeasuringConditions(now=_clock, on_battery=_plugged_in),
    )


# ── the choices ────────────────────────────────────────────────────────────


def test_choices_name_the_models_a_run_would_use() -> None:
    """
    Given  settings whose model fields are empty
    When   SpeedChoices.from_settings() resolves them
    Then   the models a run would use are named, not the empty fields
    """
    settings = {
        "ollama_url": _URL,
        "ocr_engine": "ollama",
        "ocr_model": "glm-ocr:q8_0",
        "correction_provider": "ollama",
        "correction_model": "",
        "evaluate_provider": "ollama",
        "evaluate_model": "",
        "language": "German",
    }

    choices = SpeedChoices.from_settings(settings, effective_model=lambda p, _m: f"{p}-default")

    assert choices.writing_model == "ollama-default"
    assert choices.review_model == "ollama-default"
    assert choices.reading_model == "glm-ocr:q8_0"
    assert choices.language == "German"


def test_choices_leave_out_a_step_that_does_not_run_on_ollama() -> None:
    """
    Given  settings whose proofreading runs at an online service
    When   SpeedChoices.from_settings() resolves them
    Then   the proofreading model is empty, because there is nothing on this computer to measure
    """
    settings = {
        "ocr_engine": "ppocr",
        "correction_provider": "mistral",
        "correction_model": "mistral-large-latest",
        "evaluate_provider": "ollama",
        "evaluate_model": "gemma4:e4b",
    }

    choices = SpeedChoices.from_settings(settings, effective_model=lambda _p, model: model)

    assert choices.reading_model == ""
    assert choices.writing_model == ""
    assert choices.review_model == "gemma4:e4b"


def test_choices_list_each_model_once() -> None:
    """
    Given  choices whose review model is the proofreading model
    When   the models are listed
    Then   the model appears once
    """
    choices = _choices(review_model="gemma4:e4b")

    assert choices.models() == ("glm-ocr:q8_0", "gemma4:e4b")


def test_choices_of_a_run_leave_out_the_steps_that_are_switched_off(tmp_path: Path) -> None:
    """
    Given  a run that only recognises text (proofreading and review switched off)
    When   SpeedChoices.from_config() resolves it
    Then   only the reading model is named, so the time left is not charged for the other steps
    """
    from tests.conftest import make_config  # noqa: PLC0415

    config = make_config(
        tmp_path,
        ocr_engine="ollama",
        ocr_model="glm-ocr:q8_0",
        recognition_enabled=True,
        correction_enabled=False,
        correction_provider="ollama",
        evaluation_enabled=False,
        evaluate_provider="ollama",
    )

    choices = SpeedChoices.from_config(config, effective_model=lambda _p, m: m or "default")

    assert choices.reading_model == "glm-ocr:q8_0"
    assert choices.writing_model == ""
    assert choices.review_model == ""


def test_choices_of_a_run_without_recognition_have_no_reading_model(tmp_path: Path) -> None:
    """
    Given  a run with text recognition switched off and proofreading on
    When   SpeedChoices.from_config() resolves it
    Then   the reading model is empty and the proofreading model is named
    """
    from tests.conftest import make_config  # noqa: PLC0415

    config = make_config(
        tmp_path,
        ocr_engine="ollama",
        ocr_model="glm-ocr:q8_0",
        recognition_enabled=False,
        correction_enabled=True,
        correction_provider="ollama",
        correction_model="gemma4:e4b",
    )

    choices = SpeedChoices.from_config(config, effective_model=lambda _p, m: m or "default")

    assert choices.reading_model == ""
    assert choices.writing_model == "gemma4:e4b"


def test_choices_carry_the_proofreading_output_mode() -> None:
    """
    Given  settings that ask for corrections only, and settings with a typo in the mode
    When   SpeedChoices.from_settings() resolves them
    Then   the first says "text" and the second falls back to "review", as everywhere else
    """
    text = SpeedChoices.from_settings(
        {"correction_output": "text"}, effective_model=lambda _p, m: m
    )
    typo = SpeedChoices.from_settings(
        {"correction_output": "texxt"}, effective_model=lambda _p, m: m
    )

    assert text.correction_output == "text"
    assert typo.correction_output == "review"


# ── the test ───────────────────────────────────────────────────────────────


def test_the_test_stores_one_record_per_model(tmp_path: Path) -> None:
    """
    Given  a probe that measured a reading and a writing model
    When   the speed test runs
    Then   each model has its own record, keyed by its digest and the card
    """
    facts = ServerFacts(
        version="0.40.15",
        digests={"glm-ocr:q8_0": "sha256:ocr", "gemma4:e4b": "sha256:write"},
    )
    probe = _FakeProbe(
        ProbeResult(
            steps=(
                StepResult(SpeedStep.READING, "glm-ocr:q8_0", StepOutcome.MEASURED, _speed()),
                StepResult(SpeedStep.PROOFREADING, "gemma4:e4b", StepOutcome.MEASURED, _speed()),
            ),
            facts=facts,
        )
    )
    service, store, _server = _service(tmp_path, probe=probe)

    service.test_speed(_choices(), hardware=_hardware())

    records = {item.key.tag: item for item in store.records()}
    assert set(records) == {"glm-ocr:q8_0", "gemma4:e4b"}
    assert records["gemma4:e4b"].key.digest == "sha256:write"
    assert records["gemma4:e4b"].key.ollama_version == "0.40.15"
    assert records["gemma4:e4b"].key.gpu == "AMD Radeon RX 9070 XT"
    assert records["gemma4:e4b"].measured(SpeedStep.PROOFREADING) == _speed()


def test_the_test_sends_the_choices_to_the_probe(tmp_path: Path) -> None:
    """
    Given  choices with a language and a window
    When   the speed test runs
    Then   the probe is asked for exactly those models, that language and that window
    """
    probe = _FakeProbe(ProbeResult())
    service, _store, _server = _service(tmp_path, probe=probe)

    service.test_speed(_choices(language="French", num_ctx=4096))

    request = probe.requests[0]
    assert request.reading_model == "glm-ocr:q8_0"
    assert request.writing_model == "gemma4:e4b"
    assert request.language == "French"
    assert request.num_ctx == 4096


def test_a_test_that_measured_nothing_stores_nothing(tmp_path: Path) -> None:
    """
    Given  a probe that could not reach the server
    When   the speed test runs
    Then   the store stays empty
    """
    probe = _FakeProbe(ProbeResult(error="cannot connect to Ollama"))
    service, store, _server = _service(tmp_path, probe=probe)

    service.test_speed(_choices())

    assert store.records() == ()


def test_the_test_holds_the_answer_it_measured(tmp_path: Path) -> None:
    """
    Given  the app's own probe and client, over a server that answers
    When   the speed test runs
    Then   the server was asked for its models once before and once after the measuring, and
           the panel finds the records current, because both came from the last answer
    """
    with FakeOllama() as fake:
        fake.install("gemma4:e4b")
        choices = _choices(reading_model="", ollama_url=fake.url)
        service = _real_probe_service(tmp_path)

        service.test_speed(choices, hardware=_hardware())

        assert fake.paths().count("/api/tags") == 2
        summary = service.speed_summary(choices, hardware=_hardware())
        assert summary.out_of_date is False
        assert summary.step(SpeedStep.PROOFREADING) is not None


def test_a_last_answer_that_is_unreachable_keeps_the_one_held_before(tmp_path: Path) -> None:
    """
    Given  an answer the app holds, and a probe whose last request to the server failed
    When   the speed test runs
    Then   the answer held before is kept, so a failed look does not make every record stale
    """
    facts = ServerFacts(version="0.40.15", digests={"gemma4:e4b": "sha256:aaa"})
    before = ServerSnapshot(version="0.39.0")
    probe = _FakeProbe(
        ProbeResult(
            steps=(
                StepResult(SpeedStep.PROOFREADING, "gemma4:e4b", StepOutcome.MEASURED, _speed()),
            ),
            facts=facts,
            snapshot=ServerSnapshot(unreachable="✗ Cannot reach Ollama"),
        )
    )
    service, _store, servers = _service(tmp_path, facts=facts, probe=probe)
    servers.hold(_URL, before, generation=servers.generation(_URL))

    service.test_speed(_choices(reading_model=""))

    assert servers.cached_snapshot(_URL) is before
    assert service.cached_server_facts(_URL) == before.facts()


def test_a_forget_while_the_test_runs_holds_nothing(tmp_path: Path) -> None:
    """
    Given  a pull that forgets the server while the probe is measuring
    When   the speed test comes back with the answer it measured
    Then   nothing is held, because that answer is older than the pull
    """
    result = ProbeResult(
        steps=(StepResult(SpeedStep.PROOFREADING, "gemma4:e4b", StepOutcome.MEASURED, _speed()),),
        snapshot=ServerSnapshot(version="0.40.15"),
    )

    class _ForgettingProbe(_FakeProbe):
        """A probe during which the server is pulled: what it measured is old news."""

        def __init__(self, scripted: ProbeResult) -> None:
            super().__init__(scripted)
            self.servers: OllamaServerService | None = None

        def run(self, request: object) -> ProbeResult:
            assert self.servers is not None
            self.servers.forget(_URL)
            return super().run(request)

    probe = _ForgettingProbe(result)
    service, _store, servers = _service(tmp_path, probe=probe)
    probe.servers = servers

    service.test_speed(_choices(reading_model=""))

    assert servers.cached_snapshot(_URL) is None
    assert service.cached_server_facts(_URL) is None


def test_a_stopped_test_stores_nothing(tmp_path: Path) -> None:
    """
    Given  a stop that was already requested
    When   the speed test runs
    Then   RunStoppedError comes out of the probe and the store stays empty
    """
    from teachers_teammate.exceptions import RunStoppedError  # noqa: PLC0415

    class _StoppingProbe:
        def run(self, _request: object) -> ProbeResult:
            raise RunStoppedError

    store = SpeedStore(tmp_path / "measurements.json")
    service = SpeedEstimateService(
        effective_model=_effective_model,
        ollama=service_over(_server()),
        client_factory=_client_factory,
        store=store,
        samples=SampleStore(tmp_path / "samples.json"),
        probe_factory=lambda *_a, **_k: cast(PerformanceProbe, _StoppingProbe()),
        conditions=MeasuringConditions(now=_clock, on_battery=_plugged_in),
    )
    event = threading.Event()
    event.set()

    with pytest.raises(RunStoppedError):
        service.test_speed(_choices(), cancel_event=event)

    assert store.records() == ()


def test_the_client_of_the_test_gets_the_stop_event(tmp_path: Path) -> None:
    """
    Given  a speed test started with a cancel event
    When   the service builds the client for the server
    Then   the client gets the same event, so a stop reaches a request that is waiting
    """
    seen: list[threading.Event | None] = []

    def client_factory(
        url: str,
        *,
        cancel_event: threading.Event | None = None,
        timeout: float | None = None,
        stats_sink: Callable[[str, ChatStats], None] | None = None,
    ) -> object:
        _ = url, timeout, stats_sink
        seen.append(cancel_event)
        return _FakeClient()

    service = SpeedEstimateService(
        effective_model=_effective_model,
        ollama=service_over(_server()),
        client_factory=client_factory,
        store=SpeedStore(tmp_path / "measurements.json"),
        samples=SampleStore(tmp_path / "samples.json"),
        probe_factory=lambda *_a, **_k: cast(PerformanceProbe, _FakeProbe(ProbeResult())),
        conditions=MeasuringConditions(now=_clock, on_battery=_plugged_in),
    )
    event = threading.Event()

    service.test_speed(_choices(), cancel_event=event)

    assert seen == [event]


def test_a_test_that_could_not_reach_the_server_stores_nothing(tmp_path: Path) -> None:
    """
    Given  a stored measurement and a test whose result carries an error
    When   the speed test runs
    Then   the stored measurement is unchanged and the empty server facts are not cached
    """
    probe = _FakeProbe(ProbeResult(error="Cannot connect to Ollama"))
    service, store, _server = _service(tmp_path, probe=probe)
    store.save(_record())

    result = service.test_speed(_choices())

    assert result.error
    assert len(store.records()) == 1
    assert service.cached_server_facts(_URL) is None


# ── the summary ────────────────────────────────────────────────────────────


def test_the_summary_reports_a_measured_step_per_page(tmp_path: Path) -> None:
    """
    Given  a stored measurement of the proofreading model
    When   the summary is asked for
    Then   the proofreading row carries a range of seconds per page and its band
    """
    service, store, _server = _service(tmp_path)
    store.save(
        _record(
            steps=(
                StepRecord(
                    SpeedStep.PROOFREADING, StepOutcome.MEASURED, speed=_speed(write_tps=1000.0)
                ),
            )
        )
    )

    summary = service.speed_summary(_choices(reading_model=""))

    row = summary.step(SpeedStep.PROOFREADING)
    assert row is not None
    assert row.model == "gemma4:e4b"
    assert row.source is SpeedSource.MEASURED
    assert row.per_page.low_s > 0
    assert row.per_page.high_s > row.per_page.low_s
    assert row.band is SpeedBand.FAST


def test_the_summary_has_no_row_for_a_step_that_was_not_measured(tmp_path: Path) -> None:
    """
    Given  a stored measurement of the writing model only
    When   the summary is asked for both steps
    Then   only the proofreading row is there
    """
    service, store, _server = _service(tmp_path)
    store.save(_record())

    summary = service.speed_summary(_choices())

    assert summary.step(SpeedStep.READING) is None
    assert summary.step(SpeedStep.PROOFREADING) is not None


def test_a_step_that_was_never_measured_keeps_a_row_with_its_expected_band(
    tmp_path: Path,
) -> None:
    """
    Given  a measurement of one writing model and a page that proofreads with another
    When   the summary is asked for
    Then   the unmeasured step has a row of its own, with the band the catalog expects here
    """
    service, store, _server = _service(tmp_path)
    store.save(_record())

    summary = service.speed_summary(
        _choices(reading_model="", writing_model="qwen3:4b"), hardware=_hardware()
    )

    assert summary.step(SpeedStep.PROOFREADING) is None
    missing = summary.unmeasured_step(SpeedStep.PROOFREADING)
    assert missing is not None
    assert missing.model == "qwen3:4b"
    assert missing.band is not None


def test_an_unmeasured_step_has_no_band_without_a_detection(tmp_path: Path) -> None:
    """
    Given  a page that proofreads with a model that was never measured here
    When   the summary is asked for without a hardware detection
    Then   the row is there but says nothing about the speed to expect
    """
    service, _store, _server = _service(tmp_path)

    summary = service.speed_summary(_choices(reading_model="", writing_model="qwen3:4b"))

    missing = summary.unmeasured_step(SpeedStep.PROOFREADING)
    assert missing is not None
    assert missing.band is None


def test_the_class_set_is_unknown_while_a_step_is_unmeasured(tmp_path: Path) -> None:
    """
    Given  a measurement of the writing model and a reading model that was never measured
    When   the summary is asked for both steps
    Then   there is no class set, because a sum that left the reading step out would promise
           a time that is too short
    """
    service, store, _server = _service(tmp_path)
    store.save(_record())

    summary = service.speed_summary(_choices())

    assert summary.step(SpeedStep.PROOFREADING) is not None
    assert summary.unmeasured_step(SpeedStep.READING) is not None
    assert summary.class_set is None


def test_a_review_that_shares_the_proofreading_model_has_its_own_row(tmp_path: Path) -> None:
    """
    Given  a stored measurement of the proofreading model and a review that names the same model
    When   the summary is asked for
    Then   the review row is there, from the same measurement
    """
    service, store, _server = _service(tmp_path)
    store.save(_record())

    summary = service.speed_summary(_choices(reading_model="", review_model="gemma4:e4b"))

    review = summary.step(SpeedStep.REVIEW)
    assert review is not None
    assert review.model == "gemma4:e4b"


def test_a_review_that_does_not_run_on_ollama_has_no_row(tmp_path: Path) -> None:
    """
    Given  a stored measurement of the proofreading model and a review at an online service
           (the choices name no review model)
    When   the summary is asked for
    Then   there is no review row, and the page time is the proofreading alone
    """
    service, store, _server = _service(tmp_path)
    store.save(_record())

    summary = service.speed_summary(_choices(reading_model="", review_model=""))

    assert summary.step(SpeedStep.REVIEW) is None
    proofreading = summary.step(SpeedStep.PROOFREADING)
    assert proofreading is not None
    assert summary.per_page == proofreading.per_page


def test_the_summary_reports_the_class_set(tmp_path: Path) -> None:
    """
    Given  a stored measurement of both models
    When   the summary is asked for
    Then   the class set is both steps over every file: its first page, then each further page
    """
    service, store, _server = _service(tmp_path)
    store.save(_record())
    store.save(
        _record(
            tag="glm-ocr:q8_0",
            steps=(StepRecord(SpeedStep.READING, StepOutcome.MEASURED, speed=_speed()),),
        )
    )

    summary = service.speed_summary(_choices())

    first, further = summary.per_page, summary.further_page
    assert first is not None and further is not None
    per_file = first.low_s + further.low_s * (CLASS_SET_PAGES - 1)
    assert summary.class_set.low_s == pytest.approx(per_file * CLASS_SET_FILES)


def test_a_further_page_of_a_file_costs_less_to_proofread_than_the_first(tmp_path: Path) -> None:
    """
    Given  a stored measurement of a reading and a writing model
    When   the summary is asked for
    Then   a further page reads like the first, but proofreads for less: the part of the answer
           paid once per text is on the first page only
    """
    service, store, _server = _service(tmp_path)
    store.save(_record())
    store.save(
        _record(
            tag="glm-ocr:q8_0",
            steps=(StepRecord(SpeedStep.READING, StepOutcome.MEASURED, speed=_speed()),),
        )
    )

    summary = service.speed_summary(_choices())

    reading = summary.step(SpeedStep.READING)
    proofreading = summary.step(SpeedStep.PROOFREADING)
    assert reading is not None and proofreading is not None
    assert reading.next_page == reading.per_page
    assert 0 < proofreading.next_page.low_s < proofreading.per_page.low_s
    assert 0 < proofreading.next_page.high_s < proofreading.per_page.high_s


def test_swapping_models_lengthen_the_class_set(tmp_path: Path) -> None:
    """
    Given  a measurement that found the models evicting each other
    When   the summary is asked for
    Then   the class set is longer than the same run without swapping
    """
    service, store, _server = _service(tmp_path)
    store.save(_record(swaps=True))
    swapping = service.speed_summary(_choices(reading_model="")).class_set

    store.save(_record(swaps=False))
    staying = service.speed_summary(_choices(reading_model="")).class_set

    assert swapping.low_s > staying.low_s


def test_the_summary_carries_the_date_and_the_flags(tmp_path: Path) -> None:
    """
    Given  a measurement taken on battery power while another model was loaded
    When   the summary is asked for
    Then   it carries the date, the battery flag and the shared flag
    """
    service, store, _server = _service(tmp_path)
    store.save(_record(shared=True, on_battery=True))

    summary = service.speed_summary(_choices())

    assert summary.measured_at == "2026-11-13T10:00:00+00:00"
    assert summary.on_battery is True
    assert summary.shared is True


def test_a_changed_digest_makes_the_summary_out_of_date(tmp_path: Path) -> None:
    """
    Given  a measurement of a model whose digest has since changed
    When   the summary is asked for with the current facts
    Then   it is marked out of date, so the panel can say so
    """
    service, store, client = _service(
        tmp_path, facts=ServerFacts(version="0.40.15", digests={"gemma4:e4b": "sha256:new"})
    )
    store.save(_record(digest="sha256:old"))

    summary = service.speed_summary(_choices(reading_model=""))

    assert summary.out_of_date is True
    assert summary.step(SpeedStep.PROOFREADING) is not None


def test_unknown_server_facts_do_not_mark_a_measurement_out_of_date(tmp_path: Path) -> None:
    """
    Given  a measurement and no cached server facts yet
    When   the summary is asked for
    Then   it is not marked out of date, because nothing says it is
    """
    service, store, _server = _service(tmp_path)
    store.save(_record())

    summary = service.speed_summary(_choices(reading_model=""))

    assert summary.out_of_date is False


def test_a_server_that_did_not_answer_makes_a_measurement_out_of_date(tmp_path: Path) -> None:
    """
    Given  a measurement, and a server whose latest answer is that it could not be reached
    When   the summary is asked for
    Then   it is marked out of date: nothing says the measured model is still there
    """
    port = _server()
    service, store, servers = _service(tmp_path, server=port)
    servers.hold(_URL, ServerSnapshot(unreachable="✗ Cannot connect to Ollama"), generation=0)
    store.save(_record())

    summary = service.speed_summary(_choices(reading_model=""))

    assert summary.out_of_date is True


def test_the_summary_never_contacts_the_server(tmp_path: Path) -> None:
    """
    Given  a service whose server was never asked
    When   the summary is asked for
    Then   the server is not asked either, so the GUI thread never waits
    """
    port = _server()
    service, store, _servers = _service(tmp_path, server=port)
    store.save(_record())

    service.speed_summary(_choices())

    assert port.calls == 0


def test_a_share_of_zero_on_a_computer_with_a_card_is_reported(tmp_path: Path) -> None:
    """
    Given  a measurement that found the model in main memory on a computer with a card
    When   the summary is asked for
    Then   it says the card was not used
    """
    service, store, _server = _service(tmp_path)
    store.save(
        _record(
            steps=(
                StepRecord(SpeedStep.PROOFREADING, StepOutcome.MEASURED, speed=_speed(on_card=0.0)),
            )
        )
    )

    summary = service.speed_summary(_choices(reading_model=""), hardware=_hardware())

    assert summary.card_not_used is True


def test_a_share_of_zero_without_a_card_is_not_reported(tmp_path: Path) -> None:
    """
    Given  a measurement that found the model in main memory on a computer without a card
    When   the summary is asked for
    Then   it says nothing about the card, because there is none to use
    """
    service, store, _server = _service(tmp_path)
    store.save(
        _record(
            steps=(
                StepRecord(SpeedStep.PROOFREADING, StepOutcome.MEASURED, speed=_speed(on_card=0.0)),
            )
        )
    )

    summary = service.speed_summary(_choices(reading_model=""), hardware=_hardware(gpu=None))

    assert summary.card_not_used is False


def test_a_step_that_hit_the_time_limit_is_reported(tmp_path: Path) -> None:
    """
    Given  a measurement whose reading step hit the test's time limit
    When   the summary is asked for
    Then   it says a step was too slow, and the row carries the server's message
    """
    service, store, _server = _service(tmp_path)
    store.save(
        _record(
            tag="glm-ocr:q8_0",
            steps=(
                StepRecord(
                    SpeedStep.READING,
                    StepOutcome.TOO_SLOW,
                    speed=_speed(),
                    message="the answer took longer than 90 s",
                ),
            ),
        )
    )

    summary = service.speed_summary(_choices(writing_model=""))

    assert summary.too_slow is True
    assert "90 s" in summary.step(SpeedStep.READING).message


def test_an_empty_store_gives_an_empty_summary(tmp_path: Path) -> None:
    """
    Given  a store with no measurement
    When   the summary is asked for
    Then   it has no rows and no class set, so the panel shows nothing rather than a guess
    """
    service, _store, _server = _service(tmp_path)

    summary = service.speed_summary(_choices())

    assert summary.steps == ()
    assert summary.class_set is None
    assert {item.step for item in summary.unmeasured} == {
        SpeedStep.READING,
        SpeedStep.PROOFREADING,
    }
    assert summary.measured_at == ""


# ── what real runs measured ────────────────────────────────────────────────


def test_three_samples_replace_the_exchange_answer_length(tmp_path: Path) -> None:
    """
    Given  two runs of two text lengths whose answers are shorter than the exchange's own figures,
           then a third
    When   the summary is asked for
    Then   the per-page range is the curve through the runs at the page's length, well below the
           exchange's figure, because the run knows this class's error level and no test can
    """
    samples = SampleStore(tmp_path / "samples.json")
    service, _store, _server = _service(tmp_path, samples=samples)
    short = [_sample(answer_tokens=800), _sample(answer_tokens=1300, words=500)]
    _add_samples(samples, SpeedStep.PROOFREADING, short)
    below = service.speed_summary(_choices(reading_model="")).step(SpeedStep.PROOFREADING)
    _add_samples(samples, SpeedStep.PROOFREADING, [_sample(answer_tokens=800)])
    at = service.speed_summary(_choices(reading_model="")).step(SpeedStep.PROOFREADING)

    assert below is not None
    assert at is not None
    assert below.sample_count == 2
    assert at.sample_count == 3
    # The line through 800 tokens at 250 words and 1300 at 500 is 300 + 2 per word: a page
    # answers with 800 tokens, not the exchange's 1650.
    assert at.per_page.typical_s == pytest.approx(_exchange_time(_answer(800)).typical_s)
    assert at.per_page.typical_s < below.per_page.typical_s


def test_before_samples_the_estimate_comes_from_the_exchange_cost_model(tmp_path: Path) -> None:
    """
    Given  a stored measurement and no samples at all
    When   the summary is asked for
    Then   the per-page range is the exchange's own figures: one request per step, the text read
           once by step ① and twice by step ②, and the three answers added up
    """
    service, store, _server = _service(tmp_path)
    store.save(_record())

    row = service.speed_summary(_choices(reading_model="")).step(SpeedStep.PROOFREADING)

    assert row is not None
    assert row.per_page.typical_s == pytest.approx(_exchange_time(chars_per_token=4.2).typical_s)


def test_a_text_of_its_own_length_is_estimated_with_that_length(tmp_path: Path) -> None:
    """
    Given  a stored measurement, no samples, and a text of 100 words the app knows
    When   the summary is asked for about that text and about a page
    Then   the short text is charged its fixed part plus its own words, well below a page
    """
    service, store, _server = _service(tmp_path)
    store.save(_record())

    short = service.speed_summary(_choices(reading_model=""), words=100).step(
        SpeedStep.PROOFREADING
    )
    page = service.speed_summary(_choices(reading_model="")).step(SpeedStep.PROOFREADING)

    assert short is not None
    assert page is not None
    assert short.per_page.typical_s == pytest.approx(
        _exchange_time(words=100, chars_per_token=4.2).typical_s
    )
    assert short.per_page.typical_s < page.per_page.typical_s


def test_the_samples_of_the_old_review_mode_are_ignored(tmp_path: Path) -> None:
    """
    Given  four samples of the one-request review, which measured another request's answer
    When   the summary is asked for
    Then   their rates count but their answer length does not: the exchange's figures apply
    """
    samples = SampleStore(tmp_path / "samples.json")
    service, _store, _server = _service(tmp_path, samples=samples)
    _add_samples(samples, SpeedStep.PROOFREADING, [_sample(answer_tokens=1000)] * 4, mode="review")

    row = service.speed_summary(_choices(reading_model="")).step(SpeedStep.PROOFREADING)

    assert row is not None
    assert row.sample_count == 4
    assert row.per_page.typical_s == pytest.approx(_exchange_time().typical_s)


def test_ten_samples_narrow_the_range_to_the_percentiles(tmp_path: Path) -> None:
    """
    Given  eight answers on one line and a ninth three times as long as its line
    When   the summary is asked for before and after a tenth quiet sample
    Then   the range still reaches the runaway at nine samples and no longer does at ten
    """
    on_line = [_sample(answer_tokens=1650), _sample(answer_tokens=2850, words=500)] * 4
    samples = SampleStore(tmp_path / "samples.json")
    service, _store, _server = _service(tmp_path, samples=samples)
    _add_samples(samples, SpeedStep.PROOFREADING, [*on_line, _sample(answer_tokens=4950)])
    nine = service.speed_summary(_choices(reading_model="")).step(SpeedStep.PROOFREADING)
    _add_samples(samples, SpeedStep.PROOFREADING, [_sample(answer_tokens=1650)])
    ten = service.speed_summary(_choices(reading_model="")).step(SpeedStep.PROOFREADING)

    assert nine is not None
    assert ten is not None
    assert nine.sample_count == 9
    assert ten.sample_count == 10
    assert ten.per_page.high_s < nine.per_page.high_s


def test_corrections_only_is_estimated_with_step_one_alone(tmp_path: Path) -> None:
    """
    Given  a measurement and no samples, and choices that ask for corrections only
    When   the summary is asked for under each setting
    Then   the corrections-only estimate is well below the full one: one request that reads the
           text once and writes the text, instead of three that read it four times
    """
    service, store, _server = _service(tmp_path)
    store.save(_record())

    full = service.speed_summary(_choices(reading_model="")).step(SpeedStep.PROOFREADING)
    only = service.speed_summary(
        dataclasses.replace(_choices(reading_model=""), correction_output="text")
    ).step(SpeedStep.PROOFREADING)

    assert full is not None
    assert only is not None
    assert only.per_page.typical_s < full.per_page.typical_s * 0.6


def test_corrections_only_uses_the_answer_length_its_own_samples_measured(
    tmp_path: Path,
) -> None:
    """
    Given  three corrections-only samples whose answers are twice the exchange's figure, and
           three full-run samples with much longer answers
    When   the summary is asked for with corrections only
    Then   the estimate follows the corrections-only samples, not the exchange's figure and not
           the full-run ones
    """
    samples = SampleStore(tmp_path / "samples.json")
    service, _store, _server = _service(tmp_path, samples=samples)
    _add_samples(
        samples,
        SpeedStep.PROOFREADING,
        [_sample(answer_tokens=1000), _sample(answer_tokens=1300, words=500), _sample()],
    )
    _add_samples(
        samples,
        SpeedStep.PROOFREADING,
        [
            _sample(answer_tokens=700),
            _sample(answer_tokens=900, words=500),
            _sample(answer_tokens=700),
        ],
        mode="text",
    )
    choices = dataclasses.replace(_choices(reading_model=""), correction_output="text")

    row = service.speed_summary(choices).step(SpeedStep.PROOFREADING)

    # 700 tokens at 250 words and 900 at 500 is 500 + 0.8 per word: a page answers with 700.
    expected = _exchange_time(_answer(700), corrections_only=True)
    assert row is not None
    assert row.per_page.typical_s == pytest.approx(expected.typical_s)


def test_a_full_run_ignores_the_samples_of_corrections_only(tmp_path: Path) -> None:
    """
    Given  only corrections-only samples (short answers) and choices that proofread in full
    When   the summary is asked for
    Then   the estimate keeps the exchange's own figures: one step's answer says nothing about
           the three steps' answers together
    """
    samples = SampleStore(tmp_path / "samples.json")
    service, _store, _server = _service(tmp_path, samples=samples)
    short = [_sample(answer_tokens=350), _sample(answer_tokens=450, words=500)] * 2
    _add_samples(samples, SpeedStep.PROOFREADING, short, mode="text")
    only_text = service.speed_summary(_choices(reading_model="")).step(SpeedStep.PROOFREADING)
    _add_samples(samples, SpeedStep.PROOFREADING, short)
    with_exchange = service.speed_summary(_choices(reading_model="")).step(SpeedStep.PROOFREADING)

    assert only_text is not None
    assert with_exchange is not None
    assert only_text.per_page.typical_s > with_exchange.per_page.typical_s


def test_the_rate_is_the_median_of_the_samples(tmp_path: Path) -> None:
    """
    Given  three samples of which one came from a server that was busy with something else
    When   the summary is asked for
    Then   the figure is the one the two quiet samples give, not the mean of all three
    """
    samples = SampleStore(tmp_path / "samples.json")
    service, _store, _server = _service(tmp_path, samples=samples)
    _add_samples(samples, SpeedStep.PROOFREADING, [_sample(), _sample(), _sample(write_tps=10.0)])
    busy = service.speed_summary(_choices(reading_model="")).step(SpeedStep.PROOFREADING)

    quiet_samples = SampleStore(tmp_path / "quiet.json")
    quiet_service, _store, _server = _service(tmp_path, samples=quiet_samples)
    _add_samples(quiet_samples, SpeedStep.PROOFREADING, [_sample(), _sample(), _sample()])
    quiet = quiet_service.speed_summary(_choices(reading_model="")).step(SpeedStep.PROOFREADING)

    assert busy is not None
    assert quiet is not None
    assert busy.per_page.typical_s == pytest.approx(quiet.per_page.typical_s)


def test_samples_win_over_a_stored_measurement(tmp_path: Path) -> None:
    """
    Given  a speed test that measured the writing model and samples of real runs that are slower
    When   the summary is asked for
    Then   the row reports the runs' figure and counts them, because that is what a run does
    """
    samples = SampleStore(tmp_path / "samples.json")
    service, store, _server = _service(tmp_path, samples=samples)
    store.save(
        _record(
            steps=(
                StepRecord(
                    SpeedStep.PROOFREADING, StepOutcome.MEASURED, speed=_speed(write_tps=1000.0)
                ),
            )
        )
    )
    tested = service.speed_summary(_choices(reading_model="")).step(SpeedStep.PROOFREADING)
    _add_samples(samples, SpeedStep.PROOFREADING, [_sample(), _sample(), _sample()])
    ran = service.speed_summary(_choices(reading_model="")).step(SpeedStep.PROOFREADING)

    assert tested is not None
    assert ran is not None
    assert tested.sample_count == 0
    assert ran.sample_count == 3
    assert ran.per_page.typical_s > tested.per_page.typical_s


def test_most_samples_paying_a_load_marks_the_models_as_swapping(tmp_path: Path) -> None:
    """
    Given  three samples of the review step of which two paid a model load
    When   the summary is asked for
    Then   it says the models evict each other, and how many seconds of loading a file pays
    """
    samples = SampleStore(tmp_path / "samples.json")
    service, _store, _server = _service(tmp_path, samples=samples)
    _add_samples(
        samples,
        SpeedStep.REVIEW,
        [_sample(load_s=3.0), _sample(load_s=3.0), _sample()],
        tag="qwen3:8b",
    )

    summary = service.speed_summary(_choices(reading_model="", review_model="qwen3:8b"))

    assert summary.swaps is True
    assert summary.swap_load_s == pytest.approx(3.0)


def test_a_minority_of_loads_does_not_mark_the_models_as_swapping(tmp_path: Path) -> None:
    """
    Given  three samples of the review step of which one paid a model load
    When   the summary is asked for
    Then   the models are not reported as evicting each other, because they mostly stay loaded
    """
    samples = SampleStore(tmp_path / "samples.json")
    service, _store, _server = _service(tmp_path, samples=samples)
    _add_samples(
        samples,
        SpeedStep.REVIEW,
        [_sample(load_s=3.0), _sample(), _sample()],
        tag="qwen3:8b",
    )

    summary = service.speed_summary(_choices(reading_model="", review_model="qwen3:8b"))

    assert summary.swaps is False
    assert summary.swap_load_s == 0.0


def test_the_summary_counts_the_documents_the_samples_came_from(tmp_path: Path) -> None:
    """
    Given  three samples of the proofreading step
    When   the summary is asked for
    Then   it counts three documents, so the panel can say where its figure comes from
    """
    samples = SampleStore(tmp_path / "samples.json")
    service, _store, _server = _service(tmp_path, samples=samples)
    _add_samples(samples, SpeedStep.PROOFREADING, [_sample(), _sample(), _sample()])

    summary = service.speed_summary(_choices(reading_model=""))

    assert summary.sample_count == 3
    assert summary.sample_pages is False


def test_the_summary_counts_pages_when_only_text_recognition_ran(tmp_path: Path) -> None:
    """
    Given  three samples of the reading step and none of the proofreading step
    When   the summary is asked for
    Then   it counts three pages, because no document went through the writing model
    """
    samples = SampleStore(tmp_path / "samples.json")
    service, _store, _server = _service(tmp_path, samples=samples)
    _add_samples(
        samples,
        SpeedStep.READING,
        [_sample(image_tokens=1500) for _ in range(3)],
        tag="glm-ocr:q8_0",
        mode="",
    )

    summary = service.speed_summary(_choices())

    assert summary.sample_count == 3
    assert summary.sample_pages is True


def test_the_summary_adds_up_the_steps_per_page(tmp_path: Path) -> None:
    """
    Given  a stored measurement of both models
    When   the summary is asked for
    Then   one page takes the sum of the rows, because a page pays every step in turn
    """
    service, store, _server = _service(tmp_path)
    store.save(_record())
    store.save(
        _record(
            tag="glm-ocr:q8_0",
            steps=(StepRecord(SpeedStep.READING, StepOutcome.MEASURED, speed=_speed()),),
        )
    )

    summary = service.speed_summary(_choices())

    assert summary.per_page is not None
    assert summary.per_page.low_s == pytest.approx(sum(row.per_page.low_s for row in summary.steps))
    assert summary.per_page.high_s == pytest.approx(
        sum(row.per_page.high_s for row in summary.steps)
    )


# ── the machine factor ─────────────────────────────────────────────────────


def test_the_machine_factor_compares_a_measured_model_with_its_reference(tmp_path: Path) -> None:
    """
    Given  a measurement of a catalogued model at half its reference speed
    When   the machine factor is asked for
    Then   it is about a half
    """
    from teachers_teammate.domain.model_catalog import find_spec  # noqa: PLC0415

    spec = find_spec("gemma4:e4b")
    assert spec is not None and spec.reference_speed is not None
    service, store, _server = _service(tmp_path)
    store.save(
        _record(
            steps=(
                StepRecord(
                    SpeedStep.PROOFREADING,
                    StepOutcome.MEASURED,
                    speed=_speed(write_tps=spec.reference_speed.write_tps / 2),
                ),
            )
        )
    )

    assert service.machine_factors(_URL).writing == pytest.approx(0.5)


def test_the_machine_factor_is_unknown_without_a_measurement(tmp_path: Path) -> None:
    """
    Given  a store with no measurement
    When   the machine factors are asked for
    Then   both are ``None``, so a caller cannot mistake them for "the same speed"
    """
    service, _store, _server = _service(tmp_path)

    factors = service.machine_factors(_URL)

    assert factors.writing is None
    assert factors.reading is None


def test_the_machine_factor_ignores_another_server(tmp_path: Path) -> None:
    """
    Given  a measurement taken on another server
    When   the machine factors are asked for this one
    Then   they are ``None``, because another machine's speed says nothing about this one
    """
    service, store, _server = _service(tmp_path)
    store.save(
        SpeedRecord(
            key=SpeedKey(server="http://192.168.1.20:11434", tag="gemma4:e4b"),
            measured_at="2026-11-13T10:00:00+00:00",
            steps=(StepRecord(SpeedStep.PROOFREADING, StepOutcome.MEASURED, speed=_speed()),),
        )
    )

    assert service.machine_factors(_URL).writing is None


def test_the_machine_factor_is_the_median_of_several_measured_models(tmp_path: Path) -> None:
    """
    Given  three measured models at half, half and a tenth of their reference speed
    When   the machine factors are asked for
    Then   the middle one counts, so one model that does not use the card well cannot move it
    """
    from teachers_teammate.domain.model_catalog import find_spec  # noqa: PLC0415

    service, store, _server = _service(tmp_path)
    for tag, share in (("qwen3:4b", 0.5), ("gemma4:e4b", 0.5), ("gemma4:12b", 0.1)):
        spec = find_spec(tag)
        assert spec is not None and spec.reference_speed is not None
        store.save(
            _record(
                tag=tag,
                steps=(
                    StepRecord(
                        SpeedStep.PROOFREADING,
                        StepOutcome.MEASURED,
                        speed=_speed(write_tps=spec.reference_speed.write_tps * share),
                    ),
                ),
            )
        )

    assert service.machine_factors(_URL).writing == pytest.approx(0.5)


def test_the_machine_factor_comes_from_real_runs_too(tmp_path: Path) -> None:
    """
    Given  samples of real runs of a catalogued model and no speed test
    When   the machine factors are asked for
    Then   the runs give the factor, because they are what a run does
    """
    from teachers_teammate.domain.model_catalog import find_spec  # noqa: PLC0415

    spec = find_spec("gemma4:e4b")
    assert spec is not None and spec.reference_speed is not None
    samples = SampleStore(tmp_path / "samples.json")
    service, _store, _server = _service(tmp_path, samples=samples)
    _add_samples(
        samples,
        SpeedStep.PROOFREADING,
        [_sample(write_tps=spec.reference_speed.write_tps / 2) for _ in range(3)],
    )

    assert service.machine_factors(_URL).writing == pytest.approx(0.5)


# ── one model at a time, for the model lists' tooltips ─────────────────────


def test_page_times_answer_for_the_measured_models_only(tmp_path: Path) -> None:
    """
    Given  a measurement of one proofreading model, with the server's facts known
    When   the page times of that model and of an unmeasured one are asked for
    Then   only the measured model gets a figure, and it is the time per page of its step
    """
    facts = ServerFacts(version="0.40.15", digests={"gemma4:e4b": "sha256:aaa"})
    service, store, _server = _service(tmp_path, facts=facts)
    store.save(_record())

    times = service.page_times(["gemma4:e4b", "qwen3:4b"], "general", _URL, hardware=_hardware())

    assert set(times) == {"gemma4:e4b"}
    assert times["gemma4:e4b"].low_s > 0
    assert times["gemma4:e4b"].high_s > times["gemma4:e4b"].low_s


def test_page_times_leave_out_a_measurement_that_no_longer_fits(tmp_path: Path) -> None:
    """
    Given  a measurement taken with another version of the model
    When   the page times are asked for with the server's current facts
    Then   the model is left out, because a figure that has moved on is worse than none
    """
    facts = ServerFacts(version="0.40.15", digests={"gemma4:e4b": "sha256:new"})
    service, store, _server = _service(tmp_path, facts=facts)
    store.save(_record(digest="sha256:old"))

    assert service.page_times(["gemma4:e4b"], "general", _URL, hardware=_hardware()) == {}


def test_page_times_use_the_reading_step_for_a_reading_model(tmp_path: Path) -> None:
    """
    Given  a measurement of a reading model
    When   its page time is asked for as a reading model
    Then   the figure comes from the reading step, which is the one that reads a page image
    """
    facts = ServerFacts(version="0.40.15", digests={"glm-ocr:q8_0": "sha256:aaa"})
    service, store, _server = _service(tmp_path, facts=facts)
    store.save(_record(tag="glm-ocr:q8_0"))

    times = service.page_times(["glm-ocr:q8_0"], "ocr", _URL, hardware=_hardware())

    assert times["glm-ocr:q8_0"].low_s > 0


def test_the_probe_is_told_whether_a_card_was_found(tmp_path: Path) -> None:
    """
    Given  a computer with a graphics card
    When   the speed test builds its probe
    Then   the probe knows a card was found, so a share of 0 can be reported
    """
    seen: dict[str, object] = {}

    def factory(_client: object, **kwargs: object) -> PerformanceProbe:
        seen.update(kwargs)
        return cast(PerformanceProbe, _FakeProbe(ProbeResult()))

    store = SpeedStore(tmp_path / "measurements.json")
    service = SpeedEstimateService(
        effective_model=_effective_model,
        ollama=service_over(_server()),
        client_factory=_client_factory,
        store=store,
        samples=SampleStore(tmp_path / "samples.json"),
        probe_factory=factory,
        conditions=MeasuringConditions(now=_clock, on_battery=_plugged_in),
    )

    service.test_speed(_choices(), hardware=_hardware())

    assert seen["gpu_found"] is True


def test_page_times_of_a_long_list_read_the_samples_once(tmp_path: Path, monkeypatch) -> None:
    """
    Given  a model list of twenty tags and samples for one of them
    When   the page times are asked for
    Then   the samples file is read once, not once per tag, and the sampled tag has its time
    """
    samples = SampleStore(tmp_path / "samples.json")
    service, _store, _server = _service(tmp_path, samples=samples)
    _add_samples(samples, SpeedStep.PROOFREADING, [_sample()] * 3)
    reads: list[int] = []
    original = samples.server_samples
    monkeypatch.setattr(samples, "server_samples", lambda url: reads.append(1) or original(url))
    monkeypatch.setattr(
        samples,
        "samples",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("one read per tag")),
    )
    tags = ["gemma4:e4b"] + [f"model{index}:7b" for index in range(19)]

    times = service.page_times(tags, "general", _URL)

    assert len(reads) == 1
    assert list(times) == ["gemma4:e4b"]
