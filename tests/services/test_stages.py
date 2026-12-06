"""The decisions of one run: its windows, its reading, its anonymizer, its scan places.

:class:`~teachers_teammate.application.run._stages.RunStages` decides what a run with these
settings does on this computer, over the ports it is handed; a test hands fakes in and holds each
rule to its answer, without a composition root and without a single adapter.
"""

from __future__ import annotations

from pathlib import Path
import threading
from typing import Any, cast
from unittest.mock import MagicMock

from hypothesis import given
import pytest

from teachers_teammate.application.ports import NameHider, PageReader
from teachers_teammate.application.run._parts import RunDependencies
from teachers_teammate.application.run._stages import RunStages
from teachers_teammate.config import Config, OcrConfig
from teachers_teammate.domain.anonymization import AnonymizerNotice, AnonymizerNoticeKind
from teachers_teammate.domain.engine_specs import ReadSpec
from teachers_teammate.domain.hardware_profile import (
    DetectionReason,
    HardwareDetection,
    HardwareProfile,
)
from teachers_teammate.domain.local_models import READER_MODELS
from teachers_teammate.domain.ocr_engines import engine_info
from teachers_teammate.domain.run_events import Remark
from teachers_teammate.exceptions import ProviderNotAvailableError
from teachers_teammate.messages import detail, personal_info_setup_failed
from tests._places import locate
from tests._properties import OCR_ENGINES
from tests.conftest import config_kwargs, make_config
from tests.fakes.fake_model_files import FakeModelFiles
from tests.fakes.fake_page_reader import FakePageReader
from tests.fakes.recorded_events import RecordedEvents

_UNUSED: Any = cast(Any, None)
"""The parts of a run these decisions never ask: the run's session builds them, not its stages."""


class _PlacesReader:
    """:class:`~teachers_teammate.application.ports.PageReader`'s builder, and what it was asked."""

    def __init__(self, reader: PageReader | None = None) -> None:
        #: The reader this builder hands out.
        self.reader = reader or FakePageReader()
        #: Every stop event it was built with, in the order asked.
        self.calls: list[threading.Event | None] = []

    def __call__(self, stop_event: threading.Event | None = None) -> PageReader:
        """Return the reader, and record the run's stop event."""
        self.calls.append(stop_event)
        return self.reader


class _Names:
    """Privacy's anonymizer builder: its answer, or its error, and the configs it was asked about."""

    def __init__(
        self,
        answer: tuple[NameHider | None, AnonymizerNotice | None] = (None, None),
        error: Exception | None = None,
    ) -> None:
        #: What the builder hands back: the anonymizer, and what it left out.
        self.answer = answer
        #: What the builder raises instead of answering, as a missing add-on does.
        self.error = error
        #: Every config it was asked about, in the order asked.
        self.asked: list[Config] = []

    def __call__(self, config: Config) -> tuple[NameHider | None, AnonymizerNotice | None]:
        """Return this builder's answer for *config*, or raise what it was given."""
        self.asked.append(config)
        if self.error is not None:
            raise self.error  # what Privacy raises when the add-on cannot start
        return self.answer


def _deps(**overrides: Any) -> RunDependencies:
    """What a run is handed in these tests: the ports its decisions ask, ``None`` for the rest."""
    values: dict[str, Any] = {
        "events": RecordedEvents(),
        "reader": _UNUSED,
        "result_cache": _UNUSED,
        "samples": _UNUSED,
        "work_store": _UNUSED,
        "client_factory": _UNUSED,
        "engines_for": _UNUSED,
        "preparer_for": _UNUSED,
        "places_reader": _PlacesReader(),
        "model_files": FakeModelFiles(),
        "names_for": _Names(),
        "writer": _UNUSED,
        "stem_of": lambda path: path.stem,
        "clock": lambda: "2026-01-01T00:00:00",
        "monotonic": lambda: 0.0,
        "key_facts": _UNUSED,
        "locate": locate,
        "llm_online": lambda *_args: False,
    }
    values.update(overrides)
    return RunDependencies(**values)


def _stages(config: Config, **overrides: Any) -> RunStages:
    """One run's decisions, over the parts these tests hand in."""
    events = overrides.pop("events", RecordedEvents())
    hardware = overrides.pop("hardware", None)
    deps = _deps(events=events, **overrides)
    return RunStages(config, deps, events=events, hardware=hardware)


# ── the places of a scan's lines ─────────────────────────────────────────────


@pytest.mark.use_case("Batch_OCR_Processing")
def test_the_built_in_reader_is_not_built_alongside_itself(tmp_path: Path) -> None:
    """
    Given  the built-in reader chosen, and a store that holds its models
    When   build_scan_places() is called
    Then   the places are kept with no reader alongside: the run's own lines are the places
    """
    config = make_config(tmp_path, ocr_engine="ppocr")
    places_reader = _PlacesReader()
    deps = _deps(model_files=FakeModelFiles(READER_MODELS), places_reader=places_reader)

    places = RunStages(config, deps, events=RecordedEvents()).build_scan_places()

    assert places is not None
    assert places._alongside is None
    assert places_reader.calls == []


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
    When   build_scan_places() is called
    Then   it returns None and builds no reader
    """
    config = make_config(tmp_path, **overrides)
    places_reader = _PlacesReader()
    deps = _deps(model_files=FakeModelFiles(READER_MODELS), places_reader=places_reader)

    assert RunStages(config, deps, events=RecordedEvents()).build_scan_places() is None
    assert places_reader.calls == []


def test_no_reader_alongside_an_online_reader_when_its_models_are_absent(
    tmp_path: Path,
) -> None:
    """
    Given  an Ollama reader and a store without the built-in reader's models
    When   build_scan_places() is called
    Then   it returns None and builds nothing: no mark, no message, and nothing downloaded
    """
    config = make_config(tmp_path, ocr_engine="ollama")
    places_reader = _PlacesReader()
    deps = _deps(model_files=FakeModelFiles(), places_reader=places_reader)

    assert RunStages(config, deps, events=RecordedEvents()).build_scan_places() is None
    assert places_reader.calls == []


def test_the_built_in_reader_reads_alongside_an_online_reader(tmp_path: Path) -> None:
    """
    Given  an Ollama reader and a store that holds the built-in reader's models
    When   build_scan_places() is called with a stop event
    Then   the reader is built with that event, to read alongside the run's own
    """
    reader = FakePageReader()
    places_reader = _PlacesReader(reader)
    deps = _deps(model_files=FakeModelFiles(READER_MODELS), places_reader=places_reader)
    config = make_config(tmp_path, ocr_engine="ollama")
    stop = threading.Event()

    places = RunStages(config, deps, events=RecordedEvents()).build_scan_places(stop)

    assert places is not None
    assert places._alongside is reader
    assert places_reader.calls == [stop]


@given(engine=OCR_ENGINES)
def test_an_engine_that_marks_its_own_lines_needs_no_second_reading(engine: str) -> None:
    """
    Given  an engine of the app, and a model folder without the built-in reader's files
    When   what keeps the places of a scan's lines is built
    Then   an engine that marks its own lines needs no second reading, and the other gets none
    """
    config = Config(
        **config_kwargs(
            input_dir=Path("input"),
            output_dir=Path("output"),
            ocr=OcrConfig(engine=engine),
            language="English",
            ollama_url="http://127.0.0.1:11434",
            correction_enabled=False,
            correction_provider="openai",
            correction_model="",
        )
    )

    places = _stages(config).build_scan_places()

    info = engine_info(engine)
    assert info is not None
    if info.line_places:
        assert places is not None
        assert places._alongside is None
    else:
        # Nothing to read alongside with: no mark, and no download either.
        assert places is None


# ── the anonymizer ───────────────────────────────────────────────────────────


def test_build_text_anonymizer_only_when_enabled(tmp_path: Path) -> None:
    """
    Given  anonymized text files off, then on
    When   build_text_anonymizer() is called
    Then   it returns None when off, and the anonymizer of the settings when on
    """
    anonymizer = MagicMock(spec=NameHider)
    names = _Names((anonymizer, None))

    off = _stages(make_config(tmp_path), names_for=names)
    on = _stages(make_config(tmp_path, text_anonymized_enabled=True), names_for=names)

    assert off.build_text_anonymizer() is None
    assert on.build_text_anonymizer() is anonymizer
    assert len(names.asked) == 1


def test_build_text_anonymizer_reuses_shared_anonymizer(tmp_path: Path) -> None:
    """
    Given  anonymized text files on and an anonymizer already built for proofreading
    When   build_text_anonymizer(shared) is called
    Then   the shared instance is returned and no second one is built
    """
    names = _Names()
    shared = MagicMock(spec=NameHider)
    config = make_config(tmp_path, text_anonymized_enabled=True)

    assert _stages(config, names_for=names).build_text_anonymizer(shared) is shared
    assert names.asked == []


def test_the_anonymizer_is_built_for_the_runs_own_settings(tmp_path: Path) -> None:
    """
    Given  a config naming its own primary model and pattern list
    When   the anonymizer of the run is built
    Then   Privacy is handed that config, and resolves the models itself
    """
    names = _Names((MagicMock(spec=NameHider), None))
    config = make_config(
        tmp_path,
        text_anonymized_enabled=True,
        anonymizer_primary_model="de_core_news_sm",
        anonymizer_patterns=[("ID", r"\d+")],
    )

    _stages(config, names_for=names).build_text_anonymizer()

    assert names.asked == [config]


def test_the_anonymizers_notice_reaches_the_runs_events(tmp_path: Path) -> None:
    """
    Given  an anonymizer builder that says an automatic extra model was left out
    When   the run builds its anonymizer
    Then   the run says a remark carrying that notice
    """
    events = RecordedEvents()
    notice = AnonymizerNotice(
        AnonymizerNoticeKind.MODEL_MISSING,
        document_language="German",
        system_language="English",
        missing_model="en_core_web_sm",
    )
    config = make_config(tmp_path, anonymization_enabled=True)
    anonymizer = MagicMock(spec=NameHider)
    stages = _stages(config, names_for=_Names((anonymizer, notice)), events=events)

    built = stages.build_anonymizer_for_run()

    assert built is anonymizer
    assert events.of(Remark) == [Remark(message=notice.message)]


def test_anonymizer_is_built_when_only_anonymization_is_on(tmp_path: Path) -> None:
    """
    Given  a config with "Remove personal info" on and proofreading off
    When   build_anonymizer_for_run() is called
    Then   the anonymizer is built anyway and no warning says it needs proofreading
    """
    anonymizer = MagicMock(spec=NameHider)
    config = make_config(
        tmp_path,
        correction_enabled=False,
        anonymization_enabled=True,
        text_anonymized_enabled=False,
    )

    built = _stages(config, names_for=_Names((anonymizer, None))).build_anonymizer_for_run()

    assert built is anonymizer


def test_anonymizer_is_not_built_without_anonymization(tmp_path: Path) -> None:
    """
    Given  a config with anonymization off
    When   build_anonymizer_for_run() is called
    Then   no anonymizer is built at all
    """
    names = _Names()
    config = make_config(tmp_path, correction_enabled=False, anonymization_enabled=False)

    assert _stages(config, names_for=names).build_anonymizer_for_run() is None
    assert names.asked == []


def _missing_add_on() -> _Names:
    """An anonymizer builder whose add-on cannot start: Privacy says so, worded as it words it."""
    return _Names(
        error=ProviderNotAvailableError(
            personal_info_setup_failed(detail("No module named 'spacy'"))
        )
    )


def test_missing_spacy_without_proofreading_warns_and_continues(tmp_path: Path) -> None:
    """
    Given  "Remove personal info" on, proofreading off and spaCy missing
    When   build_anonymizer_for_run() is called
    Then   no error is raised (nothing is sent anywhere) and a warning says names stay
    """
    events = RecordedEvents()
    config = make_config(tmp_path, correction_enabled=False, anonymization_enabled=True)

    built = _stages(config, names_for=_missing_add_on(), events=events).build_anonymizer_for_run()

    assert built is None
    assert "No module named 'spacy'" in events.warnings()[0]


def test_missing_spacy_with_proofreading_stops_the_run(tmp_path: Path) -> None:
    """
    Given  "Remove personal info" on, proofreading on and spaCy missing
    When   build_anonymizer_for_run() is called
    Then   it raises, because the text would be sent with its names
    """
    config = make_config(
        tmp_path,
        correction_enabled=True,
        correction_provider="openai",
        anonymization_enabled=True,
    )

    with pytest.raises(ProviderNotAvailableError):
        _stages(config, names_for=_missing_add_on()).build_anonymizer_for_run()


# ── the privacy rule of reading a page ───────────────────────────────────────


@pytest.mark.parametrize("recognition", [True, False])
def test_the_reading_refusal_asks_the_rule_about_this_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recognition: bool
) -> None:
    """
    Given  a run with recognition on, and one with it off, on a server of this computer
    When   the reading rule is asked about a spec
    Then   Privacy's rule is handed that spec, the locator, the run's address and its setting
    """
    asked: list[tuple[str, str, dict[str, object]]] = []

    def rule(engine: str, model: str, **kwargs: object) -> str:
        asked.append((engine, model, kwargs))
        return "refused"

    monkeypatch.setattr("teachers_teammate.application.run._stages.reading_refusal", rule)
    config = make_config(tmp_path, recognition_enabled=recognition)
    spec = ReadSpec(engine="ollama", model="vision:7b", language="German")

    refusal = _stages(config).reading_refusal(spec)

    assert refusal == "refused"
    assert asked == [
        (
            "ollama",
            "vision:7b",
            {"locate": locate, "ollama_url": config.ollama_url, "recognition": recognition},
        )
    ]


# ── the windows of this run ──────────────────────────────────────────────────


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
    Given  a run whose stages were given no hardware (a preview run, or a test double)
    When   the run windows are resolved
    Then   both stages keep the base window instead of guessing one
    """
    config = make_config(tmp_path, correction_provider="ollama")

    windows = _stages(config).resolved_windows()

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

    windows = _stages(config, hardware=_hardware()).resolved_windows()

    assert windows.proofreading == windows.evaluation == 8192


def _measured_specs(monkeypatch: pytest.MonkeyPatch) -> None:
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


def test_content_review_is_sized_from_its_own_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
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

    windows = _stages(config, hardware=_hardware()).resolved_windows()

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

    windows = _stages(config).resolved_windows()

    assert windows.proofreading == 8192
    assert windows.evaluation == 32768
