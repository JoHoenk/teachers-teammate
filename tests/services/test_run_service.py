"""Unit tests for the run: the files it runs, the keep-awake hold and the preview."""

from __future__ import annotations

import contextlib
import dataclasses
from pathlib import Path
import threading
from unittest.mock import MagicMock, patch
import pytest
from teachers_teammate.application import run as run_package
from teachers_teammate.application.documents import WorkedOn
from teachers_teammate.application.run import RunPreflight, RunService
from teachers_teammate.composition import AppServices, FileParts, Overrides, build_app_services
from teachers_teammate.domain.anonymization import AnonymizerConfig
from teachers_teammate.domain.proofreading.review import fits
from teachers_teammate.domain.requirements import MemoryShortfall
from teachers_teammate.domain.run_summary import RunStatus, RunSummary
from teachers_teammate.messages import MessageKey
from teachers_teammate.infrastructure import power
from teachers_teammate.infrastructure.state_repository import StateRepository
from teachers_teammate.infrastructure.power import KEEP_AWAKE_REASON
from tests.conftest import fake_reader_store, make_config, with_settings
from tests.fakes.fake_result_cache import FakeResultCache
from tests.fakes.fake_ollama import FakeOllama, ProofreadingAnswers
from tests.fakes.recorded_events import RecordedEvents
from ._service_helpers import _build_services, _make_svc, reader_models_in_place


@pytest.fixture(autouse=True)
def _reader_models_in_place(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Give every service of this file a store that holds the built-in reader's models."""
    reader_models_in_place(tmp_path, monkeypatch)


def _batch(monkeypatch: pytest.MonkeyPatch, summary: RunSummary | None = None) -> MagicMock:
    """Stand a mock in for the run a service starts, and return what it was called with."""
    batch = MagicMock()
    batch.return_value.run.return_value = summary if summary is not None else RunSummary()
    batch.return_value.run_preview_only.return_value = (
        summary if summary is not None else RunSummary()
    )
    monkeypatch.setattr(run_package._service, "RunBatch", batch)
    return batch


def _run(svc: AppServices, cfg, files=(), *, events=None, **kwargs) -> RunSummary:
    """Run *files* through *svc*, into an event sink the test throws away."""
    return svc.run.run_selected(cfg, list(files), events=events or RecordedEvents(), **kwargs)


class _RecordingBlocker:
    """Records when the computer is held and released, and what it was told."""

    def __init__(self, *, grants: bool = True) -> None:
        self.events: list[str] = []
        self._grants = grants

    def hold(self, reason: str):
        """Hold the computer, recording the reason, and yield whether the system agreed."""
        events = self.events

        @contextlib.contextmanager
        def held():
            events.append(f"hold:{reason}")
            try:
                yield self._grants
            finally:
                events.append("release")

        return held()


def test_run_selected_runs_the_batch_of_the_selected_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Given  the application's services
    When   run_selected() is called
    Then   one batch is built and the summary of its run() is forwarded
    """
    summary = RunSummary(succeeded=("a.png",))
    batch = _batch(monkeypatch, summary)
    svc = _make_svc()

    result = _run(svc, make_config(tmp_path))

    batch.assert_called_once()
    batch.return_value.run.assert_called_once()
    assert result is summary


def test_run_selected_passes_both_stop_events_to_the_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Given  a stop event ("Stop now") and a stop-after-file event
    When   run_selected() is called with them
    Then   the batch is built with both
    """
    batch = _batch(monkeypatch)
    svc = _make_svc()
    now, after_file = threading.Event(), threading.Event()

    _run(svc, make_config(tmp_path), stop_event=now, stop_after_file_event=after_file)

    assert batch.call_args.kwargs["stop_event"] is now
    assert batch.call_args.kwargs["stop_after_file_event"] is after_file


@pytest.mark.criterion("Keep_The_Computer_Awake_No_Sleep_During_A_Run")
def test_run_selected_holds_the_computer_awake_around_the_whole_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Given  a service with a sleep blocker and keep_awake on (the default)
    When   run_selected() runs the batch
    Then   the computer is held before the batch runs and released after it, and the batch gets
           to know whether the system agreed
    """
    blocker = _RecordingBlocker()
    batch = _batch(monkeypatch)
    svc = _build_services(keep_awake=blocker.hold)

    _run(svc, make_config(tmp_path))

    assert blocker.events == [f"hold:{KEEP_AWAKE_REASON}", "release"]
    assert batch.call_args.kwargs["dependencies"].keep_awake.held is True


def test_the_default_keep_awake_is_this_computers_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Given  a caller that replaces nothing of the keep-awake parts
    When   the services are built and a run is started
    Then   this computer's own way is asked, and the run is held by it
    """
    blocker = _RecordingBlocker()
    monkeypatch.setattr(power, "default_keep_awake", lambda **_: blocker.hold)
    batch = _batch(monkeypatch)
    svc = _build_services()

    _run(svc, make_config(tmp_path))

    assert blocker.events == [f"hold:{KEEP_AWAKE_REASON}", "release"]
    assert batch.call_args.kwargs["dependencies"].keep_awake.held is True


def test_run_selected_reports_that_nothing_could_be_requested_without_a_blocker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Given  a service built with no way to ask for staying awake (WSL, a platform without a tool)
    When   run_selected() runs with keep_awake on
    Then   the state says it is enabled, not held and not available: nothing was refused
    """
    batch = _batch(monkeypatch)
    svc = _build_services(keep_awake=None)

    _run(svc, make_config(tmp_path))

    state = batch.call_args.kwargs["dependencies"].keep_awake
    assert (state.enabled, state.held, state.available) == (True, False, False)


def test_run_selected_reports_a_refusal_when_a_blocker_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Given  a sleep blocker that exists but is refused by the system
    When   run_selected() runs
    Then   the state is not held but available: the system refused
    """
    batch = _batch(monkeypatch)
    svc = _build_services(keep_awake=_RecordingBlocker(grants=False).hold)

    _run(svc, make_config(tmp_path))

    state = batch.call_args.kwargs["dependencies"].keep_awake
    assert (state.held, state.available) == (False, True)


@pytest.mark.criterion("Service_Availability_Check_Run_Asks_Again_As_It_Starts")
def test_run_selected_refuses_a_run_whose_requirement_is_unmet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Given  a config whose model the server does not have, and a computer that can be held awake
    When   run_selected() is called
    Then   the run is refused with the sentence of the check, no batch is built and the computer
           is not held
    """
    blocker = _RecordingBlocker()
    batch = _batch(monkeypatch)
    with FakeOllama() as server:
        cfg = make_config(
            tmp_path,
            correction_enabled=True,
            correction_provider="ollama",
            correction_model="qwen2.5:1b",
            ollama_url=server.url,
        )
        svc = _build_services(keep_awake=blocker.hold)
        source = cfg.input_dir / "essay.txt"
        source.write_text("Der Hund habe laut gebellt.", encoding="utf-8")

        events = RecordedEvents()
        summary = _run(svc, cfg, [source], events=events)

    assert summary.status is RunStatus.FAILED
    assert summary.error is not None
    assert summary.error.key is MessageKey.RUN_NOT_READY
    assert events.kinds() == ["Remark", "RunFinished"]
    assert str(summary.error) == ("The run did not start. Model 'qwen2.5:1b' is not downloaded.")
    batch.assert_not_called()
    assert blocker.events == []


def test_run_selected_releases_the_computer_when_the_batch_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Given  a batch that raises
    When   run_selected() is called
    Then   the exception propagates and the computer is released nevertheless
    """
    blocker = _RecordingBlocker()
    batch = _batch(monkeypatch)
    batch.return_value.run.side_effect = RuntimeError("boom")
    svc = _build_services(keep_awake=blocker.hold)

    with pytest.raises(RuntimeError, match="boom"):
        _run(svc, make_config(tmp_path))

    assert blocker.events[-1] == "release"


def test_run_selected_does_not_hold_when_keep_awake_is_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Given  keep_awake turned off in the config, on a computer that has a way to be held
    When   run_selected() is called
    Then   the blocker is not used and the batch is told it is neither held nor available
    """
    blocker = _RecordingBlocker()
    batch = _batch(monkeypatch)
    svc = _build_services(keep_awake=blocker.hold)

    _run(svc, make_config(tmp_path, keep_awake=False))

    assert blocker.events == []
    state = batch.call_args.kwargs["dependencies"].keep_awake
    assert (state.enabled, state.held, state.available) == (False, False, False)


def test_run_selected_tells_the_run_the_keep_awake_state_it_was_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Given  a blocker the system refuses
    When   run_selected() is called
    Then   the run is told the computer was asked for, and not held: it says so in RunStarted
    """
    batch = _batch(monkeypatch)
    svc = _build_services(keep_awake=_RecordingBlocker(grants=False).hold)

    _run(svc, make_config(tmp_path))

    state = batch.call_args.kwargs["dependencies"].keep_awake
    assert (state.enabled, state.held) == (True, False)


def test_run_selected_hands_the_callers_events_to_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Given  the application's services
    When   run_selected() is called with a callable that takes the run's events
    Then   the run is given that same callable
    """
    batch = _batch(monkeypatch)
    svc = _make_svc()
    events = RecordedEvents()

    _run(svc, make_config(tmp_path), events=events)

    assert batch.call_args.kwargs["dependencies"].events is events


def test_run_preview_only_prepares_the_files_of_one_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Given  the application's services
    When   run_preview_only() is called
    Then   one batch is built for those files without the keep-awake hold, and its
           run_preview_only() answer is forwarded
    """
    cfg = make_config(tmp_path)
    summary = RunSummary(succeeded=("a.png",))
    batch = _batch(monkeypatch, summary)
    svc = _make_svc()

    result = svc.run.run_preview_only(cfg, [], events=RecordedEvents())

    assert batch.call_args.args == (cfg, [])
    batch.return_value.run_preview_only.assert_called_once()
    assert result is summary


def test_list_supported_suffixes_returns_frozenset_with_images() -> None:
    """
    Given  the application's services
    When   list_supported_suffixes() is called
    Then   the returned frozenset includes .png, .pdf, and .txt
    """
    svc = _make_svc()
    suffixes = svc.run.list_supported_suffixes()
    assert ".png" in suffixes
    assert ".pdf" in suffixes
    assert ".txt" in suffixes


def test_the_run_asks_the_shared_anonymizer_of_its_dependencies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Given  a service with its own anonymization service
    When   run_selected() hands its dependencies on and their anonymizer is asked twice
    Then   the anonymizer fills the service's cache, so the run and a preview hide the same
           names once
    """
    batch = _batch(monkeypatch)
    svc = _build_services()
    cfg = make_config(tmp_path)

    _run(svc, cfg)

    dependencies = batch.call_args.kwargs["dependencies"]
    anonymizer = MagicMock()
    anonymizer.anonymize.return_value = ("hidden", {})

    with patch(
        "teachers_teammate.infrastructure.anonymizer.SpacyAnonymizer", return_value=anonymizer
    ):
        built, _notice = dependencies.names_for(cfg)
        built.anonymize("Anna wrote")
        dependencies.names_for(cfg)

    assert len(svc.anonymization._anonymization_cache) == 1


def test_a_run_through_the_services_leaves_a_document_the_check_tab_loads(
    tmp_path: Path,
) -> None:
    """
    Given  the services built as the entry points build them, a TXT file in the queue and a
    stand-in server whose model proofreads one word
    When   the selected files are run and the document is loaded as the Check tab loads it
    Then   the run reports success and the view carries the model's word and its review, so the
    two services were joined by the run that really read the file
    """
    raw = "Der Hund habe laut gebellt. Die Kinder sind nach Hause gegangen."
    corrected = "Der Hund hat laut gebellt. Die Kinder sind nach Hause gegangen."

    with FakeOllama() as server:
        server.install("qwen2.5:1b")
        server.answer_chats(ProofreadingAnswers(edits=(("habe", "hat"),)))
        cfg = make_config(
            tmp_path,
            correction_enabled=True,
            correction_provider="ollama",
            correction_model="qwen2.5:1b",
            ollama_url=server.url,
            docx_enabled=False,
        )
        source = cfg.input_dir / "essay.txt"
        source.write_text(raw, encoding="utf-8")
        services = build_app_services(files=FileParts(models=fake_reader_store(tmp_path)))

        summary = services.run.run_selected(cfg, [source], events=RecordedEvents())
        view = services.documents.load_view(cfg, source)

    assert isinstance(services.run, RunService)
    assert summary.exit_code == 0
    assert view is not None
    assert view.transcription == raw
    assert view.corrected == corrected
    assert view.answer_review is not None
    assert fits(view.answer_review, raw)


def test_the_run_and_the_check_tab_reach_one_cache(tmp_path: Path) -> None:
    """
    Given  the services built with one result cache, a TXT file in the queue and a stand-in
    server whose model proofreads one word
    When   the run writes the document and the Check tab loads it
    Then   the run asked that cache for its output folder and the reader for that folder's
           documents, so a run and the queue cannot end up in two stores
    """
    raw = "Der Hund habe laut gebellt."
    corrected = "Der Hund hat laut gebellt."

    with FakeOllama() as server:
        server.install("qwen2.5:1b")
        server.answer_chats(ProofreadingAnswers(edits=(("habe", "hat"),)))
        cfg = make_config(
            tmp_path,
            correction_enabled=True,
            correction_provider="ollama",
            correction_model="qwen2.5:1b",
            ollama_url=server.url,
            docx_enabled=False,
        )
        source = cfg.input_dir / "essay.txt"
        source.write_text(raw, encoding="utf-8")
        cache = FakeResultCache(
            StateRepository(tmp_path / "state"),
            root=tmp_path / "stored",
            folder=tmp_path / "artifacts",
        )
        services = build_app_services(
            overrides=Overrides(result_cache=cache),
            files=FileParts(models=fake_reader_store(tmp_path)),
        )

        summary = services.run.run_selected(cfg, [source], events=RecordedEvents())
        view = services.documents.load_view(cfg, source)

    assert summary.exit_code == 0
    assert [folder for folder, _debug in cache.asked] == [cfg.output_dir]
    assert cfg.output_dir in cache.reads
    assert view is not None
    assert view.corrected == corrected


@pytest.mark.criterion("Service_Availability_Check_Failing_Check_Stops_Nothing")
def test_run_selected_runs_when_the_check_itself_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Given  a requirement check that raises, as a broken add-on can make it
    When   run_selected() is called
    Then   the batch runs, so the run reports what is really wrong with each file
    """
    batch = _batch(monkeypatch, RunSummary(succeeded=("essay.txt",)))
    svc = _build_services(keep_awake=None)

    def broken(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("broken")

    monkeypatch.setattr(svc.run_checks, "check_run_preflight", broken)
    cfg = make_config(tmp_path)

    summary = _run(svc, cfg, [cfg.input_dir / "essay.txt"])

    assert summary.succeeded == ("essay.txt",)
    batch.return_value.run.assert_called_once()


def _returned_run(tmp_path: Path, way: str) -> tuple[RecordedEvents, RunSummary]:
    """Run through *way* and return what it said and the summary it left."""
    events = RecordedEvents()
    services = build_app_services(files=FileParts(models=fake_reader_store(tmp_path)))
    cfg = make_config(tmp_path, correction_enabled=False, docx_enabled=False)
    source = cfg.input_dir / "note.txt"
    source.write_text("Der Hund hat laut gebellt.", encoding="utf-8")
    files = [] if way == "no files" else [source]
    stop_event = threading.Event()
    if way == "stopped":
        # "Stop now" before the first file: the run reports it as not started.
        stop_event.set()
    if "refused" in way:
        (tmp_path / "taken").write_text("a file", encoding="utf-8")
        cfg = dataclasses.replace(cfg, output_dir=tmp_path / "taken" / "out")
    if way == "refused":
        with FakeOllama() as server:
            cfg = with_settings(
                cfg,
                correction_enabled=True,
                correction_provider="ollama",
                correction_model="qwen2.5:1b",
                ollama_url=server.url,
            )
            summary = services.run.run_selected(cfg, [source], events=events, stop_event=stop_event)
        return events, summary
    if way.startswith("preview"):
        summary = services.run.run_preview_only(cfg, files, events=events, stop_event=stop_event)
        return events, summary
    summary = services.run.run_selected(cfg, files, events=events, stop_event=stop_event)
    return events, summary


@pytest.mark.parametrize(
    "way",
    [
        "refused",
        "no files",
        "stopped",
        "done",
        "preview refused",
        "preview over no files",
    ],
)
def test_every_way_a_run_returns_ends_its_events_with_one_end(tmp_path: Path, way: str) -> None:
    """
    Given  a run or a preview that returns, by one of the ways it can
    When   its events are counted
    Then   exactly one RunFinished ends them: a refused one and one over no files included
    """
    events, _summary = _returned_run(tmp_path, way)

    assert events.kinds().count("RunFinished") == 1
    assert events.kinds()[-1] == "RunFinished"


@pytest.mark.criterion("Service_Availability_Check_Callers_Questions_Never_Stop_A_Run")
def test_run_selected_runs_over_little_free_memory_and_over_the_teachers_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Given  a check that finds too little free memory and a document the teacher worked on
    When   run_selected() is called
    Then   the batch runs: both are questions the caller asks, not requirements
    """
    batch = _batch(monkeypatch, RunSummary(succeeded=("essay.txt",)))
    svc = _build_services(keep_awake=None)
    cfg = make_config(tmp_path)
    source = cfg.input_dir / "essay.txt"
    preflight = RunPreflight(
        memory_shortfall=MemoryShortfall("qwen3.5:9b", 7.0, 6.0),
        worked_on=WorkedOn(worked_on=(source,)),
    )
    monkeypatch.setattr(svc.run_checks, "check_run_preflight", lambda *_a, **_k: preflight)

    summary = _run(svc, cfg, [source])

    assert summary.succeeded == ("essay.txt",)
    batch.return_value.run.assert_called_once()
