"""Unit tests for measuring a run: recording client, server probe, memory sampler, protocol."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

import pytest

from teachers_teammate.application.ports import StepRequest
from teachers_teammate.domain.context_budget import BASE_NUM_CTX
from teachers_teammate.tool_composition import tool_engines, tool_ports
from tools.evaluation.core.modes import ALL_STEPS, Exchange, Step
from tools.evaluation.core.performance import LoadedModel, Performance, RequestStats
from tools.evaluation.core.records import RunFile, RunHeader, Session
from tools.evaluation.run import defaults, measure, protocol
from tools.evaluation.run.agent_client import MIB, AgentClient, AgentError
from tools.evaluation.run.app_corrector import ENGINE_EXCHANGES
from tools.evaluation.run.measure import (
    AgentSampler,
    CardUsedError,
    GpuSampler,
    MeasuredRun,
    Preparation,
    SampleParser,
    ServerBusyError,
    ServerProbe,
    VramSeries,
    same_model,
)
from tools.evaluation.run.recording import RecordedPort, Recorder, step_of
from tests.fakes.fake_ollama import ChatReport, FakeOllama
from tests.fakes.fake_process import FakeProcess
from tools.evaluation.store import reader, writer

#: What the stand-in server reports with every answer: the figures a real one sends.
_REPORT = ChatReport(
    prompt_eval_count=500,
    eval_count=300,
    total_duration=6_000_000_000,
    load_duration=1_000_000_000,
    prompt_eval_duration=500_000_000,
    eval_duration=3_000_000_000,
)


@pytest.fixture
def server() -> Iterator[FakeOllama]:
    """A server holding one model, answering "answer" and reporting :data:`_REPORT`."""
    with FakeOllama() as fake:
        fake.install("m")
        fake.answer_chats(lambda _body: "answer")
        fake.report(_REPORT)
        yield fake


def _port(server: FakeOllama, recorder: Recorder) -> RecordedPort:
    """Return the app's connection to ``m`` on *server*, with *recorder* watching what it sends."""
    engines = tool_engines(
        server.url, exchanges=ENGINE_EXCHANGES, timeout=120.0, window=BASE_NUM_CTX
    )
    return RecordedPort(tool_ports(engines, window=BASE_NUM_CTX)("m"), recorder=recorder, model="m")


def _recorded(
    server: FakeOllama, recorder: Recorder, *, temperature: float = 0.2, system: str = ""
) -> list[dict | None]:
    """Send one request through *recorder*'s port; return the options the server was sent."""
    seen = len(server.requests)
    _port(server, recorder).ask_text(
        StepRequest(step="correct", system=system, user="hi", temperature=temperature)
    )
    return [request.body.get("options") for request in server.requests[seen:]]


@pytest.mark.use_case("Model_Eval_Measure")
def test_the_client_adds_its_seed_to_the_options_of_the_app(server: FakeOllama) -> None:
    """
    Given  a recorder with a seed and a request that carries the app's options
    When   the request is sent
    Then   the options keep the temperature and window and gain the seed
    """
    recorder = Recorder(seed=42)

    options = _recorded(server, recorder)[0]

    assert options == {"temperature": 0.2, "num_ctx": 8192, "seed": 42}


@pytest.mark.use_case("Model_Eval_Measure")
def test_a_processor_only_client_keeps_the_model_off_the_card_with_every_request(
    server: FakeOllama,
) -> None:
    """
    Given  a recorder for a processor-only run, with a seed
    When   a request is sent
    Then   the options keep the app's values and gain the seed and ``num_gpu`` 0
    """
    recorder = Recorder(seed=42, cpu_only=True)

    options = _recorded(server, recorder)[0]

    assert options == {"temperature": 0.2, "num_ctx": 8192, "num_gpu": 0, "seed": 42}


@pytest.mark.use_case("Model_Eval_Measure")
def test_an_identical_repeat_gets_the_next_seed(server: FakeOllama) -> None:
    """
    Given  a recorder with a seed
    When   the same request is sent twice, and another request once
    Then   the first send keeps the seed and the repeat gets the next one, because the app's
           second try after a cut-off answer samples afresh; the other request keeps the seed
    """
    recorder = Recorder(seed=42)

    first = _recorded(server, recorder)[0]
    again = _recorded(server, recorder)[0]
    other = _recorded(server, recorder, system="another prompt")[0]

    assert first == {"temperature": 0.2, "num_ctx": 8192, "seed": 42}
    assert again == {"temperature": 0.2, "num_ctx": 8192, "seed": 43}
    assert other == {"temperature": 0.2, "num_ctx": 8192, "seed": 42}


@pytest.mark.use_case("Model_Eval_Measure")
def test_a_client_without_a_seed_sends_the_options_unchanged(server: FakeOllama) -> None:
    """
    Given  a recorder without a seed (as the app is)
    When   a request is sent
    Then   the options are exactly the app's
    """
    options = _recorded(server, Recorder())[0]

    assert options == {"temperature": 0.2, "num_ctx": 8192}


@pytest.mark.use_case("Model_Eval_Measure")
def test_every_request_is_recorded_with_the_durations_the_server_reported(
    server: FakeOllama,
) -> None:
    """
    Given  a request that Ollama answered with token counts and durations
    When   the recorded requests are drained
    Then   the record has the tokens, the durations in seconds, the tool's own waiting time and
           the answer, which the run keeps only for a text that failed or lost text
    """
    ticks = iter([10.0, 14.5])
    recorder = Recorder(clock=lambda: next(ticks))
    _recorded(server, recorder)

    request = recorder.drain()[0]

    assert (request.prompt_tokens, request.answer_tokens) == (500, 300)
    assert (request.load_s, request.prompt_eval_s, request.generation_s) == (1.0, 0.5, 3.0)
    assert request.wall_s == 4.5
    assert request.done_reason == "stop"
    assert request.answer == "answer"


@pytest.mark.use_case("Model_Eval_Measure")
def test_draining_forgets_what_it_returned(server: FakeOllama) -> None:
    """
    Given  a recorder that kept one request
    When   it is drained twice
    Then   the second call returns nothing, so one text never sees another's requests
    """
    recorder = Recorder()
    _recorded(server, recorder)

    assert len(recorder.drain()) == 1
    assert recorder.drain() == ()


@pytest.mark.use_case("Model_Eval_Measure")
def test_a_failed_request_is_an_answer_and_is_on_record(server: FakeOllama) -> None:
    """
    Given  a request the server answers with an error the app does not word
    When   it is sent through the recorder
    Then   the failure is the answer, as the app's port reports it, and the waiting time is on
           record as a failure, so the check judges it as a text the model could not answer
    """

    def refuse(_body: dict) -> str:
        raise RuntimeError("too slow")

    server.answer_chats(refuse)
    recorder = Recorder()

    answer = _port(server, recorder).ask_text(StepRequest(step="correct", system="", user="hi"))

    request = recorder.drain()[0]
    assert answer.failure == "transport"
    assert request.failed
    assert request.answer_tokens == 0


# ── the server ────────────────────────────────────────────────────────────────


class _FakeServer:
    """A server that answers the probe's requests from a state it keeps."""

    def __init__(self, loaded: list[dict] | None = None, *, stubborn: bool = False) -> None:
        self.loaded = list(loaded or [])
        self.stubborn = stubborn
        self.calls: list[tuple[str, str, dict | None]] = []

    def __call__(self, method: str, path: str, body: dict | None) -> dict:
        self.calls.append((method, path, body))
        if path == "/api/version":
            return {"version": "0.40.15"}
        if path == "/api/tags":
            return {
                "models": [
                    {
                        "name": "granite4.1:3b",
                        "digest": "6fd349357287abc",
                        "details": {
                            "quantization_level": "Q4_K_M",
                            "parameter_size": "3.4B",
                            "family": "granite",
                        },
                    }
                ]
            }
        if path == "/api/ps":
            return {"models": list(self.loaded)}
        if path == "/api/generate" and body and body.get("keep_alive") == 0:
            if not self.stubborn:
                self.loaded = [m for m in self.loaded if m["name"] != body["model"]]
        return {}


def _ps(name: str, size: int = 4_000_000_000, vram: int = 4_000_000_000) -> dict:
    return {"name": name, "size": size, "size_vram": vram, "context_length": 8192}


@pytest.mark.use_case("Model_Eval_Measure")
def test_the_probe_reads_version_digest_and_loaded_models() -> None:
    """
    Given  a server with one installed model and one loaded model, 75 % of it on the card
    When   the probe is asked
    Then   it returns the version, the digest of the tag and the share on the card
    """
    server = _FakeServer([_ps("granite4.1:3b", size=4_000_000_000, vram=3_000_000_000)])
    probe = ServerProbe("http://x:11434", fetch=server)

    info = probe.model_info("granite4.1:3b")
    loaded = probe.loaded()[0]

    assert probe.version() == "0.40.15"
    assert info["digest"] == "6fd349357287abc"
    assert info["quantization"] == "Q4_K_M"
    assert loaded.on_card_share == 0.75
    assert probe.model_info("not-installed:1b") == {}


@pytest.mark.use_case("Model_Eval_Measure")
def test_unloading_everything_asks_for_each_model_and_waits_until_none_is_left() -> None:
    """
    Given  a server with two models loaded
    When   it is asked to unload everything
    Then   each model gets a request with keep_alive 0 and the call returns once none is loaded
    """
    server = _FakeServer([_ps("a:1b"), _ps("b:2b")])
    probe = ServerProbe("http://x:11434", fetch=server)

    probe.unload_all(sleep=lambda _: None)

    asked = [body["model"] for _, path, body in server.calls if path == "/api/generate" and body]
    assert sorted(asked) == ["a:1b", "b:2b"]
    assert server.loaded == []


@pytest.mark.use_case("Model_Eval_Measure")
def test_a_server_that_will_not_become_idle_is_refused() -> None:
    """
    Given  a server that keeps a model loaded however often it is asked to drop it
    When   it is asked to unload everything
    Then   it raises ServerBusyError naming the model, instead of measuring a busy server
    """
    server = _FakeServer([_ps("a:1b")], stubborn=True)
    probe = ServerProbe("http://x:11434", fetch=server)
    ticks = iter(range(0, 1000, 20))

    with pytest.raises(ServerBusyError, match="a:1b"):
        probe.unload_all(wait_s=30.0, sleep=lambda _: None, clock=lambda: float(next(ticks)))


@pytest.mark.use_case("Model_Eval_Measure")
@pytest.mark.parametrize(
    ("first", "second", "same"),
    [
        ("qwen3.5:4b", "qwen3.5:4b", True),
        ("granite4.1", "granite4.1:latest", True),
        ("gemma4:e2b", "gemma4:e4b", False),
    ],
)
def test_two_tags_name_the_same_model_when_they_differ_only_by_latest(
    first: str, second: str, same: bool
) -> None:
    """
    Given  two model tags
    When   they are compared
    Then   "x" and "x:latest" are one model and different tags are not
    """
    assert same_model(first, second) is same


# ── the graphics card ─────────────────────────────────────────────────────────

_AMD_OUTPUT = """PID 4242
'CTRL' + 'C' to stop watching output:
timestamp,gpu,xcp,vram_used,vram_free,vram_total,vram_percent
1794248980,0,0,682,15622,16304,4.18

timestamp,gpu,xcp,vram_used,vram_free,vram_total,vram_percent
1794248981,0,0,5100,11204,16304,31.28
"""


@pytest.mark.use_case("Model_Eval_Measure")
def test_amd_output_is_read_by_column_name_and_the_pid_is_kept() -> None:
    """
    Given  the lines amd-smi prints, with a header before every sample
    When   they are fed to the parser
    Then   the samples come out in MB, the headers and notes yield nothing, and the pid is kept
    """
    parser = SampleParser()

    found = [parser.feed(line) for line in _AMD_OUTPUT.splitlines()]

    assert [value for value in found if value is not None] == [682, 5100]
    assert parser.pid == 4242


@pytest.mark.use_case("Model_Eval_Measure")
def test_nvidia_output_is_one_number_per_line() -> None:
    """
    Given  the lines nvidia-smi prints (one bare number of MB per card and second)
    When   they are fed to the parser
    Then   each number is a sample
    """
    parser = SampleParser()

    assert [parser.feed(line) for line in ["PID 7", "0", "6900", ""]] == [None, 0, 6900, None]


@pytest.mark.use_case("Model_Eval_Measure")
def test_the_peak_is_the_highest_sample_inside_the_window() -> None:
    """
    Given  samples before, inside and after a time window
    When   the peak of the window is asked for
    Then   only the samples inside count, and an empty window has no peak
    """
    series = VramSeries()
    for when, mb in [(1.0, 9000), (5.0, 4000), (6.0, 6500), (9.0, 8000)]:
        series.add(when, mb)

    assert series.peak(4.0, 7.0) == 6500
    assert series.peak(20.0, 30.0) is None


def _sampler(
    lines: str, ssh: tuple[str, ...] = ()
) -> tuple[GpuSampler, list[list[str]], list[list[str]], FakeProcess]:
    """Return a sampler on a fake process, with the commands it started and ran."""
    started: list[list[str]] = []
    ran: list[list[str]] = []
    process = FakeProcess(lines.splitlines(keepends=True))

    def popen(args, **_):
        started.append(args)
        return process

    def run(args, **_):
        ran.append(args)
        return SimpleNamespace(returncode=0)

    return GpuSampler("amd", ssh, popen=popen, run=run), started, ran, process


@pytest.mark.use_case("Model_Eval_Measure")
def test_the_sampler_reports_the_idle_memory_as_its_baseline() -> None:
    """
    Given  a sampler whose command prints an idle sample first
    When   it is started
    Then   the first sample is the baseline
    """
    sampler, _, _, _ = _sampler(_AMD_OUTPUT)

    sampler.start(wait_s=2.0)

    assert sampler.baseline_mb == 682


@pytest.mark.use_case("Model_Eval_Measure")
def test_the_remote_sampler_runs_through_the_ssh_command_and_is_killed_by_pid() -> None:
    """
    Given  a sampler for a machine reached through an SSH command
    When   it is started and stopped
    Then   the command runs through SSH, the local process is terminated and the remote one is
           killed by the pid it printed, after a check of its command line
    """
    sampler, started, ran, process = _sampler(_AMD_OUTPUT, ssh=("ssh.exe", "user@host"))

    sampler.start(wait_s=2.0)
    sampler.stop()

    assert started[0][:2] == ["ssh.exe", "user@host"]
    assert "amd-smi monitor" in started[0][2]
    assert process.terminated
    assert ran[0][:2] == ["ssh.exe", "user@host"]
    assert "grep -q amd-smi /proc/4242/cmdline && kill 4242" in ran[0][2]


@pytest.mark.use_case("Model_Eval_Measure")
def test_a_local_sampler_runs_through_a_shell() -> None:
    """
    Given  a sampler without an SSH command
    When   it is started
    Then   the command runs on this machine through sh -c
    """
    sampler, started, _, _ = _sampler(_AMD_OUTPUT)

    sampler.start(wait_s=2.0)

    assert started[0][:2] == ["sh", "-c"]


@pytest.mark.use_case("Model_Eval_Measure")
def test_a_sampler_that_prints_nothing_is_an_error() -> None:
    """
    Given  a command that prints no sample (amd-smi missing, a wrong host)
    When   the sampler is started
    Then   it raises instead of letting a run go on without memory figures
    """
    sampler, _, _, _ = _sampler("")

    with pytest.raises(RuntimeError, match="printed nothing"):
        sampler.start(wait_s=0.3)


@pytest.mark.use_case("Model_Eval_Measure")
def test_an_unknown_graphics_vendor_is_refused() -> None:
    """
    Given  a vendor the tool has no command for
    When   a sampler is created
    Then   a ValueError names the vendors it knows
    """
    with pytest.raises(ValueError, match="amd, nvidia"):
        GpuSampler("intel")


# ── one measured run ──────────────────────────────────────────────────────────


class _FakeRecorder:
    """A recorder that hands out the requests it was given, once."""

    seed = 7

    def __init__(self, requests: tuple[RequestStats, ...] = ()) -> None:
        self.pending = requests

    def drain(self) -> tuple[RequestStats, ...]:
        taken, self.pending = self.pending, ()
        return taken


class _FakeSampler:
    baseline_mb: int | None = 700

    def __init__(self, peak: int | None) -> None:
        self._peak = peak
        self.started = self.stopped = False
        self.window: tuple[float, float] | None = None

    def start(self) -> None:
        self.started = True

    def stop(self) -> None:
        self.stopped = True

    def peak_mb(self, since: float, until: float) -> int | None:
        self.window = (since, until)
        return self._peak


def _request(answer: int = 100) -> RequestStats:
    return RequestStats("m:1b", 200, answer, 0.0, 0.1, 1.0, 1.2, 1.3, "stop")


@pytest.mark.use_case("Model_Eval_Measure")
def test_a_text_that_ran_alone_is_comparable_and_carries_its_requests_and_memory() -> None:
    """
    Given  a server with only the model under test loaded, and a sampler that saw 6.2 GB
    When   a text is begun and ended
    Then   the text is not shared, carries its requests, seed and memory peak and baseline
    """
    server = _FakeServer([_ps("m:1b")])
    recorder = _FakeRecorder((_request(),))
    sampler = _FakeSampler(6200)
    run = MeasuredRun(
        client=recorder,
        probe=ServerProbe("http://x", fetch=server),
        model="m:1b",
        sampler=sampler,
        repeat=2,
        clock=iter([10.0, 20.0]).__next__,
    )
    run.prepare(lambda: None, isolate=False)
    run.begin()
    recorder.pending = (_request(),)

    performance = run.end()

    assert not performance.shared
    assert performance.request_count == 1
    assert (performance.seed, performance.repeat) == (7, 2)
    assert (performance.vram_peak_mb, performance.vram_baseline_mb) == (6200, 700)
    assert performance.vram_used_mb == 5500
    assert sampler.window == (10.0, 20.0)


def _cpu_run(server: _FakeServer, sampler: _FakeSampler | None = None) -> MeasuredRun:
    """Return a processor-only measured run of ``m:1b`` on *server*."""
    return MeasuredRun(
        client=_FakeRecorder((_request(),)),
        probe=ServerProbe("http://x", fetch=server),
        model="m:1b",
        sampler=sampler,
        cpu_only=True,
        clock=iter(range(100)).__next__,
    )


@pytest.mark.use_case("Model_Eval_Measure")
def test_a_processor_only_run_that_finds_the_model_off_the_card_goes_on() -> None:
    """
    Given  a server that holds the model with nothing on the card, and a card that did not move
    When   a processor-only run is prepared and a text ends
    Then   neither raises
    """
    run = _cpu_run(_FakeServer([_ps("m:1b", vram=0)]), _FakeSampler(700))

    run.prepare(lambda: None, isolate=False)
    run.begin()
    run.end()


@pytest.mark.use_case("Model_Eval_Measure")
def test_a_processor_only_run_refuses_a_model_the_server_put_on_the_card() -> None:
    """
    Given  a server that reports part of the model on the card after the warm-up
    When   a processor-only run is prepared
    Then   it raises, because its page time would be the card's
    """
    run = _cpu_run(_FakeServer([_ps("m:1b", vram=1_000_000_000)]))

    with pytest.raises(CardUsedError, match="processor only"):
        run.prepare(lambda: None, isolate=False)


@pytest.mark.use_case("Model_Eval_Measure")
def test_a_processor_only_run_refuses_a_card_that_filled_while_the_model_loaded() -> None:
    """
    Given  a server that says nothing is on the card, and a sampler that saw the card rise 5.5 GB
    When   a processor-only run is prepared
    Then   it raises, because the server's own account is not the card's
    """
    run = _cpu_run(_FakeServer([_ps("m:1b", vram=0)]), _FakeSampler(6200))

    with pytest.raises(CardUsedError, match="rose from 700 to 6200"):
        run.prepare(lambda: None, isolate=False)


@pytest.mark.use_case("Model_Eval_Measure")
def test_a_processor_only_run_refuses_a_text_that_met_the_model_on_the_card() -> None:
    """
    Given  a processor-only run whose model is moved onto the card after the warm-up
    When   a text ends
    Then   it raises instead of recording the text's speed
    """
    server = _FakeServer([_ps("m:1b", vram=0)])
    run = _cpu_run(server)
    run.prepare(lambda: None, isolate=False)
    run.begin()
    server.loaded = [_ps("m:1b", vram=1_000_000_000)]

    with pytest.raises(CardUsedError):
        run.end()


@pytest.mark.use_case("Model_Eval_Measure")
def test_a_text_is_shared_when_another_model_was_loaded() -> None:
    """
    Given  a server that also holds another model while the text runs
    When   a text is begun and ended
    Then   the text is marked shared, because its timing is not comparable
    """
    server = _FakeServer([_ps("m:1b"), _ps("other:7b")])
    run = MeasuredRun(
        client=_FakeRecorder(), probe=ServerProbe("http://x", fetch=server), model="m:1b"
    )
    run.begin()

    assert run.end().shared


@pytest.mark.use_case("Model_Eval_Measure")
def test_a_tag_and_its_latest_form_are_the_same_model_for_sharing() -> None:
    """
    Given  a model run as "granite4.1" that the server lists as "granite4.1:latest"
    When   a text is begun and ended
    Then   the text is not shared
    """
    server = _FakeServer([_ps("granite4.1:latest")])
    run = MeasuredRun(
        client=_FakeRecorder(), probe=ServerProbe("http://x", fetch=server), model="granite4.1"
    )
    run.begin()

    assert not run.end().shared


@pytest.mark.use_case("Model_Eval_Measure")
def test_without_a_sampler_there_is_no_memory_figure() -> None:
    """
    Given  a run without a sampler
    When   a text is ended
    Then   the memory fields are empty and the used memory is unknown
    """
    run = MeasuredRun(
        client=_FakeRecorder(),
        probe=ServerProbe("http://x", fetch=_FakeServer([_ps("m:1b")])),
        model="m:1b",
    )
    run.begin()

    performance = run.end()

    assert performance.vram_peak_mb is None
    assert performance.vram_used_mb is None


@pytest.mark.use_case("Model_Eval_Measure")
def test_preparing_with_isolation_unloads_first_then_warms_up_and_forgets_the_warm_up() -> None:
    """
    Given  a server holding another model, and a warm-up that makes one request
    When   the run is prepared with isolation
    Then   the other model is unloaded before anything runs, the sampler is started, the warm-up
           ran, and its request is not left for the first text
    """
    server = _FakeServer([_ps("other:7b")])
    recorder = _FakeRecorder()
    sampler = _FakeSampler(None)
    order: list[str] = []

    def warm_up() -> None:
        order.append("warm-up")
        recorder.pending = (_request(),)

    run = MeasuredRun(
        client=recorder,
        probe=ServerProbe("http://x", fetch=server),
        model="m:1b",
        sampler=sampler,
        sleep=lambda _: None,
    )
    preparation = run.prepare(warm_up, isolate=True)

    assert order == ["warm-up"]
    assert sampler.started
    assert server.loaded == []
    assert recorder.drain() == ()
    assert preparation.vram_baseline_mb == 700
    assert preparation.loaded_before == ()


@pytest.mark.use_case("Model_Eval_Measure")
def test_finishing_stops_the_sampler_and_unloads_the_model_on_request() -> None:
    """
    Given  a prepared run with a sampler
    When   it is finished with unloading asked for
    Then   the sampler is stopped and the model gets a keep_alive 0 request
    """
    server = _FakeServer([_ps("m:1b")])
    sampler = _FakeSampler(None)
    run = MeasuredRun(
        client=_FakeRecorder(),
        probe=ServerProbe("http://x", fetch=server),
        model="m:1b",
        sampler=sampler,
    )

    run.finish(unload=True)

    assert sampler.stopped
    assert server.loaded == []


# ── the record of a run ───────────────────────────────────────────────────────


_STAMP = protocol.Stamp(eval_version=7, fingerprint="a" * 64)


def _header(**overrides) -> RunHeader:
    """Return the header of a run of the three languages in the one-request review, with *overrides*."""
    values: dict[str, Any] = {
        "stamp": _STAMP,
        "probe": ServerProbe("http://x", fetch=_FakeServer()),
        "model": "granite4.1:3b",
        "exchange": Exchange.ONE_REQUEST_REVIEW,
        "steps": ALL_STEPS,
        "languages": ("de", "en", "fr"),
        "temperature": 0.2,
        "profile": defaults.request_profile_for("granite4.1:3b", temperature=0.2),
        "num_ctx": 8192,
        "timeout": 600.0,
        "seed": 20261109,
        "repeat": 1,
        "isolate": False,
        "sampler": "",
        "machine": "rx9070xt",
        "testset": "gec-2026-12",
        "question_sha256": "b" * 64,
        "texts": 27,
    }
    values.update(overrides)
    return measure.run_header(**values)


def _session(**overrides) -> Session:
    """Return one session line of a run, with *overrides*."""
    values: dict[str, Any] = {
        "preparation": Preparation(loaded_before=(), vram_baseline_mb=None),
        "revision": "abc1234",
        "now": "2026-11-09T19:00:00+00:00",
    }
    values.update(overrides)
    return measure.session_line(**values)


@pytest.mark.use_case("Model_Eval_Measure")
def test_the_header_records_what_a_result_needs_to_be_reproduced(tmp_path: Path) -> None:
    """
    Given  a probe of a server and the settings of a run
    When   the header is written and the run is resumed twice
    Then   it holds the digest, version, seed, window, timeout and idle state, and the file lists
           the header once and both sessions
    """
    header = _header(
        exchange=Exchange.ONE_REQUEST_TEXT, steps=(Step.CORRECT,), isolate=True, sampler="amd"
    )
    path = tmp_path / "run.run.jsonl"

    writer.start_run(path, RunFile(header=header))
    writer.append_session(path, _session())
    writer.append_session(path, _session(now="2026-11-10T08:00:00+00:00"))

    stored = reader.read_run(path)
    assert stored.header == header
    assert len(stored.sessions) == 2
    assert stored.header.model_info["digest"] == "6fd349357287abc"
    assert stored.header.environment.ollama_version == "0.40.15"
    assert stored.header.run.seed == 20261109
    assert stored.header.protocol.num_ctx == 8192
    assert stored.header.environment.isolated is True
    assert stored.header.run.timeout == 600.0
    assert stored.header.input.question_sha256 == "b" * 64
    assert stored.header.environment.gpu_sampler == {"kind": "local", "vendor": "amd"}


@pytest.mark.use_case("Model_Eval_Measure")
def test_the_header_records_the_stamp_it_was_given_and_the_languages_hash() -> None:
    """
    Given  a stamp that the protocol check returned, and a run of three languages in the
           one-request review
    When   its header is built
    Then   it carries that very stamp (not a recomputed one), the instructions hash of each of
           those languages in that exchange, and the answer format version
    """
    header = _header()

    assert (header.protocol.fingerprint, header.protocol.answer_format_version) == ("a" * 64, 1)
    assert header.protocol.instructions == tuple(
        (code, protocol.instructions_sha256([code], exchange=Exchange.ONE_REQUEST_REVIEW))
        for code in ("de", "en", "fr")
    )


@pytest.mark.use_case("Model_Eval_Measure")
def test_the_header_names_the_provider_and_what_only_an_ollama_run_has() -> None:
    """
    Given  the header of a run on Ollama, and one of an online provider on no machine of ours
    When   both are built
    Then   the first names Ollama, its machine and its server version; the second names its
           provider and has neither a machine nor a server version
    """
    local = _header()
    online = _header(provider="openai", machine="")

    assert (local.protocol.provider, local.environment.machine) == ("ollama", "rx9070xt")
    assert local.environment.ollama_version == "0.40.15"
    assert (online.protocol.provider, online.environment.machine) == ("openai", "")
    assert online.environment.ollama_version == ""


@pytest.mark.use_case("Model_Eval_Measure")
def test_a_text_mode_header_has_another_instructions_hash_than_a_review_header() -> None:
    """
    Given  the same languages asked in the one-request review and in the one-request text exchange
    When   both headers are built
    Then   their instructions hashes differ, because the answer format is part of the request
    """
    text = _header(exchange=Exchange.ONE_REQUEST_TEXT, steps=(Step.CORRECT,))

    assert _header().protocol.instructions != text.protocol.instructions


@pytest.mark.use_case("Model_Eval_Measure")
def test_the_step_one_prompt_is_recorded_as_the_axis_value_and_not_as_a_flag() -> None:
    """
    Given  a run of the standard step-① prompt and one of a named variant
    When   both headers are built
    Then   the first says ``standard`` and the second names the variant, so the axis reads the same
           in the header as in ``compare --along`` and as ``--prompt standard``
    """
    standard = _header()
    variant = _header(profile=defaults.request_profile_for("granite4.1:3b", prompt="find"))

    assert standard.protocol.step_one_prompt == defaults.STANDARD_PROMPT
    assert variant.protocol.step_one_prompt == "find"


@pytest.mark.use_case("Model_Eval_Measure")
def test_the_session_line_holds_only_what_may_differ_between_sessions() -> None:
    """
    Given  what a session found when it started
    When   its line is built
    Then   it holds the date, the revision, the idle memory and what the server held, and nothing
           of the run, so a resumed run cannot rewrite what its answers mean
    """
    line = _session(
        preparation=Preparation(
            loaded_before=(LoadedModel("other:1b", 4_000_000_000, 3_000_000_000),),
            vram_baseline_mb=682,
        )
    )

    assert line.date == "2026-11-09T19:00:00+00:00"
    assert line.tool_revision == "abc1234"
    assert line.vram_baseline_mb == 682
    assert line.loaded_before == ({"name": "other:1b"},)
    assert set(line.to_dict()) == {
        "format",
        "type",
        "date",
        "tool_revision",
        "vram_baseline_mb",
        "loaded_before",
    }


@pytest.mark.use_case("Model_Eval_Measure")
def test_performance_survives_a_round_trip_through_json() -> None:
    """
    Given  a performance record with requests and a loaded model
    When   it is turned into a dict and back
    Then   it is equal to the original
    """
    performance = Performance(
        requests=(_request(),),
        loaded=(LoadedModel("m:1b", 4_000_000_000, 3_000_000_000, 8192),),
        shared=True,
        vram_peak_mb=6200,
        vram_baseline_mb=700,
        seed=3,
        repeat=2,
    )

    assert Performance.from_dict(json.loads(json.dumps(performance.to_dict()))) == performance


class _StubbornProcess(FakeProcess):
    """A process that ignores terminate: wait times out until it is killed."""

    def wait(self, timeout: float | None = None) -> int:
        import subprocess  # noqa: PLC0415

        raise subprocess.TimeoutExpired("sampler", timeout or 0)


@pytest.mark.use_case("Model_Eval_Measure")
def test_a_sampler_that_ignores_terminate_is_killed() -> None:
    """
    Given  a sampler process that does not end when asked to
    When   the sampler is stopped
    Then   it is killed after the wait, so nothing keeps sampling into the next run
    """
    process = _StubbornProcess(_AMD_OUTPUT.splitlines(keepends=True))
    sampler = GpuSampler(
        "amd",
        popen=lambda *_, **__: process,  # ty: ignore[invalid-argument-type]  # a stand-in
        run=lambda *_, **__: None,
    )
    sampler.start(wait_s=2.0)

    sampler.stop()

    assert process.terminated
    assert process.killed


class _Agent:
    """An agent client that reports the card's use as the next of a list, then the last."""

    def __init__(self, used_mib: list[int | None], *, down: bool = False) -> None:
        self._used = list(used_mib)
        self._down = down

    def info(self):
        if self._down:
            raise AgentError("connection refused")
        value = self._used.pop(0) if len(self._used) > 1 else self._used[0]
        return SimpleNamespace(card_used_bytes=None if value is None else value * MIB)

    def settle(self, *, max_s: float = 15.0) -> int:
        """Report the first reading as the settled one, as an idle card would."""
        del max_s
        if self._down:
            raise AgentError("connection refused")
        first = self._used.pop(0) if len(self._used) > 1 else self._used[0]
        if first is None:
            raise AgentError("no card reading")
        return first * MIB


def _wait_for(condition, seconds: float = 2.0) -> bool:
    """Return whether *condition* became true within *seconds*."""
    import time  # noqa: PLC0415

    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.005)
    return False


def _read_by(agent: _Agent) -> AgentClient:
    """Return *agent* as the client the sampler is typed against: it answers the same two calls."""
    return cast(AgentClient, agent)


@pytest.mark.use_case("Model_Eval_Measure")
def test_the_agent_sampler_takes_the_idle_memory_as_baseline_and_finds_the_peak() -> None:
    """
    Given  an agent that reports 330 MiB at first and 6900 MiB once a model is loaded
    When   the sampler is started and polls for a while
    Then   the baseline is the first reading and the peak of the whole span is the highest one
    """
    sampler = AgentSampler(_read_by(_Agent([330, 330, 6900])), interval_s=0.005)

    sampler.start()
    try:
        assert _wait_for(lambda: len(sampler.series.samples) >= 4)
        assert sampler.baseline_mb == 330
        assert sampler.peak_mb(0.0, 1e12) == 6900
    finally:
        sampler.stop()


@pytest.mark.use_case("Model_Eval_Measure")
@pytest.mark.parametrize("agent", [_Agent([1], down=True), _Agent([None])])
def test_the_agent_sampler_refuses_to_start_without_a_reading(agent) -> None:
    """
    Given  an agent that does not answer, or has no reading of the card
    When   the sampler is started
    Then   it raises, because nothing can be measured with it
    """
    with pytest.raises(RuntimeError):
        AgentSampler(_read_by(agent)).start()


@pytest.mark.use_case("Model_Eval_Measure")
def test_a_failed_poll_is_a_gap_not_the_end_of_the_run() -> None:
    """
    Given  an agent that answers once and then fails
    When   the sampler polls on
    Then   it keeps running and stops cleanly
    """
    agent = _Agent([500])
    sampler = AgentSampler(_read_by(agent), interval_s=0.005)
    sampler.start()
    agent._down = True

    assert not _wait_for(lambda: len(sampler.series.samples) >= 3, seconds=0.1)
    sampler.stop()

    assert sampler.series.samples[0][1] == 500


@pytest.mark.use_case("Model_Eval_Measure")
def test_the_agent_sampler_refuses_a_card_that_is_still_moving() -> None:
    """
    Given  a card that reads 8600 MiB when it settles and 300 MiB a moment later, as when the
           memory of the last model is given back late
    When   the sampler is started
    Then   it refuses, because a baseline taken now would make the next model look empty
    """
    with pytest.raises(RuntimeError, match="did not settle"):
        AgentSampler(_read_by(_Agent([8600, 300, 300]))).start()


@pytest.mark.use_case("Model_Eval_Measure")
def test_a_request_is_tagged_with_the_exchange_step_its_system_prompt_names(
    server: FakeOllama,
) -> None:
    """
    Given  requests carrying the system prompt of each step of the exchange and another prompt
    When   they are recorded
    Then   the first three carry their step and the other none, so a run of the exchange can say
           how much of its time step one took
    """
    from teachers_teammate.domain.correction_prompts import (  # noqa: PLC0415
        CORRECT_SYSTEM,
        EXPLAIN_SYSTEM,
        UNCLEAR_SYSTEM,
    )

    recorder = Recorder()
    for system in (CORRECT_SYSTEM, EXPLAIN_SYSTEM, UNCLEAR_SYSTEM, "a review prompt"):
        _recorded(server, recorder, system=system)

    assert [request.step for request in recorder.drain()] == ["correct", "explain", "unclear", ""]
    assert step_of("") == ""


@pytest.mark.use_case("Model_Eval_Measure")
def test_the_step_tag_is_stored_only_when_there_is_one() -> None:
    """
    Given  a performance record with a tagged and an untagged request
    When   it is turned into a dict and back
    Then   the untagged request lists no step (as rows always did), the tagged one keeps it, and
           it comes back equal
    """
    tagged = RequestStats("m", 1, 1, 0.0, 0.0, 1.0, 1.0, 2.5, "stop", step="correct")
    plain = RequestStats("m", 1, 1, 0.0, 0.0, 1.0, 1.0, 4.0, "stop")
    performance = Performance(requests=(tagged, plain))

    record = performance.to_dict()

    assert "step" not in record["requests"][1]
    assert record["requests"][0]["step"] == "correct"
    assert Performance.from_dict(record) == performance


@pytest.mark.use_case("Model_Eval_Measure")
def test_a_request_with_a_step_one_prompt_variant_is_tagged_as_step_one() -> None:
    """
    Given  the system prompts of every variant of step one
    When   the step of a request with each of them is asked for
    Then   every one is step one, so a run with --prompt still has its steps counted
    """
    from teachers_teammate.domain.correction_prompts import CORRECT_VARIANTS  # noqa: PLC0415

    assert {step_of(system) for system in CORRECT_VARIANTS.values()} == {"correct"}
