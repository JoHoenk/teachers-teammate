"""Unit tests for teachers_teammate.application.ai_resources._servers — status, start-up and memory.

The server itself is the fake port in ``tests/fakes/fake_ollama_server.py``: these tests are about
what the service remembers between the asks and about what it decides.  What the adapter does with
a server that really answers is ``tests/adapters/test_ollama_server_client.py``.
"""

from __future__ import annotations

import threading

import pytest

from teachers_teammate.application.ai_resources import OllamaServerService
from teachers_teammate.domain.ollama_discovery import (
    STATUS_TIMEOUT_S,
    DiscoveredServer,
    DiscoveryScope,
    OllamaState,
    ServerKind,
)
from teachers_teammate.domain.ollama_snapshot import (
    SNAPSHOT_TTL_S,
    InstalledModel,
    ServerSnapshot,
)
from teachers_teammate.domain.system_facts import LoadedModel, ServerActivity
from teachers_teammate.exceptions import OCRError, OllamaUnreachableError
from teachers_teammate.messages import check_cannot_connect, detail

from ..fakes.fake_ollama_program import FakeOllamaProgram
from ..fakes.fake_ollama_server import FakeOllamaServer, service_over, snapshot_of
from ..fakes.fake_server_discovery import FakeServerDiscovery

#: A digest a tag answers after it was pulled again; the one a test scripts otherwise is ``"d1"``.
_REPULLED_DIGEST = "sha256:" + "2" * 64


class _Clock:
    """A clock a test moves by hand: the service measures the age of an answer with it."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        """Return the time the test last set."""
        return self.now

    def advance(self, seconds: float) -> None:
        """Let *seconds* pass."""
        self.now += seconds


class _GatedServer(FakeOllamaServer):
    """The fake whose ``snapshot`` says it was asked, then waits for the test to let it answer."""

    def __init__(self, *, answer: ServerSnapshot | None = None) -> None:
        super().__init__(answer=answer)
        self.started = threading.Event()
        self.release = threading.Event()

    def snapshot(self, url: str, *, timeout: float | None = None) -> ServerSnapshot:
        """Announce the ask, wait for the test, then answer as the fake does."""
        self.started.set()
        assert self.release.wait(timeout=10), "the test never let the request answer"
        return super().snapshot(url, timeout=timeout)


def _serving(*tags: str, version: str = "0.12.3") -> ServerSnapshot:
    """Return the answer of a server holding *tags*, one digest each."""
    return snapshot_of(version, {tag: f"sha256:{tag}" for tag in tags})


@pytest.fixture(name="clock")
def _clock() -> _Clock:
    """The clock of one test, which only the test moves."""
    return _Clock()


@pytest.fixture(name="port")
def _port() -> FakeOllamaServer:
    """The fake server port: the answers it gives, and the asks it records."""
    return FakeOllamaServer(answer=_serving("qwen3:8b"))


@pytest.fixture(name="svc")
def _svc(port: FakeOllamaServer, clock: _Clock) -> OllamaServerService:
    """The service over the fake port, on the clock of the test."""
    return service_over(port, clock=clock)


# ── status and start-up ──────────────────────────────────────────────────────


def test_ollama_status_reports_the_version_and_the_models_it_has() -> None:
    """
    Given  a server that answers with a version and two models
    When   ollama_status is asked
    Then   it says running, with the version and the count, and offers no button
    """
    port = FakeOllamaServer(answer=_serving("qwen3:8b", "llama3.2:latest"))
    program = FakeOllamaProgram(found=True, startable=True)

    status = service_over(port, program=program).ollama_status("http://127.0.0.1:11434")

    assert status.state is OllamaState.RUNNING
    assert (status.version, status.model_count, status.can_start) == ("0.12.3", 2, False)
    # The program is not looked for at all: a server that answers says there is nothing to start.
    assert program.looks == 0


def test_the_status_asks_with_its_own_timeout_and_holds_a_whole_answer() -> None:
    """
    Given  a server that answers with its models and its version
    When   ollama_status is asked
    Then   it is asked with the status line's timeout, and the answer becomes the snapshot the
           rest of the app reads
    """
    port = FakeOllamaServer(answer=_serving("qwen3:8b"))
    svc = service_over(port, clock=_Clock())

    svc.ollama_status("http://127.0.0.1:11434")

    assert port.timeouts == [STATUS_TIMEOUT_S]
    held = svc.cached_snapshot("http://127.0.0.1:11434")
    assert held is not None
    assert held.tags == ["qwen3:8b"]


@pytest.mark.parametrize(
    "answer",
    [
        ServerSnapshot(unreachable=check_cannot_connect("http://127.0.0.1:11434")),
        _serving("qwen3:8b", version=""),
    ],
    ids=["no answer in time", "no version in time"],
)
def test_a_status_look_that_got_no_whole_answer_keeps_the_held_snapshot(
    answer: ServerSnapshot,
) -> None:
    """
    Given  a snapshot the app holds, and a status look that gets no answer, or one without
           the version, in its time
    When   ollama_status is asked
    Then   the held snapshot stays as it was, so a slow look never wipes the models a run
           would use or the version the speed measurements are compared with
    """
    port = FakeOllamaServer(answer=_serving("qwen3:8b", "llama3.2:latest"))
    svc = service_over(port, clock=_Clock())
    svc.snapshot("http://127.0.0.1:11434")
    port.answer = answer

    svc.ollama_status("http://127.0.0.1:11434")

    held = svc.cached_snapshot("http://127.0.0.1:11434")
    assert held is not None
    assert (held.version, held.tags) == ("0.12.3", ["qwen3:8b", "llama3.2:latest"])


def test_ollama_status_looks_for_the_program_only_when_nothing_answered() -> None:
    """
    Given  a local address that does not answer, and an installed program
    When   ollama_status is asked
    Then   it says not running and offers to start it, and the version stays empty
    """
    port = FakeOllamaServer(
        answer=ServerSnapshot(unreachable=check_cannot_connect("http://127.0.0.1:11434"))
    )
    program = FakeOllamaProgram(found=True, startable=True)

    status = service_over(port, program=program).ollama_status("http://127.0.0.1:11434")

    assert status.state is OllamaState.NOT_RUNNING
    assert (status.version, status.model_count, status.can_start) == ("", None, True)
    assert program.looks == 1


def test_ollama_status_says_what_it_found_where_it_could_not_start_it() -> None:
    """
    Given  a local address that answers nothing, and no Ollama program on this computer
    When   ollama_status is asked
    Then   it says not found and offers no button, since there is nothing to start
    """
    port = FakeOllamaServer(
        answer=ServerSnapshot(unreachable=check_cannot_connect("http://127.0.0.1:11434"))
    )

    status = service_over(port, program=FakeOllamaProgram(found=False)).ollama_status(
        "http://127.0.0.1:11434"
    )

    assert status.state is OllamaState.NOT_FOUND
    assert status.can_start is False


def test_start_ollama_does_nothing_without_a_program() -> None:
    """
    Given  a computer where no Ollama program was found
    When   start_ollama is called
    Then   nothing is started, so no error is raised for a teacher who has none
    """
    program = FakeOllamaProgram(found=False)

    service_over(FakeOllamaServer(), program=program).start_ollama()

    assert program.starts == []


def test_start_ollama_starts_the_program_where_the_platform_allows_it() -> None:
    """
    Given  an installed Ollama program on a platform where the app may start it
    When   start_ollama is called
    Then   the program is started
    """
    program = FakeOllamaProgram(found=True, startable=True)

    service_over(FakeOllamaServer(), program=program).start_ollama()

    assert program.starts == ["started"]


def test_free_disk_is_asked_of_the_program_the_models_go_on() -> None:
    """
    Given  a program whose models folder sits on a disk with 42 GB free
    When   the free space is asked for
    Then   the answer is the program's, since a download lands on that disk
    """
    svc = service_over(FakeOllamaServer(), program=FakeOllamaProgram(free_gb=42.0))

    assert svc.free_disk_gb() == 42.0


# ── Finding a server ─────────────────────────────────────────────────────────


def test_the_network_is_searched_only_when_it_was_asked_for() -> None:
    """
    Given  a computer holding one server, and a network holding another
    When   the servers are searched for, on this computer and then across the network
    Then   only the second search asks the network, and each hit is reported once
    """
    here = DiscoveredServer("http://127.0.0.1:11434", ServerKind.THIS_COMPUTER)
    away = DiscoveredServer("http://192.168.1.20:11434", ServerKind.NETWORK)
    # The search of the network offers the server of this computer again: it is a hit there too.
    discovery = FakeServerDiscovery(here=[here], on_network=[here, away])
    svc = service_over(FakeOllamaServer(), discovery=discovery)
    reported: list[DiscoveredServer] = []

    quiet = svc.discover_ollama_servers()
    wide = svc.discover_ollama_servers(DiscoveryScope.NETWORK, on_found=reported.append)

    assert quiet == [here]
    # Only the second search asks the network.
    assert discovery.network_searches == [None]
    # A hit of the network is reported as it arrives, so a window can show it while it runs.
    assert away in reported
    # The list a window shows holds each server once, though the network offered one of them again.
    assert [server.url for server in wide] == [here.url, away.url]


def test_a_network_search_can_be_stopped() -> None:
    """
    Given  a teacher who closes the search while the network is being asked
    When   the network search runs
    Then   it is given the event that ends it, and the network search is handed on as it is
    """
    stop = threading.Event()
    discovery = FakeServerDiscovery()
    svc = service_over(FakeOllamaServer(), discovery=discovery)

    svc.discover_ollama_servers(DiscoveryScope.NETWORK, stop_event=stop)

    assert discovery.network_searches == [stop]


# ── What the service remembers of a server ───────────────────────────────────


def test_a_second_look_within_the_lifetime_asks_nothing(
    port: FakeOllamaServer, svc: OllamaServerService
) -> None:
    """
    Given  a server that answered what it has installed
    When   the same address is asked again, the answer being younger than the service allows
    Then   the server is not asked a second time, and both answers are the same one
    """
    first = svc.snapshot("http://127.0.0.1:11434")
    second = svc.snapshot("http://127.0.0.1:11434")

    assert second is first
    assert port.calls == 1
    assert (first.tags, first.version) == (["qwen3:8b"], "0.12.3")


def test_a_look_after_the_lifetime_asks_the_server_again(
    port: FakeOllamaServer, svc: OllamaServerService, clock: _Clock
) -> None:
    """
    Given  a held answer
    When   more time passed than the service keeps an answer for, and a model was pulled in a
           terminal meanwhile
    Then   the server is asked again and the new model is there
    """
    svc.snapshot("http://127.0.0.1:11434")
    port.answer = _serving("qwen3:8b", "gemma3:12b")

    clock.advance(SNAPSHOT_TTL_S + 1)

    assert svc.snapshot("http://127.0.0.1:11434").tags == ["qwen3:8b", "gemma3:12b"]
    assert port.calls == 2


def test_asking_for_no_age_asks_the_server_every_time(
    port: FakeOllamaServer, svc: OllamaServerService
) -> None:
    """
    Given  a held answer
    When   a snapshot is taken with ``max_age=0``, as a run's own check does
    Then   the server is asked again although the answer is fresh
    """
    svc.snapshot("http://127.0.0.1:11434")
    svc.snapshot("http://127.0.0.1:11434", max_age=0)

    assert port.calls == 2


def test_the_timeout_of_the_ask_reaches_the_port(
    port: FakeOllamaServer, svc: OllamaServerService
) -> None:
    """
    Given  a caller that bounds its request, as the status line does
    When   it asks for the server's models
    Then   the port asks with that timeout, and says nothing of its own
    """
    svc.snapshot("http://127.0.0.1:11434", timeout=2.5)

    assert port.timeouts == [2.5]


def test_a_server_that_did_not_answer_replaces_what_was_held(
    port: FakeOllamaServer, svc: OllamaServerService
) -> None:
    """
    Given  a server whose answer is held
    When   it is gone and the service asks it again
    Then   the held answer is the unreachable one, so a reader can tell "gone" from "not asked"
    """
    svc.snapshot("http://127.0.0.1:11434")
    port.answer = ServerSnapshot(unreachable=check_cannot_connect("http://127.0.0.1:11434"))

    gone = svc.snapshot("http://127.0.0.1:11434", max_age=0)

    assert gone.tags == []
    assert gone.unreachable is not None
    assert svc.cached_snapshot("http://127.0.0.1:11434") is gone


def test_an_answer_with_no_model_is_held_but_asked_again(
    port: FakeOllamaServer, svc: OllamaServerService
) -> None:
    """
    Given  a server whose models were all removed since its answer was held
    When   it is asked again, and once more within the lifetime
    Then   the empty answer replaces the old list, and the next look asks again, so a model
           pulled in a terminal shows at once
    """
    svc.snapshot("http://127.0.0.1:11434")
    port.answer = _serving()

    empty = svc.snapshot("http://127.0.0.1:11434", max_age=0)
    svc.snapshot("http://127.0.0.1:11434")

    assert (empty.tags, empty.unreachable) == ([], None)
    assert svc.cached_snapshot("http://127.0.0.1:11434").tags == []
    assert port.calls == 3


def test_a_held_answer_is_read_without_asking_the_server(
    port: FakeOllamaServer, svc: OllamaServerService, clock: _Clock
) -> None:
    """
    Given  a held answer
    When   it is read back, once as it is and once with an age limit it has outgrown
    Then   neither asks the server, and the limit hides the one that is too old to it
    """
    svc.snapshot("http://127.0.0.1:11434")
    asked = port.calls

    clock.advance(60)

    assert svc.cached_snapshot("http://127.0.0.1:11434").tags == ["qwen3:8b"]
    assert svc.cached_snapshot("http://127.0.0.1:11434", max_age=30) is None
    assert port.calls == asked


def test_a_pull_forgets_the_server(port: FakeOllamaServer, svc: OllamaServerService) -> None:
    """
    Given  a held answer
    When   a model is pulled from the server
    Then   nothing is held for it any more, so the next look lists what the pull installed
    """
    svc.snapshot("http://127.0.0.1:11434")
    port.answer = _serving("qwen3:8b", "gemma3:12b")

    svc.pull_ollama_model("http://127.0.0.1:11434", "gemma3:12b")

    assert port.pulled == ["gemma3:12b"]
    assert svc.cached_snapshot("http://127.0.0.1:11434") is None
    assert svc.snapshot("http://127.0.0.1:11434").tags == ["qwen3:8b", "gemma3:12b"]


def test_a_pull_that_failed_forgets_the_server_too(
    port: FakeOllamaServer, svc: OllamaServerService
) -> None:
    """
    Given  a held answer
    When   a pull fails (a stopped one ends the same way)
    Then   nothing is held for it any more, because a failed pull may have installed part of it
    """
    svc.snapshot("http://127.0.0.1:11434")
    port.pull_error = OCRError(detail("the download broke"))

    with pytest.raises(OCRError):
        svc.pull_ollama_model("http://127.0.0.1:11434", "broken:latest")

    assert svc.cached_snapshot("http://127.0.0.1:11434") is None


def test_an_answer_asked_for_before_a_pull_is_not_kept() -> None:
    """
    Given  a request for the server's models that is still waiting
    When   a pull forgets the server before the answer arrives
    Then   that answer is not kept: it may list what the server had before the pull
    """
    port = _GatedServer(answer=_serving("qwen3:8b"))
    svc = service_over(port)
    asking = threading.Thread(target=lambda: svc.snapshot("http://127.0.0.1:11434"), daemon=True)

    asking.start()
    try:
        assert port.started.wait(timeout=5)
        svc.forget("http://127.0.0.1:11434")  # what a pull does, during the request
    finally:
        port.release.set()
        asking.join(timeout=10)

    assert not asking.is_alive()
    assert svc.cached_snapshot("http://127.0.0.1:11434") is None


def test_capabilities_of_a_server_that_is_gone_end_the_asking() -> None:
    """
    Given  a server that is gone
    When   a model's capabilities are asked for with a short timeout
    Then   the service says it is unreachable after the one request for its models, which ran
           with that timeout, and never asks what a model can do
    """
    port = FakeOllamaServer(
        answer=ServerSnapshot(unreachable=check_cannot_connect("http://127.0.0.1:11434"))
    )
    svc = service_over(port)

    with pytest.raises(OllamaUnreachableError):
        svc.capabilities("http://127.0.0.1:11434", "qwen3:8b", timeout=1.5)

    assert port.timeouts == [1.5]
    assert port.asked == []


def test_a_model_is_asked_what_it_can_do_once_per_digest() -> None:
    """
    Given  a server holding a model that can read images
    When   its capabilities are asked for twice
    Then   the server is asked once and both answers say the same
    """
    port = FakeOllamaServer(
        answer=_serving("qwen3:8b"), capabilities=lambda _tag: frozenset({"completion", "vision"})
    )
    svc = service_over(port)

    first = svc.capabilities("http://127.0.0.1:11434", "qwen3:8b", timeout=5)
    second = svc.capabilities("http://127.0.0.1:11434", "qwen3:8b", timeout=5)

    assert first == second == frozenset({"completion", "vision"})
    assert port.asked == ["qwen3:8b"]
    assert port.capability_timeouts == [5]


def test_a_tag_pulled_again_is_asked_again(
    port: FakeOllamaServer, svc: OllamaServerService
) -> None:
    """
    Given  a tag whose capabilities are held
    When   the same tag is pulled again, so the server reports another digest
    Then   the model is described again, because a tag is a name that can be re-pointed
    """
    port.capabilities_answers = lambda _tag: frozenset({"completion"})
    svc.capabilities("http://127.0.0.1:11434", "qwen3:8b", timeout=5)

    port.answer = ServerSnapshot(models=(InstalledModel(tag="qwen3:8b", digest=_REPULLED_DIGEST),))
    port.capabilities_answers = lambda _tag: frozenset({"completion", "vision"})
    svc.forget("http://127.0.0.1:11434")  # what the pull itself does

    assert svc.capabilities("http://127.0.0.1:11434", "qwen3:8b", timeout=5) == frozenset(
        {"completion", "vision"}
    )
    assert port.asked == ["qwen3:8b", "qwen3:8b"]


def test_a_capability_answer_the_server_cannot_give_is_not_held() -> None:
    """
    Given  a model the server reports neither capabilities nor families for
    When   its capabilities are asked for twice
    Then   the server is asked both times and says nothing each time
    """
    port = FakeOllamaServer(answer=_serving("qwen3:8b"), capabilities=lambda _tag: None)
    svc = service_over(port)

    assert svc.capabilities("http://127.0.0.1:11434", "qwen3:8b", timeout=5) is None
    assert svc.capabilities("http://127.0.0.1:11434", "qwen3:8b", timeout=5) is None
    assert port.asked == ["qwen3:8b", "qwen3:8b"]


def test_a_held_answer_is_read_while_the_server_is_being_asked() -> None:
    """
    Given  a held answer, and a server that has not answered the next ask yet
    When   a background thread asks it again and the GUI thread reads what is held meanwhile
    Then   the read returns while the request still waits: the lock guards the answers,
           never the request
    """
    port = _GatedServer()
    svc = service_over(port)
    svc.hold("http://127.0.0.1:11434", _serving("qwen3:8b"), generation=0)

    asking = threading.Thread(
        target=lambda: svc.snapshot("http://127.0.0.1:11434", max_age=0), daemon=True
    )
    asking.start()
    try:
        assert port.started.wait(timeout=5)
        held = svc.cached_snapshot("http://127.0.0.1:11434")
        still_asking = asking.is_alive()
    finally:
        port.release.set()
        asking.join(timeout=10)

    assert held is not None and held.tags == ["qwen3:8b"]
    assert still_asking
    assert not asking.is_alive()


# ── What is in memory ────────────────────────────────────────────────────────


def _loaded(name: str, expires_at: str) -> LoadedModel:
    """Return a model in the server's memory, expiring at *expires_at*."""
    return LoadedModel(name=name, size_bytes=1, size_vram_bytes=1, expires_at=expires_at)


def test_a_model_whose_expiry_moved_since_the_previous_look_is_generating(
    port: FakeOllamaServer, svc: OllamaServerService
) -> None:
    """
    Given  a server that first lists a model as idle and then as generating
    When   what it holds in memory is asked for twice
    Then   the service names the generating model, though the port keeps no memory of its own
    """
    port.activity_answer = ServerActivity(loaded=(_loaded("qwen3.5:9b", "10:00"),))

    assert svc.activity("http://127.0.0.1:11434").busy == ()
    port.activity_answer = ServerActivity(loaded=(_loaded("qwen3.5:9b", "10:05"),))

    assert svc.activity("http://127.0.0.1:11434").busy == ("qwen3.5:9b",)


def test_the_reason_to_wait_names_the_model_that_is_generating(
    port: FakeOllamaServer, svc: OllamaServerService
) -> None:
    """
    Given  two models in memory, one of them generating
    When   the reason a third has to wait is asked for
    Then   it says it is queued behind the generating one, not behind any other
    """
    port.activity_answer = ServerActivity(
        loaded=(_loaded("idle:1b", "10:00"), _loaded("busy:9b", "10:00"))
    )
    svc.activity("http://127.0.0.1:11434")
    port.activity_answer = ServerActivity(
        loaded=(_loaded("idle:1b", "10:00"), _loaded("busy:9b", "10:07"))
    )

    wait = svc.wait_for("http://127.0.0.1:11434", "wanted:3b")

    assert wait.other == "busy:9b"


def test_an_unreachable_server_reports_nothing_loaded_and_nothing_busy(
    port: FakeOllamaServer, svc: OllamaServerService
) -> None:
    """
    Given  a server that cannot be asked what is in memory
    When   the service is asked for its activity
    Then   it answers "not reachable" and remembers no expiry, so a restart is not read as busy
    """
    port.activity_answer = ServerActivity(reachable=False)

    activity = svc.activity("http://127.0.0.1:11434")

    assert activity.reachable is False
    assert (activity.loaded, activity.busy) == ((), ())


def test_unloading_a_model_drops_it_from_the_servers_memory(
    port: FakeOllamaServer, svc: OllamaServerService
) -> None:
    """
    Given  a service over a server
    When   a model is unloaded
    Then   the port is asked to drop it, and the service keeps nothing about it
    """
    svc.unload("http://127.0.0.1:11434", "qwen3.5:9b")

    assert port.unloaded == ["qwen3.5:9b"]
