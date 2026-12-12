"""The Ollama server port as a test scripts it: the answers it gives, and what it was asked.

``OllamaServer`` keeps nothing: it asks one address what it has, what a model can do and what is in
memory.  A test hands one of these to :class:`~teachers_teammate.application.ai_resources._servers.
OllamaServerService` instead of patching the client, so no request leaves the test, each ask is
recorded, and the service's own memory and policy stay the real ones.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import threading
import time

from teachers_teammate.application.ai_resources import OllamaServerService
from teachers_teammate.application.ports import OllamaServer
from teachers_teammate.domain.ollama_snapshot import InstalledModel, ServerSnapshot
from teachers_teammate.domain.system_facts import ServerActivity

from .._places import locate
from .fake_ollama_program import FakeOllamaProgram, as_ollama_program
from .fake_server_discovery import FakeServerDiscovery, as_server_discovery


class FakeOllamaServer:
    """The server at every address: what a test scripted, and the asks it recorded."""

    def __init__(
        self,
        *,
        answer: ServerSnapshot | None = None,
        capabilities: Callable[[str], frozenset[str] | None] | None = None,
        activity: ServerActivity | None = None,
        pull_error: BaseException | None = None,
    ) -> None:
        #: What ``snapshot`` answers.
        self.answer = answer if answer is not None else ServerSnapshot()
        #: How often a snapshot was asked for, and with what timeout.
        self.calls = 0
        self.timeouts: list[float | None] = []
        #: What ``capabilities`` answers per tag; a tag it was not scripted for raises.
        self.capabilities_answers = capabilities
        self.asked: list[str] = []
        self.capability_timeouts: list[float] = []
        #: What the app pulled, unloaded, and what ``/api/ps`` answers.
        self.pulled: list[str] = []
        self.unloaded: list[str] = []
        self.activity_answer = activity if activity is not None else ServerActivity()
        self.activity_calls = 0
        #: A pull that fails with this, as a stopped or a broken download does.
        self.pull_error = pull_error
        #: What ``warm_up`` answers per model: how long loading took, and ``None`` for one that
        #: was already in memory.
        self.warm_up_answers: dict[str, float | None] = {}
        #: The models the app warmed up, in order.
        self.warmed: list[str] = []
        #: The window each of them was warmed up with.
        self.warmed_windows: list[int] = []

    def snapshot(self, url: str, *, timeout: float | None = None) -> ServerSnapshot:
        """Return the scripted answer, counting the ask."""
        _ = url
        self.calls += 1
        self.timeouts.append(timeout)
        return self.answer

    def capabilities(self, url: str, tag: str, *, timeout: float) -> frozenset[str] | None:
        """Return what *tag* can do, recording the ask; an unscripted tag raises."""
        _ = url
        self.asked.append(tag)
        self.capability_timeouts.append(timeout)
        if self.capabilities_answers is None:
            raise AssertionError(f"the server was asked about {tag!r}")
        return self.capabilities_answers(tag)

    def activity(self, url: str, model: str = "") -> ServerActivity:
        """Return the scripted ``/api/ps`` answer."""
        _ = url, model
        self.activity_calls += 1
        return self.activity_answer

    def pull(
        self,
        url: str,
        tag: str,
        *,
        on_progress: Callable[[str, float, float], None] | None = None,
        stop: threading.Event | None = None,
    ) -> None:
        """Record the pull, as a server that answers it at once unless a failure was scripted."""
        _ = url, stop
        self.pulled.append(tag)
        if self.pull_error is not None:
            raise self.pull_error
        if on_progress is not None:
            on_progress("success", 1.0, 1.0)

    def unload(self, url: str, model: str) -> None:
        """Record that *model* was dropped out of the server's memory."""
        _ = url
        self.unloaded.append(model)

    def warm_up(
        self, url: str, model: str, *, num_ctx: int, stop: threading.Event | None = None
    ) -> float | None:
        """Record the warm-up and return what loading *model* was scripted to take."""
        _ = url, stop
        self.warmed.append(model)
        self.warmed_windows.append(num_ctx)
        return self.warm_up_answers.get(model)


def as_ollama_server(server: FakeOllamaServer) -> OllamaServer:
    """Return *server* as the port, so the type checker holds it to it."""
    return server


def service_over(
    server: FakeOllamaServer,
    *,
    clock: Callable[[], float] | None = None,
    program: FakeOllamaProgram | None = None,
    discovery: FakeServerDiscovery | None = None,
) -> OllamaServerService:
    """Return the app's server service over *server*, as the composition builds it.

    *program* and *discovery* are scripts of the two parts beside the server: without one, a
    program that is not installed and a computer that answers nothing, so nothing is looked for.
    """
    return OllamaServerService(
        server=as_ollama_server(server),
        program=as_ollama_program(program or FakeOllamaProgram(found=False)),
        discovery=as_server_discovery(discovery or FakeServerDiscovery()),
        clock=clock or time.monotonic,
        locate=locate,
    )


def snapshot_of(version: str, digests: Mapping[str, str]) -> ServerSnapshot:
    """Return the answer a server with *version* and *digests* would give."""
    return ServerSnapshot(
        version=version,
        models=tuple(InstalledModel(tag=tag, digest=digest) for tag, digest in digests.items()),
    )
