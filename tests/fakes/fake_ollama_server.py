"""The Ollama server port as a test scripts it: the answers it gives, and what it was asked.

``OllamaServer`` is the port every service that talks to a server takes, so a test hands in one of
these instead of patching the client: no request leaves the test, and each ask is recorded.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import threading

from teachers_teammate.application.ports import OllamaServer
from teachers_teammate.domain.ollama_address import is_local_ollama_url
from teachers_teammate.domain.ollama_discovery import WaitDetail
from teachers_teammate.domain.ollama_snapshot import (
    SNAPSHOT_TTL_S,
    InstalledModel,
    ServerSnapshot,
)
from teachers_teammate.domain.system_facts import ServerActivity
from teachers_teammate.interfaces import ConnectionCheck


class FakeOllamaServer:
    """The server at every address: what a test scripted, and the asks it recorded."""

    def __init__(
        self,
        *,
        answer: ServerSnapshot | None = None,
        capabilities: Callable[[str], frozenset[str] | None] | None = None,
        connection: ConnectionCheck | None = None,
        sizes: Mapping[str, int] | None = None,
        activity: ServerActivity | None = None,
        wait: WaitDetail | None = None,
    ) -> None:
        #: What ``snapshot`` answers, and what ``cached_snapshot`` holds once it was asked.
        self.answer = answer if answer is not None else ServerSnapshot()
        self.held: ServerSnapshot | None = None
        #: How often the server was asked for a snapshot, and how often it was forgotten.
        self.calls = 0
        self.forgets = 0
        self.forgotten: list[str] = []
        #: What ``capabilities`` answers per tag; a tag it was not scripted for raises.
        self._caps = capabilities
        self.asked: list[str] = []
        self.timeouts: list[float] = []
        self.cached_only_calls: list[bool] = []
        #: What the app pulled, unloaded, and what the other answers are.
        self.pulled: list[str] = []
        self.unloaded: list[str] = []
        self.sizes = dict(sizes or {})
        self.activity_answer = activity if activity is not None else ServerActivity()
        self.wait_answer = wait if wait is not None else WaitDetail()
        self.connection = connection if connection is not None else ConnectionCheck(True, True, "")
        #: ``None`` answers as the address rule does; ``True`` or ``False`` overrides it.
        self.is_local_answer: bool | None = None
        self.program_installed = True
        self.startable = False

    def snapshot(
        self, url: str, *, max_age: float = SNAPSHOT_TTL_S, timeout: float | None = None
    ) -> ServerSnapshot:
        """Return the scripted answer, asking only when no answer that lists models is held.

        ``max_age=0`` asks, as the real service does.  Time does not pass inside a test, so any
        other age reuses what was held.
        """
        _ = url, timeout
        if self.held is not None and self.held.models and max_age != 0:
            return self.held
        self.calls += 1
        self.held = self.answer
        return self.answer

    def cached_snapshot(self, url: str, *, max_age: float | None = None) -> ServerSnapshot | None:
        """Return what was held, or the scripted answer when it says something."""
        _ = url, max_age
        if self.held is not None:
            return self.held
        answer = self.answer
        return None if not (answer.models or answer.version or answer.unreachable) else answer

    def forget(self, url: str) -> None:
        """Forget what was held, counting the generation forward."""
        self.held = None
        self.forgets += 1
        self.forgotten.append(url)

    def generation(self, url: str) -> int:
        """Return how often the server was forgotten."""
        _ = url
        return self.forgets

    def hold(self, url: str, snapshot: ServerSnapshot, *, generation: int) -> None:
        """Keep *snapshot*, unless the server was forgotten since *generation*."""
        _ = url
        if generation == self.forgets:
            self.held = snapshot

    def capabilities(
        self, url: str, tag: str, *, timeout: float, cached_only: bool = False
    ) -> frozenset[str] | None:
        """Return what *tag* can do, recording the ask.

        ``cached_only`` answers ``None``, as the real service does when it holds no answer: the
        server is not contacted.
        """
        _ = url
        self.timeouts.append(timeout)
        self.cached_only_calls.append(cached_only)
        if cached_only:
            return None
        self.asked.append(tag)
        if self._caps is None:
            raise AssertionError(f"the server was asked about {tag!r}")
        return self._caps(tag)

    def list_ollama_model_sizes(self, url: str) -> dict[str, int]:
        """Return the scripted ``{tag: size_bytes}``."""
        _ = url
        return dict(self.sizes)

    def activity(self, url: str, model: str = "") -> ServerActivity:
        """Return the scripted ``/api/ps`` answer."""
        _ = url, model
        return self.activity_answer

    def wait_for(self, url: str, model: str) -> WaitDetail:
        """Return the scripted reason to wait, or nothing."""
        _ = url, model
        return self.wait_answer

    def pull_ollama_model(
        self,
        url: str,
        model_name: str,
        progress_cb: Callable[[str, float, float], None] | None = None,
        abort_event: threading.Event | None = None,
    ) -> None:
        """Record the pull, as a server that answers it at once."""
        _ = url, abort_event
        self.pulled.append(model_name)
        if progress_cb is not None:
            progress_cb("success", 1.0, 1.0)

    def unload(self, url: str, model: str) -> None:
        """Record that *model* was dropped out of the server's memory."""
        _ = url
        self.unloaded.append(model)

    def check_connection(self, url: str, model: str = "") -> ConnectionCheck:
        """Return the scripted connection check."""
        _ = url, model
        return self.connection

    def is_local(self, url: str, *, include_wsl_host: bool = False) -> bool:
        """Answer as the address rule does, unless the test scripted an answer."""
        if self.is_local_answer is not None:
            return self.is_local_answer
        _ = include_wsl_host
        return is_local_ollama_url(url, own_addresses=tuple, windows_hosts=tuple)

    def program_found(self) -> bool:
        """Return whether the scripted computer has the Ollama program."""
        return self.program_installed

    def can_start(self) -> bool:
        """Return whether the app may start Ollama here."""
        return self.startable


def as_ollama_server(server: FakeOllamaServer) -> OllamaServer:
    """Return *server* as the port the services take, so the type checker holds it to it."""
    return server


def snapshot_of(version: str, digests: Mapping[str, str]) -> ServerSnapshot:
    """Return the answer a server with *version* and *digests* would give."""
    return ServerSnapshot(
        version=version,
        models=tuple(InstalledModel(tag=tag, digest=digest) for tag, digest in digests.items()),
    )
