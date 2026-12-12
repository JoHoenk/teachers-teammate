"""The Ollama server port, realised over the client: one request, one client.

:class:`~teachers_teammate.application.ports.OllamaServer` keeps nothing between calls, so each
call builds the client of the address it names.  ``OllamaClient`` is one connection's worth of
state — the timeout, the stop event, the expiry a run polls for — and the run and the speed test
build their own for the streaming they do; this adapter is what the services ask.  The factory is
handed in, as everywhere else: only the composition root names the client.
"""

from __future__ import annotations

from collections.abc import Callable
import threading

from ..application.ports import OllamaClientFactory
from ..domain.ollama_snapshot import ServerSnapshot
from ..domain.system_facts import ServerActivity
from .ollama_client import OllamaClient

NANOSECONDS = 1e9
"""What one second is in the durations the server reports: it counts nanoseconds."""


class OllamaServerClient:
    """Every ask of one Ollama server, answered by a client built for that one ask."""

    def __init__(self, client: OllamaClientFactory[OllamaClient]) -> None:
        """Create the adapter over the factory the composition hands in.

        Args:
            client: Builds the client of one address; the composition passes ``OllamaClient``.
        """
        self._client = client

    def snapshot(self, url: str, *, timeout: float | None = None) -> ServerSnapshot:
        """Return what the server at *url* has installed.

        Never raises: a server that cannot be asked says why in the answer's ``unreachable``.
        """
        return self._client(url, timeout=timeout).snapshot()

    def capabilities(self, url: str, tag: str, *, timeout: float) -> frozenset[str] | None:
        """Return what *tag* can do at *url*, or ``None`` when the server cannot say."""
        return self._client(url, timeout=timeout).model_capabilities(tag)

    def activity(self, url: str, model: str = "") -> ServerActivity:
        """Return what the server at *url* holds in memory.

        The models a fresh client has no previous look to compare with are none, so this answer
        never calls one of them busy: what a model is doing between two looks is the service's
        memory.
        """
        return self._client(url).activity(model)

    def pull(
        self,
        url: str,
        tag: str,
        *,
        on_progress: Callable[[str, float, float], None] | None = None,
        stop: threading.Event | None = None,
    ) -> None:
        """Pull (download) *tag* from the server at *url*.

        Raises:
            :exc:`~teachers_teammate.exceptions.OCRError`: the pull failed, or *stop* was set.
        """
        self._client(url).pull(tag, on_progress, stop)

    def unload(self, url: str, model: str) -> None:
        """Drop *model* out of the server's memory at *url*; never raises."""
        self._client(url).unload(model)

    def warm_up(
        self, url: str, model: str, *, num_ctx: int, stop: threading.Event | None = None
    ) -> float | None:
        """Load *model* at *url* and return how long loading took, ``None`` when it was loaded.

        A model already in memory costs no load, and its ``load_duration`` would report the
        moment of the request rather than the loading: a second look is what tells a model that
        was loaded for this test from one that was already there.
        """
        client = self._client(url, cancel_event=stop)
        if client.activity().has(model):
            return None
        return client.warm_up(model, num_ctx=num_ctx).load_duration / NANOSECONDS
