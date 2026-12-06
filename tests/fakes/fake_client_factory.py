"""A client factory for tests: it builds a real client and remembers what it was given.

What a run adds to the client it asks a factory for — the stop event that abandons the model
check, which "Stop now" sets like any other request's — is only visible where the client is built.
A job's own client is the root's, built from the job.  This factory is the run's place, so a test
can read it back.
"""

from __future__ import annotations

from dataclasses import dataclass
import threading

from teachers_teammate.infrastructure.ollama_client import OllamaClient


@dataclass(frozen=True)
class ClientBuild:
    """What one build was asked for: the address, the event and the timeout."""

    url: str
    cancel_event: threading.Event | None
    timeout: float | None


class RecordingClientFactory:
    """The app's factory, recording every build; the client it returns is the real one."""

    def __init__(self) -> None:
        self.builds: list[ClientBuild] = []

    def __call__(
        self,
        url: str,
        *,
        cancel_event: threading.Event | None = None,
        timeout: float | None = None,
    ) -> OllamaClient:
        """Build the client of *url* with what the caller passes, and remember it."""
        self.builds.append(ClientBuild(url, cancel_event, timeout))
        return OllamaClient(url, cancel_event=cancel_event, timeout=timeout)

    def only_build(self) -> ClientBuild:
        """Return the one build that happened."""
        (build,) = self.builds
        return build
