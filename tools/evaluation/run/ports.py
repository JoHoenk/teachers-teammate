"""The seams between the checks and a real Ollama server, and the ones a measured run has.

A check of one model sends the app's own exchange over a
:class:`~teachers_teammate.application.ports.ModelPort`, so what it judges is what a run sends; a
recording wrapper (:mod:`.recording`) keeps what each request cost, and that is the whole seam.  A
run's protocol needs three more of the outside world: the server's own facts, the requests it has
made so far, and what the client was seeded with.
"""

from __future__ import annotations

from collections.abc import Callable
import time
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from teachers_teammate.application.ports import ModelPort

    from ..core.performance import LoadedModel, RequestStats


class ServerUnavailableError(RuntimeError):
    """The Ollama server cannot be reached, so nothing about a model can be judged.

    Raised instead of recording a failed request: a run that met an outage would otherwise write
    "the model failed" for every text it sent, and gate 1 would fail the model for good.
    """


# ── the seams of a measured run ───────────────────────────────────────────────


class ProbePort(Protocol):
    """What a run needs from the server: its version, a model's details, what is loaded."""

    def version(self) -> str:
        """Return the server's version."""

    def model_info(self, tag: str) -> dict:
        """Return digest, quantisation, parameter size and family of an installed *tag*."""

    def loaded(self) -> tuple[LoadedModel, ...]:
        """Return the models the server holds in memory right now."""

    def unload(self, name: str) -> None:
        """Ask the server to drop *name* from memory."""

    def unload_all(
        self, *, wait_s: float = 60.0, sleep: Callable[[float], None] = time.sleep
    ) -> None:
        """Unload every model and wait until the server reports none."""


class RequestRecorder(Protocol):
    """What :class:`MeasuredRun` needs of a recorded session: the seed and its requests."""

    @property
    def seed(self) -> int | None:
        """The seed sent with every request, if any."""

    def drain(self) -> tuple[RequestStats, ...]:
        """Return the requests recorded so far and forget them."""


class SessionRecorder(RequestRecorder, Protocol):
    """A recorded session that also watches the connections it is handed to."""

    def wrap(self, model: str, port: ModelPort) -> ModelPort:
        """Return *port* recording what it sends to *model* here."""
