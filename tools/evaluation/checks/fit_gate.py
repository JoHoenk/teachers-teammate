"""The size limit a screen applies before it sends the first request of a model.

A screen that cannot fit the model on the card says nothing about the model, so the limit is
applied first.  A model with no record at the checked window is measured now, exactly as ``fit``
does — unload, settle, one short request, ``/api/ps``, close — so the screen never decides on a
guess, and the record it makes is there for the next screen.

``tools/verify_model_catalog.py`` parses arguments and prints; the gate lives here and says its
lines through the :data:`~.say.Say` it is given, so it can be driven without the command line.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from teachers_teammate.exceptions import OCRError

from ..core.sizes import FitRecord, FitStore, size_for_decision
from ..run import defaults
from ..run.agent_client import AgentConnection, connect_agent
from ..run.measure import ServerBusyError
from .model_fit import (
    FitLimit,
    FitMeasureError,
    SendRequest,
    fit_failure,
    fit_line,
    measure_tag,
    within,
)
from .say import Say
from .smoke import Smoke

if TYPE_CHECKING:
    from ..run.measure import ServerProbe


@dataclass
class FitGate:
    """The size limit a screen applies before it sends the first request of a model.

    A model with no record at the checked window is measured now, exactly as ``fit`` does, so the
    screen never decides on a guess: unload, settle, one short request, ``/api/ps``, close.  The
    smoke check's first request then finds the model loaded at the same window, so the measurement
    costs no extra load.
    """

    store: FitStore | None
    """The size measurements; ``None`` only when the limit is off, which never reads them."""
    limit: FitLimit
    probe: ServerProbe
    requests: SendRequest
    """How the gate sends its one measuring request and hears what it cost."""
    machine: str
    say: Say
    agent_url: str | None = None
    token_file: Path | None = None
    timeout: float = 600.0
    _connection: AgentConnection | None = None

    def check(self, tag: str, window: int) -> Smoke | None:
        """Return the failure that stops a setup, or ``None``.

        A model within the limit gets one line saying what it needs.  A model above it fails the
        setup before any request, because a screen that cannot fit the card says nothing about the
        model.  A server that cannot be measured is a warning: the screen is worth more than the
        figure.
        """
        if self.limit.max_size_gb is None or self.store is None:
            return None
        digest = str(self.probe.model_info(tag).get("digest", ""))
        record = size_for_decision(self.store.records(), tag=tag, digest=digest, num_ctx=window)
        if record is None:
            record = self._measure(tag, window)
        if record is None:
            return None
        if not within(record, self.limit):
            reason = fit_failure(record, self.limit)
            return Smoke(passed=False, hard=True, requests=0, reason=reason)
        self.say(f"  {fit_line(record, self.limit)}")
        if record.card is None:
            self.say("  no card reading: Ollama's size only")
        return None

    def _measure(self, tag: str, window: int) -> FitRecord | None:
        """Measure *tag* at *window* and append the record; ``None`` when it could not be."""
        if self.store is None:
            return self._unmeasured("pass --fit-store")
        if not self.machine:
            return self._unmeasured(
                "pass --machine ID, from the store's machines/, so the record names the machine "
                "it was made on"
            )
        # Only a connection that worked is kept: a model is never measured without the agent
        # that was named.
        if self.agent_url is not None and self._connection is None:
            try:
                self._connection = connect_agent(self.agent_url, self.token_file)
            except OSError as error:
                return self._unmeasured(
                    f"the memory agent at {self.agent_url} cannot be used ({error})"
                )
        connection = self._connection
        try:
            made = measure_tag(
                probe=self.probe,
                requests=self.requests,
                agent=None if connection is None else connection.client,
                agent_info=None if connection is None else connection.info,
                store=self.store,
                machine=self.machine,
                tag=tag,
                temperature=defaults.temperature_for(tag, None),
                steps=(window,),
                timeout=self.timeout,
            )
        except ServerBusyError as error:
            return self._unmeasured(f"the server is busy ({error})")
        except (OCRError, FitMeasureError, OSError) as error:
            return self._unmeasured(str(error))
        return made[-1] if made else None

    def _unmeasured(self, why: str) -> None:
        """Say why the fit could not be measured."""
        self.say(f"  could not measure the fit: {why}")


__all__ = ["FitGate"]
