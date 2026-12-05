"""The measuring run of ``fit``: one load and one short request per window and model.

``tools/verify_model_catalog.py`` parses arguments and prints the header and the tally; the walk
over the models lives here.  :class:`FitRun` measures each model through
:func:`~.model_fit.measure_tag` and says what its records hold before it starts the next one.

A model whose measurement fails is flagged and the run goes on: its failure says nothing about the
next model.  A memory agent that stopped answering and a server that cannot be reached end the run,
because every model after them would fail the same way.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from teachers_teammate.domain.context_budget import BASE_NUM_CTX, CONTEXT_STEPS
from teachers_teammate.domain.model_catalog import OLLAMA_CATALOG
from teachers_teammate.exceptions import OCRError, OllamaUnreachableError

from ..core.sizes import FitRecord, FitStore
from ..run import defaults
from ..run.agent_client import AgentConnection, AgentError
from .model_fit import FitMeasureError, SendRequest, measure_tag, record_line
from .model_fit import report_lines as fit_report_lines
from .say import Say

if TYPE_CHECKING:
    from ..run.measure import ServerProbe


@dataclass(frozen=True)
class Measured:
    """The tally of a measuring run."""

    measured: int
    """How many models were measured, or found measured at every window."""
    failed: tuple[str, ...]
    """The models whose measurement failed; the run went on with the next one."""
    stopped: bool = False
    """Whether the run could not go on; its last line says why."""


@dataclass
class FitRun:
    """What a measuring run needs: the store, the machine, the server and the agent to ask.

    The windows and the device are not fields: a run at the processor measures the base window
    only, a run on the card walks :data:`~teachers_teammate.domain.context_budget.CONTEXT_STEPS`.
    """

    url: str
    """The server measured, for the line that says it cannot be reached."""
    store: FitStore
    machine: str
    probe: ServerProbe
    requests: SendRequest
    say: Say
    temperature: float | None = None
    """The temperature the measurements are made at, or ``None`` for each model's own."""
    agent: AgentConnection | None = None
    again: bool = False
    """Whether a window that is already stored is measured again."""
    cpu_only: bool = False
    """Whether the model is kept off the card, so the record says how fast the processor runs it."""

    def measure(self, tags: Sequence[str]) -> Measured:
        """Measure every model in *tags* at every window and return the tally."""
        measured = 0
        failed: list[str] = []
        for tag in tags:
            temperature = defaults.temperature_for(tag, self.temperature)
            try:
                made = measure_tag(
                    probe=self.probe,
                    requests=self.requests,
                    agent=None if self.agent is None else self.agent.client,
                    agent_info=None if self.agent is None else self.agent.info,
                    store=self.store,
                    machine=self.machine,
                    tag=tag,
                    temperature=temperature,
                    steps=(BASE_NUM_CTX,) if self.cpu_only else CONTEXT_STEPS,
                    again=self.again,
                    cpu_only=self.cpu_only,
                )
            except AgentError as error:
                self.say(
                    f"{tag}: the memory agent stopped answering ({error}); nothing more measured"
                )
                return Measured(measured, tuple(failed), stopped=True)
            except (OllamaUnreachableError, OSError) as error:
                # An outage says nothing about the remaining models either.
                self.say(
                    f"the server at {self.url} cannot be reached ({error}); run again when it is up"
                )
                return Measured(measured, tuple(failed), stopped=True)
            except (OCRError, FitMeasureError) as error:
                self.say(f"{tag}: {error}")
                failed.append(tag)
                continue
            measured += 1
            self._report(tag, made)
        return Measured(measured, tuple(failed))

    def _report(self, tag: str, made: Sequence[FitRecord]) -> None:
        """Say the records just made of *tag*, and what the store now holds of a catalog model."""
        if not made:
            self.say(f"{tag}: already measured at every window")
            return
        for record in made:
            self.say(record_line(record))
        spec = next((spec for spec in OLLAMA_CATALOG if spec.tag == tag), None)
        if spec is None:
            return
        device = "cpu" if self.cpu_only else "gpu"
        stored = [
            record
            for record in self.store.records()
            if record.tag == tag and record.machine == self.machine and record.device == device
        ]
        for line in fit_report_lines(tag, stored, catalog_memory_gb=spec.memory_gb):
            self.say(line)


__all__ = ["FitRun", "Measured"]
