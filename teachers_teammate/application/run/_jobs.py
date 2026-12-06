"""One job's engines, asked for in one place: the run's, the comparison's, the speed test's.

What the text engines of one job are built from is
:class:`~teachers_teammate.application.run._parts.EngineJob`, and three callers ask for engines: a
run (:meth:`JobBuilder.run_engines`), the comparison (:meth:`JobBuilder.proofreading_unit`) and
the speed test (:meth:`JobBuilder.speed_test_engines`).  What they decide differently is here —
where a job sends, the privacy rule of reading a page, its context windows, its timeout, its
anonymizer and the notice of what was left out — so the composition root hands a caller's settings
over and words no rule of its own.

The engines themselves stay the root's: it hands its one assembly in
(``composition._engines_for``), and nothing here builds an adapter.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import threading
from typing import TYPE_CHECKING

from ...domain.run_events import Events, Remark
from ...settings_schema import DEFAULTS
from ..ai_resources import windows_of
from ..engines import JobAdditions, reading_refusal
from ._parts import EngineJob, JobPages, ServerNotes
from ._samples import RunStatsCollector, StepSampler

if TYPE_CHECKING:
    from ...config import Config
    from ...domain.context_budget import RunWindows
    from ...domain.engine_specs import ReadSpec
    from ...domain.ollama_address import ServerLocator
    from ...domain.request_figures import RequestFigures
    from ..ai_resources import SpeedChoices
    from ..engines import TextEngines
    from ..ports import NameHider, ProofreadingUnit, SpeedStore
    from ._parts import BuildEngines, NamesFor


def anonymizer_for(config: Config, *, names_for: NamesFor, events: Events | None) -> NameHider:
    """Return the anonymizer of *config*, saying what it left out to *events*.

    The one place a job reaches Privacy's anonymizer, so a run and a comparison hide the same
    names, and the notice of what was left out reaches whichever narrative is at hand.
    """
    anonymizer, notice = names_for(config)
    if notice is not None and events is not None:
        events(Remark(message=notice.message))
    return anonymizer


#: The notes of a job whose client says nothing of the server.
_NO_NOTES = ServerNotes()


class JobBuilder:
    """The one builder of one job's engines, over the parts every job shares.

    Built once by the composition root: the anonymizer's builder, Privacy's classification of a
    writing model, the locator that says whose computer a server is, the one sample store of this
    process, the root's assembly of the engines, and the context windows the advice resolves.
    """

    def __init__(
        self,
        *,
        names_for: NamesFor,
        llm_online: Callable[[str, str, str], bool],
        locate: ServerLocator,
        samples: SpeedStore,
        engines_for: BuildEngines,
        windows_for: Callable[[Config], RunWindows],
    ) -> None:
        """Hold what a run, a comparison and the speed test ask their engines for.

        Args:
            names_for: Privacy's anonymizer of one config, and what it left out.
            llm_online: ``(provider, model, ollama_url)`` → whether a request leaves this
                computer: the app's one answer, so a job and the privacy badge cannot disagree.
            locate: Says whose computer an Ollama address is, for the rule of reading a page.
            samples: The one sample store: a comparison's requests become samples of this
                computer's speed as a run's do.
            engines_for: The root's assembly of one job's text engines.
            windows_for: The context windows a run with one config uses.  It never probes: the
                comparison's key is the key a run writes.
        """
        self._names_for = names_for
        self._llm_online = llm_online
        self._locate = locate
        self._samples = samples
        self._engines_for = engines_for
        self._windows_for = windows_for

    # ── the three jobs ─────────────────────────────────────────────────────

    def run_engines(
        self,
        config: Config,
        *,
        events: Events,
        tmp_dir: Path,
        added: JobAdditions,
        refusal: Callable[[ReadSpec], str],
        windows: RunWindows,
        notes: ServerNotes = _NO_NOTES,
    ) -> TextEngines:
        """Return the engines a run asks for, over the server *config* names.

        *added* is what this run carries into the engines: its stop, its anonymizer and the sink
        of its samples.  *refusal* and *windows* are the run's own decisions, over this computer
        as it met it at start, and *notes* are what the engines' client says of the server.
        """
        return self._engines_for(
            self._job(
                config.ollama_url,
                config,
                events=events,
                pages=JobPages(tmp_dir=tmp_dir, save_steps=config.debug, refusal=refusal),
                added=added,
                windows=windows,
                notes=notes,
            )
        )

    def pageless_engines(
        self,
        config: Config,
        *,
        events: Events | None,
        added: JobAdditions,
        windows: RunWindows,
    ) -> TextEngines:
        """Return the engines of a job that reads no pages: they proofread and review only.

        What a comparison asks, and a test that needs the engines of a run without its pages.
        """
        return self._engines_for(
            self._job(
                config.ollama_url,
                config,
                events=events,
                pages=None,
                added=added,
                windows=windows,
            )
        )

    def proofreading_unit(
        self,
        config: Config,
        *,
        events: Events | None = None,
        stop_event: threading.Event | None = None,
    ) -> ProofreadingUnit:
        """Return the unit that proofreads one text with *config*, as a run's does.

        Built the way a run builds it: the same connections, the same context windows (the key
        computed elsewhere is the key a run writes) and the same proofreader, so what a
        comparison measures is what the teacher's run sends.  Setting *stop_event* ends the
        request that is waiting, as *Stop now* does in a run.
        """
        collector = RunStatsCollector(config.ollama_url, self._samples.add, self._samples.stamp)
        engines = self.pageless_engines(
            config,
            events=events,
            # What the answers report becomes samples of this machine's speed, as a run's do, so
            # the AI models page learns every model the teacher tried.
            added=JobAdditions(
                stop_event=stop_event,
                names=self._anonymizer_of(config, events),
                sampler=StepSampler(collector),
                figures=collector.record,
            ),
            windows=self._windows_for(config),
        )
        return engines.proofreader(engines.proofread_spec(config))

    def speed_test_engines(
        self,
        choices: SpeedChoices,
        *,
        stop_event: threading.Event | None,
        figures: Callable[[RequestFigures], None],
        tmp_dir: Path,
    ) -> TextEngines:
        """Return the engines a run with *choices* would use, over a server *stop_event* ends.

        A drawn page goes to the server the choices name, so the rule of reading a page is asked
        with that server and recognition on: what a run of those settings would meet.
        """
        url = choices.ollama_url
        return self._engines_for(
            self._job(
                url,
                None,
                events=None,
                pages=JobPages(
                    tmp_dir=tmp_dir,
                    save_steps=False,
                    refusal=lambda spec: reading_refusal(
                        spec.engine,
                        spec.model,
                        locate=self._locate,
                        ollama_url=url,
                        recognition=True,
                    ),
                ),
                added=JobAdditions(stop_event=stop_event, figures=figures),
                windows=windows_of(choices),
            )
        )

    # ── what one job is ────────────────────────────────────────────────────

    def _job(
        self,
        url: str,
        config: Config | None,
        *,
        events: Events | None,
        pages: JobPages | None,
        added: JobAdditions,
        windows: RunWindows,
        notes: ServerNotes = _NO_NOTES,
    ) -> EngineJob:
        """Return one job: the server it asks, the settings it reads with, what it adds.

        The one place a job is put together.  *config* is the settings a run and a comparison
        have; the speed test measures a drawn page and has none, so it takes the default timeout.
        """
        return EngineJob(
            ollama_url=url,
            events=events,
            notes=notes,
            pages=pages,
            added=added,
            windows=windows,
            timeout=float(config.ocr_timeout if config is not None else DEFAULTS["ocr_timeout"]),
            online=lambda provider, model: self._llm_online(provider, model, url),
        )

    def _anonymizer_of(self, config: Config, events: Events | None) -> NameHider | None:
        """Return the anonymizer this job hides names with, or ``None`` when nothing is removed."""
        if not config.anonymizer.enabled:
            return None
        return anonymizer_for(config, names_for=self._names_for, events=events)
