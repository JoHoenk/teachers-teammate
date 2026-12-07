"""The text engines of one run or one comparison, in one place.

The run, the comparison, the speed test and the evaluation tools ask this class, so the same work
sends the same requests.  It is built once per run — with the run's connections, its page ports,
its context windows and its sinks — and asked for the job at
hand: a proofreading, a content review, a reading.  Building sends nothing: the model is asked
when the answer is called for, and what a caller can know without a model (the steps' prompts,
the exchange's part of a cache key, what an exchange costs) is answered from the spec.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import threading
from typing import TYPE_CHECKING

from ...domain.correction_policy import cut_off_tries
from ...domain.engine_specs import ProofreadSpec, ReadSpec, ReviewSpec
from ...domain.formatted_text import MARKDOWN, PLAIN
from ...domain.language import Language
from ...domain.proofreading.result import ExchangeCost, StepName
from ...domain.request_figures import RequestFigures
from ...exceptions import OnlineOcrNotAllowedError
from ._additions import NOTHING_ADDED, JobAdditions
from ._chunking import ChunkingCorrector
from ._content_review import PortEvaluator
from ._corrector import (
    build_exchange_corrector,
    exchange_cost,
    exchange_identity,
    exchange_prompts,
)
from ._exchanges import ExchangeFactory
from ._page_reading import PageReadingService
from ._proofread_text import ProofreadText, SpeedSampler
from ._specs import proofread_spec, read_spec, review_spec

if TYPE_CHECKING:
    from ...config import Config
    from ...domain.context_budget import RunWindows
    from ...domain.run_events import Events
    from ..ports import (
        Corrector,
        Evaluator,
        ModelConnections,
        ModelPort,
        NotationReader,
        PagePreparer,
        PageReader,
    )


@dataclass(frozen=True)
class EngineSinks:
    """What the engines tell the run: what happened, and what their requests cost."""

    events: Events | None = None
    """Where the engines' events go; ``None`` for a job whose narrative nobody shows."""
    sampler: SpeedSampler | None = None
    """Turns a proofreading's requests into a speed sample; ``None`` keeps no sample."""
    figures: Callable[[RequestFigures], None] | None = None
    """Told what every request of these engines cost; ``None`` reports nothing.

    A run's samples are made of it by :attr:`sampler`; a caller that measures one request — the
    speed test — reads it here instead, so what a request cost never has to be counted a second
    time by rebuilding it."""


@dataclass(frozen=True)
class PagePorts:
    """What reading a page needs from outside: the preparation, the readers, the privacy rule."""

    preparer: PagePreparer
    readers: Mapping[str, Callable[[ReadSpec], PageReader]]
    """Returns the reader of one engine id, for a spec: building one sends nothing.  The
    composition root enters one adapter per engine (:data:`~...domain.ocr_engines.ENGINES`)."""
    refusal: Callable[[ReadSpec], str]
    """Returns why reading with a spec is refused, ``""`` when it is allowed: Privacy's rule."""
    stop_event: threading.Event | None = None
    """The run's *stop now*, which abandons the page being read."""


@dataclass(frozen=True)
class ExchangeParts:
    """What a model is asked with, and how its answer is read."""

    exchanges: Mapping[str, ExchangeFactory]
    """The exchanges a spec may name: the app's own, or a tool's with the baselines beside them."""
    notation: NotationReader
    """Reads a model's answer into the app's notation."""


class TextEngines:
    """The text engines of one run or one comparison: the one place a caller asks."""

    def __init__(
        self,
        *,
        connections: ModelConnections,
        online: Callable[[str, str], bool],
        exchange_parts: ExchangeParts,
        windows: RunWindows,
        sinks: EngineSinks,
        pages: PagePorts | None,
        additions: JobAdditions = NOTHING_ADDED,
    ) -> None:
        """Hold what the engines of one run share.

        Args:
            connections: Opens the connection to a model, per model and stage.
            online: ``online(provider, model)``: whether a request leaves this computer, as
                Privacy classifies it; it sets how often a cut-off answer is asked again.
            exchange_parts: The exchanges a spec may name, and the reader of their answers.
            windows: The context windows of this run.
            sinks: Where the status lines, the warnings and the speed samples go.
            pages: What reading a page needs; ``None`` for engines that read no pages (the
                evaluation tools'), whose :meth:`reader` refuses.
            additions: What this job adds: the names to hide, and a test's stand-ins for the
                corrector and the review.
        """
        self._connections = connections
        self._online = online
        self._notation = exchange_parts.notation
        self._windows = windows
        self._sinks = sinks
        self._pages = pages
        self._exchanges = exchange_parts.exchanges
        self._names = additions.names
        self._corrector = additions.corrector
        self._evaluator = additions.evaluator

    # ── the specs of this run ────────────────────────────────────────────────

    def proofread_spec(self, config: Config) -> ProofreadSpec:
        """Return the proofreading spec of *config*, as a run with these settings builds it."""
        return proofread_spec(
            config,
            self._windows,
            online=self._online(config.proofreading.provider, config.proofreading.effective_model),
        )

    def review_spec(self, config: Config) -> ReviewSpec:
        """Return the content-review spec of *config*."""
        return review_spec(config, self._windows)

    def read_spec(self, config: Config) -> ReadSpec:
        """Return the reading spec of *config*."""
        return read_spec(config)

    # ── the engines ──────────────────────────────────────────────────────────

    def connection(
        self, *, provider: str, model: str, window: int, temperature: float = 0.0
    ) -> ModelPort:
        """Return the connection to *model* on *provider*, opened the way this run opens one.

        The one way to a model: :meth:`proofreader` and :meth:`reviewer` open theirs through it,
        and a caller that drives the exchange itself — a check of one model — gets the same
        connection instead of building one of its own.

        Args:
            provider: The provider the connection is opened for.
            model: The model's id or tag.
            window: The context window a local model is asked for and checked against.
            temperature: The temperature this stage's requests use.
        """
        return self._connections.open(provider, model, window=window, temperature=temperature)

    def proofreader(self, spec: ProofreadSpec) -> ProofreadText:
        """Return the unit that proofreads one text as *spec* asks.

        The unit hides the names, leaves the printed text out, splits a text longer than one
        request, and puts the names back; the requests are the exchange's own, sent over the
        connection this spec opens.  A corrector handed to these engines takes the place of that
        connection, inside the same step.
        """
        if self._corrector is not None:
            return ProofreadText(
                self._corrector,
                self._names,
                spec.language,
                events=self._sinks.events,
                sampler=self._sinks.sampler,
            )
        port = self.connection(
            provider=spec.provider,
            model=spec.model,
            window=spec.window,
            temperature=spec.profile.review_temperature,
        )
        corrector = build_exchange_corrector(
            port,
            notation=self._notation,
            spec=spec,
            cut_off_tries=cut_off_tries(online=spec.online, temperature=spec.profile.temperature),
            on_figures=self._sinks.figures,
            exchanges=self._exchanges,
        )
        return ProofreadText(
            _chunked(corrector, spec.language),
            self._names,
            spec.language,
            events=self._sinks.events,
            sampler=self._sinks.sampler,
        )

    def reviewer(self, spec: ReviewSpec) -> Evaluator:
        """Return the content review of *spec*: one request about a corrected text."""
        if self._evaluator is not None:
            return self._evaluator
        return PortEvaluator(
            self.connection(
                provider=spec.provider,
                model=spec.model,
                window=spec.window,
                temperature=spec.temperature,
            ),
            spec.prompt,
            temperature=spec.temperature,
            think=spec.think,
            on_figures=self._sinks.figures,
        )

    def reader(self, spec: ReadSpec) -> PageReadingService:
        """Return what prepares and reads the pages of a document as *spec* asks.

        The privacy rule is met here, before any reader is built, so no caller reaches a page
        reader without it; the spec's engine then picks the adapter that reads its pages.

        Raises:
            OnlineOcrNotAllowedError: the engine or model would receive the page images on a
                computer the teacher does not control.
            RuntimeError: these engines were built without page ports, or without a reader for
                the spec's engine.
        """
        if self._pages is None:
            raise RuntimeError("these text engines read no pages: they have no page ports")
        reason = self._pages.refusal(spec)
        if reason:
            raise OnlineOcrNotAllowedError(reason)
        build = self._pages.readers.get(spec.engine)
        if build is None:
            raise RuntimeError(f"no page reader for the engine {spec.engine!r}")
        return PageReadingService(
            preparer=self._pages.preparer,
            recipe=spec.recipe,
            reader=build(spec),
            notation=self._notation,
            language=Language(spec.language),
            stop_event=self._pages.stop_event,
            on_figures=self._sinks.figures,
        )

    # ── what a job sends, without sending it ─────────────────────────────────

    def prompts(self, spec: ProofreadSpec) -> tuple[tuple[StepName, str], ...]:
        """Return the system prompts of the steps *spec* runs, in step order."""
        return exchange_prompts(
            spec.profile, steps=spec.steps, exchanges=self._exchanges, exchange=spec.exchange_id
        )

    def cache_part(self, spec: ProofreadSpec) -> str:
        """Return what names *spec*'s requests in a cache key."""
        return exchange_identity(
            spec.profile, steps=spec.steps, exchanges=self._exchanges, exchange=spec.exchange_id
        )

    def cost(self, spec: ProofreadSpec) -> ExchangeCost:
        """Return what *spec*'s exchange costs per page and per 100 words."""
        return exchange_cost(spec.exchange_id, exchanges=self._exchanges)


def _chunked(corrector: Corrector, language: str) -> Corrector:
    """Wrap *corrector* so a text longer than one request is proofread in pieces.

    Only a corrector with a bounded request window is wrapped; an online provider reports
    ``None`` and keeps handling any length in one request.  The wrapper asks for the budget
    again on every call, because it depends on the text's notation, so this asks for both
    notations and wraps when either is bounded.
    """
    budgets = (
        corrector.max_text_chars(language, text_format=PLAIN),
        corrector.max_text_chars(language, text_format=MARKDOWN),
    )
    if all(budget is None for budget in budgets):
        return corrector
    return ChunkingCorrector(corrector)
