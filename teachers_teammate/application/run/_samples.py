"""Turning the requests of a real run into samples of how fast this machine is.

The speed test measures a model on a test page; a real run measures it on the teacher's own
documents, which is the evidence that matters.  Every answer carries what its request cost
(``RequestFigures``), and the engines of a run hand those figures on as they arrive; this collector
groups them by the step that sent them: one sample per page for text recognition, one per document
for proofreading and for the content review.

A step that sent no request - a result taken from the cache - gives no sample.  That is the
point: a cached page says nothing about how fast the machine is today.
"""

from __future__ import annotations

from collections.abc import Callable
import logging
import threading

from ...domain.ollama_address import normalize_ollama_url
from ...domain.performance_estimate import SpeedStep
from ...domain.request_figures import RequestFigures
from ...domain.speed_records import RunSample, SampleKey
from ...messages import kind_of

_logger = logging.getLogger(__name__)

#: A request that spent at least this long loading the model did not find it in memory.  Below
#: it the figure is noise: Ollama reports a few milliseconds even for a model it just used.
LOAD_THRESHOLD_S = 1.0


class RunStatsCollector:
    """Collects the statistics of one step's requests and turns them into one sample.

    The pipeline marks which step is running (:meth:`begin`) and, when the step ends, asks for
    the sample (:meth:`finish`).  The engines hand every request's figures to :meth:`record`; a
    request that arrives while no step is marked - the model check - is dropped, because it
    belongs to no page and no document.  So is the figures of an online provider, which names no
    model of this computer.

    One collector serves the whole run, and a run processes one file at a time, so the buffer
    holds the requests of exactly one step.  The lock is there because a page may be reported
    from the thread that reads the answer, not from the one that started the step.
    """

    def __init__(
        self,
        server: str,
        sink: Callable[[SampleKey, RunSample], None] | None,
        clock: Callable[[], str],
    ) -> None:
        """Create the collector.

        Args:
            server: The Ollama URL the run talks to; normalised here, because every lookup of
                the samples asks for the normalised one.
            sink: Called with the key and the sample of every finished step; the speed store's
                ``add`` in a run, a list in a test.
            clock: Tells the time a sample was taken; the composition root passes the app's own.
        """
        self._server = normalize_ollama_url(server)
        self._sink = sink
        self._clock = clock
        self._lock = threading.Lock()
        self._step: SpeedStep | None = None
        self._tag = ""
        self._figures: list[RequestFigures] = []

    def begin(self, step: SpeedStep) -> None:
        """Mark *step* as running, forgetting whatever an earlier step left behind."""
        with self._lock:
            self._step = step
            self._tag = ""
            self._figures = []

    def discard(self) -> None:
        """Forget the step that is running: its requests say nothing about the machine.

        For a step that failed, or that answered in another mode than the one it is filed
        under (a review that fell back to corrections only): the requests of the failed attempt
        would be counted into the answer length of the mode that finally answered.
        """
        with self._lock:
            self._step, self._tag, self._figures = None, "", []

    def record(self, figures: RequestFigures) -> None:
        """Take what one request cost (the engines' figures sink)."""
        with self._lock:
            if self._step is None or not figures.model:
                return
            if not self._tag:
                self._tag = figures.model
            self._figures.append(figures)

    def finish(self, *, words: int = 0, mode: str = "") -> RunSample | None:
        """Return the sample of the step that just ended, and hand it to the sink.

        Args:
            words: Words of the text that went through: the page's text for text recognition,
                the text that was proofread or reviewed for the other steps.
            mode: ``"review"`` or ``"text"`` for proofreading, ``""`` for the other steps.

        Returns:
            The sample, or ``None`` when the step sent no request (a result from the cache) or
            when the server reported no time for it: a sample without a rate would only dilute
            the median.
        """
        with self._lock:
            step, tag, figures = self._step, self._tag, self._figures
            self._step, self._tag, self._figures = None, "", []
        if step is None or not tag or not figures:
            return None
        sample = _sample_of(step, figures, words=words, clock=self._clock)
        if sample is None:
            return None
        if self._sink is not None:
            try:
                self._sink(SampleKey(self._server, tag, step, mode), sample)
            except OSError as exc:
                # Collecting statistics must never fail a document: a full or read-only disk
                # only costs the sample.
                _logger.warning("Could not save a speed sample: %s", kind_of(exc))
        return sample


class StepSampler:
    """The steps of one proofreading, as a run's statistics collector takes them.

    A proofreading unit (``application/engines/_proofread_text.py``) reports its one step here; a
    run hands in the collector of the whole batch, the comparison one per model.  A step that is not
    *usable* is discarded rather than counted: a failed answer, or a review that fell back to
    corrections only, would put its requests into the answer length of another mode.
    """

    def __init__(self, collector: RunStatsCollector | None = None) -> None:
        self._collector = collector

    def begin_sample(self, step: SpeedStep) -> None:
        """Mark *step* as running, so the requests it sends become one sample."""
        if self._collector is not None:
            self._collector.begin(step)

    def finish_sample(self, *, words: int = 0, mode: str = "", usable: bool = True) -> None:
        """Turn the requests of the step that just ended into one sample."""
        if self._collector is None:
            return
        if usable:
            self._collector.finish(words=words, mode=mode)
        else:
            self._collector.discard()


def _sample_of(
    step: SpeedStep, figures: list[RequestFigures], *, words: int, clock: Callable[[], str]
) -> RunSample | None:
    """Return the sample the requests *figures* of *step* add up to, or ``None`` without a rate."""
    read_tokens = sum(item.prompt_tokens or 0 for item in figures)
    read_s = sum(item.prompt_seconds for item in figures)
    answer_tokens = sum(item.answer_tokens or 0 for item in figures)
    write_s = sum(item.answer_seconds for item in figures)
    if read_tokens <= 0 or read_s <= 0 or answer_tokens <= 0 or write_s <= 0:
        return None
    # A request that waited behind another model reports that wait as loading time, so it says
    # nothing about how long this model takes to load: the sample keeps its speed, not its load.
    load_s = (
        0.0 if any(item.waited for item in figures) else max(item.load_seconds for item in figures)
    )
    return RunSample(
        read_tps=read_tokens / read_s,
        write_tps=answer_tokens / write_s,
        load_s=load_s if load_s >= LOAD_THRESHOLD_S else 0.0,
        # A page request is the image plus a short instruction, so what the server read is
        # mostly the image: the closest figure for its size that a run can report.
        image_tokens=read_tokens if step is SpeedStep.READING else 0,
        answer_tokens=answer_tokens,
        words=words,
        pieces=len(figures),
        at=clock(),
    )
