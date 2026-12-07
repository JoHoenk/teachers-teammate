"""One run: the pages of a set, one engine, and the numbers that come out of them.

A run prepares every page the way the app prepares it under the chosen preset, reads it with the
chosen engine in the page's language, scores the answer against the transcription beside the page,
and writes one record of numbers.  Nothing of a page's text leaves the machine: the reading goes to
the local cache, the record holds the figures.

Every page is prepared even when its reading is cached — that is what the app does, and the
prepared image is part of the key.  A cached reading keeps the seconds it was read in, so a report's
time per page does not fall to nothing when the pages are read again.  Only the reading is timed;
preparing a page is not.

A page the run's deadline ended is an empty answer that was cut off, timed and cached like any
other: a model that loops has read nothing there, and a rerun does not wait for it again — unless
the rerun allows longer.  A page the engine failed otherwise is an empty answer too, timed, said on
stderr and read again next time.  A run that reads every page empty refuses to write a record.

A lost server or a model the server does not hold is not a page's failure: it ends the run, and no
record is written, because the pages read so far measure a model that was never asked.

A model's run is measured with the proofreading tool's protocol (``tools/evaluation/run/
measure.py``): the server's version and the model's quantisation go into the header, a warm-up
loads the model (after unloading every other one, with ``isolate``), a sampler reads the card's
memory around each page where one is given, and a CPU-only run whose model shows up on the card
ends.  A page read while another model was loaded is marked as shared: its seconds are not clean.

A repeat reads the same pages again under the same ask, so the report can show how far two
readings of one model differ; a sample reads a fixed draw of the pages, so a repeat costs less.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
import time

from teachers_teammate.application.ports import InstalledModelFiles, ModelPort
from teachers_teammate.config import DEFAULTS
from teachers_teammate.domain.ocr_engines import ENGINE_OLLAMA, auto_identity
from teachers_teammate.exceptions import (
    ModelMissingError,
    OCRDeadlineError,
    OCRError,
    OllamaUnreachableError,
)
from teachers_teammate.infrastructure.preprocessing.identity import available_page_steps
from teachers_teammate.messages import message_of
from teachers_teammate.tool_files import tool_model_store
from tools.evaluation.core.hashing import file_sha256
from tools.evaluation.core.revision import tool_revision
from tools.evaluation.run.measure import MeasuredRun, ServerProbe, VramSampler
from tools.evaluation.run.ports import ProbePort
from tools.evaluation.run.recording import Recorder

from . import candidates, metrics, pages, runs
from .engine import (
    DEADLINE,
    READER,
    Answer,
    Ask,
    Engine,
    Model,
    Reader,
    detector_settings,
    readings_for,
)
from .prepare import Preparation, Prepared
from .presets import Preset
from .readings import ReadingCache, key_of
from .records import ALL, APP, SCORER_VERSION, Header, PageNumbers, RunRecord

_logger = logging.getLogger(__name__)

LANGUAGE = "German"
"""The language a page is asked in when ``pages.jsonl`` names none for it."""

TIMEOUT = 900.0
"""How long one page's whole answer may take by default, in seconds."""


@dataclass(frozen=True)
class Plan:
    """What a run asks for, as the command line says it."""

    model: str
    """An Ollama tag, or ``reader`` for the built-in reader."""
    preset: Preset
    pages: Path
    """The page set's root: a folder per group, ``pages.jsonl`` beside them."""
    store: Path
    """The store the record goes to."""
    machine: str
    """The machine id the store's registry knows."""
    cache: Path
    prompt: str = APP
    """``app`` for the app's own OCR prompt, ``card`` for the one the model's card names."""
    language: str = LANGUAGE
    cpu_only: bool = False
    url: str = ""
    timeout: float | None = TIMEOUT
    """How long the whole answer may take, so a model that loops cannot hold a run."""
    detector: tuple[tuple[str, float], ...] = ()
    split: str = ALL
    folder: str = ""
    repeat: int = 1
    """Which reading of this ask the run is; a repeat reads every page again."""
    sample: int = 0
    """How many pages of the side to read, drawn with a fixed seed; 0 for every page."""
    isolate: bool = False
    """Unload every model first and this one afterwards, so no other model shares the server."""


@dataclass(frozen=True)
class Sampling:
    """The sampler of the card's memory a run is given, and the name its header records."""

    sampler: VramSampler
    name: str
    """``amd`` or ``nvidia`` for a sampler on a machine, ``agent/<vendor>`` for the agent."""


@dataclass(frozen=True)
class Gauge:
    """How a model's run is measured: the protocol, the server's facts, what read the card."""

    measured: MeasuredRun
    probe: ProbePort
    sampler: str = ""
    isolate: bool = False


def instruments(
    plan: Plan, *, store: InstalledModelFiles | None = None, sampling: Sampling | None = None
) -> tuple[Engine, Gauge | None]:
    """Return the engine *plan* names and, for a model, how its run is measured.

    A model's requests are watched by the tools' own port wrapper, so what the measured run
    accounts for is what the engines sent; a page's own figures come from the app's client, which
    reports every answer as it sends it.
    """
    reader_store = store or tool_model_store()
    probe = ServerProbe(_url(plan))
    if plan.model == READER:
        return engine_of(plan, store=reader_store, probe=probe), None
    recorder = Recorder()
    measured = MeasuredRun(
        client=recorder,
        probe=probe,
        model=plan.model,
        sampler=sampling.sampler if sampling else None,
        cpu_only=plan.cpu_only,
    )
    gauge = Gauge(measured, probe, sampling.name if sampling else "", plan.isolate)
    return engine_of(plan, store=reader_store, probe=probe, wrap=recorder.wrap), gauge


def engine_of(
    plan: Plan,
    *,
    store: InstalledModelFiles | None = None,
    probe: ProbePort | None = None,
    wrap: Callable[[str, ModelPort], ModelPort] | None = None,
) -> Engine:
    """Return the engine *plan* names: the reader, or a model, read through the app's engines.

    Raises:
        ValueError: for a card prompt no card of the model names.
    """
    readings = readings_for(
        _url(plan),
        store=store or tool_model_store(),
        settings=detector_settings(plan.detector),
        keep_off_card=plan.cpu_only,
        probe=probe,
        wrap=wrap,
    )
    if plan.model == READER:
        return Reader(readings)
    return Model(
        readings,
        plan.model,
        prompt=plan.prompt,
        cpu_only=plan.cpu_only,
        total_timeout=plan.timeout,
    )


def execute(
    plan: Plan,
    *,
    engine: Engine | None = None,
    store: InstalledModelFiles | None = None,
    gauge: Gauge | None = None,
    sampling: Sampling | None = None,
) -> RunRecord:
    """Read every page of *plan*'s set and return the record, without writing it.

    Without an *engine*, :func:`instruments` builds it and its gauge, with *sampling*'s sampler.

    Raises:
        ValueError: if the set cannot be scored (see :func:`pages.load`), the side of the set
            asked for holds no page, the preset leaves out a step the app does not have, the
            server does not hold the model, or not one page could be read.
        RuntimeError: the measurement could not be made: the server would not become idle, the
            sampler printed nothing, or a CPU-only model went onto the card.
    """
    page_set = pages.load(plan.pages)
    wanted = pages.sampled(page_set.side(plan.split), plan.sample)
    reader_store = store or tool_model_store()
    if engine is None:
        engine, gauge = instruments(plan, store=reader_store, sampling=sampling)
    session = _Session(plan, engine, reader_store, gauge)
    try:
        numbers = session.read(page_set, wanted)
    finally:
        session.finish()
    if session.empty == len(wanted):
        raise ValueError(
            f"{len(wanted)} page(s) read, every one of them empty: check the tag and its card"
        )
    return RunRecord(
        header=Header(
            model=session.first.model,
            engine=session.first.engine,
            prompt=plan.prompt,
            preset=plan.preset.name,
            split=plan.split,
            digest=session.first.digest,
            auto_identity=session.identity,
            detector=session.first.detector,
            set_version=page_set.version,
            pages=len(numbers),
            language=",".join(sorted(session.languages)),
            machine=plan.machine,
            cpu_only=session.first.cpu_only,
            revision=tool_revision(),
            licence="" if plan.model == READER else candidates.licence(plan.model),
            memory_mb=session.memory_mb,
            repeat=plan.repeat,
            sample=plan.sample,
            ollama_version=session.server.get("version", ""),
            quantization=session.server.get("quantization", ""),
            parameter_size=session.server.get("parameter_size", ""),
            isolated=gauge is not None and gauge.isolate,
            gpu_sampler=gauge.sampler if gauge else "",
            vram_baseline_mb=session.baseline,
            scorer_version=SCORER_VERSION,
        ),
        pages=numbers,
    )


def run(
    plan: Plan,
    *,
    engine: Engine | None = None,
    store: InstalledModelFiles | None = None,
    gauge: Gauge | None = None,
    sampling: Sampling | None = None,
    replace: bool = False,
) -> tuple[Path, RunRecord]:
    """Read the set, write the run's record to the store and return the file and the record.

    Raises:
        FileExistsError: when a run of this name is there and *replace* is not asked for.
    """
    record = execute(plan, engine=engine, store=store, gauge=gauge, sampling=sampling)
    path = runs.run_path(plan.store, runs.run_name(record.header), folder=plan.folder)
    return runs.write(path, record, replace=replace), record


def _url(plan: Plan) -> str:
    """Return the Ollama server's address as *plan* names it, or the app's default."""
    return plan.url or str(DEFAULTS["ollama_url"])


class _Session:
    """One run's reading of its pages: the engine, the preparation, the cache, what it saw.

    Built once per run: the steps of the preparation and the engine's digest are asked once.
    """

    def __init__(
        self, plan: Plan, engine: Engine, store: InstalledModelFiles, gauge: Gauge | None = None
    ) -> None:
        """Ask the engine what it is and build the preparation, before any page is read.

        Raises:
            ValueError: for a model the server does not hold, or a preset the app cannot build.
        """
        self._plan = plan
        self._engine = engine
        self._gauge = gauge
        self._started = False
        self.baseline: int | None = None
        """The card's memory before the model was loaded, as the sampler read it."""
        self._cache = ReadingCache(plan.cache)
        self.first = engine.ask(plan.language)
        """What the engine is asked; only the prompt changes with a page's language."""
        if self.first.engine == ENGINE_OLLAMA and not self.first.digest:
            raise ValueError(
                f"{self.first.model}: the server at {_url(plan)} does not hold it, or did not answer"
            )
        self.server: dict[str, str] = {}
        """The server's version and the model's quantisation and size, for the header."""
        if gauge is not None:
            info = gauge.probe.model_info(self.first.model)
            self.server = {
                "version": gauge.probe.version(),
                "quantization": str(info.get("quantization", "")),
                "parameter_size": str(info.get("parameter_size", "")),
            }
        self.identity = auto_identity(self.first.engine, available_page_steps(store))
        self._preparation = Preparation.of(plan.preset, engine=self.first.engine, store=store)
        self._asks: dict[str, Ask] = {}
        self._loaded = False
        self.memory_mb = 0
        self.empty = 0
        self.languages: set[str] = set()

    def read(
        self, page_set: pages.PageSet, wanted: Sequence[pages.Case]
    ) -> tuple[PageNumbers, ...]:
        """Prepare, read and score every page of *wanted*, in order."""
        numbers: list[PageNumbers] = []
        renders: dict[Path, tuple[Path, ...]] = {}
        with TemporaryDirectory(prefix="ocr-eval-") as temporary:
            folder = Path(temporary)
            for index, case in enumerate(wanted):
                meta = page_set.meta[case.page_id]
                language = meta.language or self._plan.language
                self.languages.add(language)
                out = folder / f"page{index}"
                out.mkdir()
                prepared = self._preparation.prepare(_page_image(case, folder, renders), out)
                answer = self._answer(case, prepared, language)
                self.empty += 0 if answer.text.strip() else 1
                self.memory_mb = max(self.memory_mb, answer.memory_mb)
                numbers.append(
                    _numbers(case, prepared, answer, page_set.sides[case.page_id], meta.writer)
                )
        return tuple(numbers)

    def _ask(self, language: str) -> Ask:
        """Return what the engine is asked of a page in *language*, asking once per language."""
        if language not in self._asks:
            self._asks[language] = self._engine.ask(language)
        return self._asks[language]

    def _answer(self, case: pages.Case, prepared: Prepared, language: str) -> Answer:
        """Return *prepared* as the engine read it: from the cache, or read now and cached."""
        key = key_of(
            self._ask(language),
            image_sha256=file_sha256(prepared.image),
            auto_identity=self.identity,
            machine=self._plan.machine,
            repeat=self._plan.repeat,
        )
        cached = self._cache.get(key)
        if cached is not None and not self._allows_longer(cached):
            return cached
        started: float | None = None
        try:
            if not self._loaded:
                self._load()
            started = time.perf_counter()
            answer = self._measured(prepared.image, language)
        except OllamaUnreachableError, ModelMissingError:
            raise
        except OCRDeadlineError:
            given = max(_since(started), self._plan.timeout or 0.0)
            answer = Answer(text="", seconds=given, done_reason=DEADLINE)
        except OCRError as exc:
            _logger.warning("%s: %s, read as empty", case.page_id, message_of(exc).key)
            return Answer(text="", seconds=_since(started))
        self._cache.put(key, answer)
        return answer

    def _load(self) -> None:
        """Warm the engine up: through the measured run's protocol for a model, directly else."""
        if self._gauge is None:
            self._engine.warm_up()
        else:
            self._started = True
            prepared = self._gauge.measured.prepare(
                self._engine.warm_up, isolate=self._gauge.isolate
            )
            self.baseline = prepared.vram_baseline_mb
        self._loaded = True

    def _measured(self, image: Path, language: str) -> Answer:
        """Read one page, with what the card held and whether another model was loaded."""
        if self._gauge is None:
            return self._engine.read(image, language)
        self._gauge.measured.begin()
        answer = self._engine.read(image, language)
        cost = self._gauge.measured.end()
        return replace(answer, vram_peak_mb=cost.vram_peak_mb, shared=cost.shared)

    def finish(self) -> None:
        """Stop the sampler and, after an isolating start, unload the model again."""
        if self._gauge is not None and self._started:
            self._gauge.measured.finish(unload=self._gauge.isolate)

    def _allows_longer(self, cached: Answer) -> bool:
        """Whether *cached* ran into a deadline this run would have waited longer for."""
        if cached.done_reason != DEADLINE:
            return False
        return self._plan.timeout is None or self._plan.timeout > cached.seconds + 1.0


def _since(started: float | None) -> float:
    """Return the seconds since *started*, or 0 when the reading never began."""
    return 0.0 if started is None else time.perf_counter() - started


def _page_image(case: pages.Case, folder: Path, renders: dict[Path, tuple[Path, ...]]) -> Path:
    """Return the file *case* reads: its image, or the page of its PDF rendered the app's way."""
    if case.page is None:
        return case.image
    if case.image not in renders:
        out = folder / f"render_{len(renders)}"
        out.mkdir()
        renders[case.image] = pages.rendered(case.image, out)
    found = renders[case.image]
    if case.page >= len(found):
        raise ValueError(f"{case.image.name}: page {case.page + 1} could not be rendered")
    return found[case.page]


def _numbers(
    case: pages.Case, prepared: Prepared, answer: Answer, side: str, writer: str
) -> PageNumbers:
    """Score one page and return the numbers a record keeps of it."""
    score = metrics.score(answer.text, case.reference, cut_off=answer.cut_off)
    return PageNumbers(
        page=case.page_id,
        group=case.group,
        split=side,
        cer=score.cer,
        wer=score.wer,
        bag_wer=score.bag_wer,
        kept=score.kept,
        words=score.words,
        characters=score.characters,
        writer=writer,
        flags=score.flags.names(),
        seconds=round(answer.seconds, 3),
        answer_tokens=answer.answer_tokens,
        steps=prepared.steps,
        vram_peak_mb=answer.vram_peak_mb,
        shared=answer.shared,
        missed=score.missed,
    )
