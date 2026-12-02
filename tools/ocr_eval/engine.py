"""The app's own ways of reading a page: the built-in reader, or a model through Ollama.

Both read through the app's text engines — :meth:`~teachers_teammate.application.engines.
TextEngines.reader` with a :class:`~teachers_teammate.domain.engine_specs.ReadSpec` built the way a
run builds it — so the request a measurement sends is the one a teacher's run sends: the app's
prompt in the page's language, its options, its image encoding, and the answer cleaned and made the
app's text by the app's own notation reader.  What comes back is that text's plain form, the one a
teacher reads and a score is taken of, so a figure compares readings and not post-processings.

What this module adds is only what a run does not measure: the seconds a page took, the tokens of
the answer, the reason it stopped and the memory the model took.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
import resource
import sys
import time
from typing import Protocol

from teachers_teammate.application.engines import TextEngines
from teachers_teammate.application.ports import ModelPort, PageReader
from teachers_teammate.config import DEFAULTS
from teachers_teammate.domain.engine_specs import ReadSpec
from teachers_teammate.domain.local_models import reader_fingerprint
from teachers_teammate.domain.model_tags import normalize_tag
from teachers_teammate.domain.ocr_engines import ENGINE_OLLAMA, ENGINE_PPOCR
from teachers_teammate.domain.ocr_prompt import get_ocr_prompt
from teachers_teammate.domain.request_figures import RequestFigures
from teachers_teammate.domain.request_profile import OCR_TEMPERATURE
from teachers_teammate.exceptions import OCRError, StageError
from teachers_teammate.infrastructure.ollama_client import OllamaClient
from teachers_teammate.infrastructure.onnx.store import ModelStore
from teachers_teammate.infrastructure.ppocr.detect import DetectorSettings
from teachers_teammate.tool_composition import (
    tool_engines,
    tool_page_ports,
    tool_reading_client,
)
from tools.evaluation.core.constants import CPU_ONLY_OPTIONS
from tools.evaluation.run.measure import ServerProbe
from tools.evaluation.run.ports import ProbePort

from . import candidates
from .records import APP, CARD

READER = "reader"
"""The name a run writes for the built-in reader, where an Ollama run writes a model tag."""

LIMITS = (("num_predict", 2048.0), ("temperature", OCR_TEMPERATURE))
"""The app's OCR options — its token limit and this temperature — as a reading's key holds them.

The request carries them because the app's reader sends them; *test_ocr_eval_engine* holds this
reading of them to what the request actually says.
"""

DETECTOR = tuple(field.name for field in fields(DetectorSettings))
"""The detector's numbers, by the name a ``--detector`` override uses."""

DEADLINE = "deadline"
"""The ``done_reason`` of an answer the run's deadline ended: the tool's own, Ollama has none."""

WARM_UP = "Reply with OK."
"""The warm-up's prompt: a one-token request whose only work is to load the model.

The measurement's own question, not a run's: what a speed test asks before it measures anything.
"""

WARM_UP_ANSWER_TOKENS = 1
"""The warm-up's answer, one token: none of it is read, it only makes the server load the model."""

TIMEOUT = int(DEFAULTS["ocr_timeout"])
"""Seconds one page's request may wait for the server: the app's own reading timeout."""

_BYTES_PER_MIB = 1024 * 1024
"""Ollama counts the memory of a model in bytes; a record keeps whole MiB."""

_CUT_OFF = frozenset({"length", DEADLINE})
"""The reasons an answer stopped before the end of the page: the token limit, or the deadline."""


@dataclass(frozen=True)
class Ask:
    """What one engine is asked of one page: everything its answer depends on."""

    engine: str
    """The app's engine id, ``ollama`` or ``ppocr``."""
    model: str
    """The tag a record names this engine by, or ``reader``."""
    digest: str
    """What makes this engine's answers their own: revisions, or a tag's digest."""
    prompt: str
    """The text a run sends with the page; the reader is asked for no text."""
    limits: tuple[tuple[str, float], ...] = LIMITS
    """The token limit and the temperature the request carries."""
    detector: tuple[tuple[str, float], ...] = ()
    """The reader's detector numbers; a model's request has none."""
    cpu_only: bool = False
    """Whether the model is kept off the graphics card, which makes the seconds other seconds."""


@dataclass(frozen=True)
class Answer:
    """One page as one engine read it, and what it cost; the cache keeps it as it is."""

    text: str
    seconds: float = 0.0
    answer_tokens: int = 0
    done_reason: str = ""
    """Ollama's reason for stopping, or :data:`DEADLINE`; ``""`` for the reader, which has none."""
    memory_mb: int = 0
    vram_peak_mb: int | None = None
    """The card's peak memory while the page was read; ``None`` when no sampler watched it."""
    shared: bool = False
    """Another model was loaded while the page was read, so its seconds are not clean."""

    @property
    def cut_off(self) -> bool:
        """Whether the token limit or the deadline, not the end of the page, ended the answer."""
        return self.done_reason in _CUT_OFF


class Engine(Protocol):
    """What a run reads a page with: the reader or a model, asked the app's way."""

    @property
    def model(self) -> str:
        """The tag a record names this engine by."""

    def ask(self, language: str) -> Ask:
        """Return what this engine is asked of a page in *language*: all its answer depends on."""

    def warm_up(self) -> None:
        """Load what has to be loaded, so no page's time carries the load."""

    def read(self, image: Path, language: str) -> Answer:
        """Read one page in *language*."""


class Figures:
    """What the answers read since the last page cost, as the server reported them.

    The client reports every answer as the domain's figures, so the tokens and the reason an
    answer stopped are the numbers the server sent, not a second count of the text.  A page asks
    once; a request the model's age refused and the client re-sent without ``think`` asks twice,
    and the last answer is the one the page was read as.
    """

    def __init__(self) -> None:
        self._answers: list[RequestFigures] = []

    def add(self, figures: RequestFigures) -> None:
        """Keep the figures of one answer."""
        self._answers.append(figures)

    def clear(self) -> None:
        """Forget every answer: the next one is the next page's."""
        self._answers.clear()

    def take(self) -> RequestFigures:
        """Return the last answer's figures and forget every one of them."""
        taken = self._answers[-1] if self._answers else RequestFigures()
        self._answers.clear()
        return taken


@dataclass(frozen=True)
class Readings:
    """How one measured session reads a page: the app's engines, its client, its server."""

    engines: TextEngines
    """The app's engines, over the page ports a measurement could build for them."""
    client: OllamaClient
    """The app's client, which reports every answer's figures to :attr:`figures`."""
    probe: ProbePort
    """What the server says of itself: a tag's digest, the models it holds."""
    figures: Figures
    """The figures of the answers read since the last page was asked."""
    settings: DetectorSettings = field(default_factory=DetectorSettings)
    """The built-in reader's detector numbers, as its cache key records them."""


def readings_for(
    url: str,
    *,
    store: ModelStore,
    settings: DetectorSettings | None = None,
    keep_off_card: bool = False,
    probe: ProbePort | None = None,
    wrap: Callable[[str, ModelPort], ModelPort] | None = None,
    page_reader: PageReader | None = None,
) -> Readings:
    """Return how pages are read: the app's engines and client, ready to read one.

    Args:
        url: The Ollama server's address; the built-in reader asks no server.
        store: Where the built-in reader's model files are.
        settings: The reader's detector numbers; ``None`` takes the app's own.
        keep_off_card: Ask every page's request to run on the processor (``num_gpu 0``).
        probe: What the server says of itself; ``None`` asks it over *url*.
        wrap: What a measurement puts around every connection of the engines.
        page_reader: Stands in for every engine's reader (a test's); ``None`` builds the app's.
    """
    figures = Figures()
    client = tool_reading_client(url, figures.add)
    detector = settings or DetectorSettings()
    pages = tool_page_ports(
        url,
        client=client,
        store=store,
        settings=detector,
        options=CPU_ONLY_OPTIONS if keep_off_card else None,
        page_reader=page_reader,
    )
    return Readings(
        engines=tool_engines(url, client=client, wrap=wrap, pages=pages),
        client=client,
        probe=probe or ServerProbe(url),
        figures=figures,
        settings=detector,
    )


def detector_settings(overrides: tuple[tuple[str, float], ...] = ()) -> DetectorSettings:
    """Return the detector's numbers: the app's own, with *overrides* set.

    Raises:
        ValueError: naming a setting the detector does not have.
    """
    unknown = [key for key, _value in overrides if key not in DETECTOR]
    if unknown:
        raise ValueError(
            f"{', '.join(unknown)}: not a detector setting; name one of {', '.join(DETECTOR)}"
        )
    settings = DetectorSettings()
    for name, value in overrides:
        settings = replace(settings, **{name: type(getattr(settings, name))(value)})
    return settings


def numbers_of(settings: DetectorSettings) -> tuple[tuple[str, float], ...]:
    """Return a detector's numbers as a record keeps them: sorted, and only the numbers."""
    return tuple((name, float(getattr(settings, name))) for name in sorted(DETECTOR))


def _spec(
    engine: str,
    model: str,
    language: str = "",
    *,
    prompt: str = "",
    deadline: float | None = None,
) -> ReadSpec:
    """Return the spec of one page: the app's options, no recipe, and the deadline a run has not.

    ``ocr_eval`` prepares a page before it is read, so its specs name no recipe; the deadline is
    the tool's, so a model that loops costs seconds instead of a run.
    """
    return ReadSpec(
        engine=engine,
        model=model,
        recipe=None,
        language=language,
        timeout=TIMEOUT,
        temperature=OCR_TEMPERATURE,
        prompt=prompt,
        deadline=deadline,
    )


class Reader:
    """The built-in reader, read through the app's engines; it reads every language alike."""

    def __init__(self, readings: Readings) -> None:
        self._readings = readings

    @property
    def model(self) -> str:
        """The name a record gives the reader: ``reader``, never a tag."""
        return READER

    def ask(self, language: str) -> Ask:  # noqa: ARG002  # one model reads every language
        """Return what the reader is asked: its models' revisions and detector numbers, no prompt."""
        return Ask(
            engine=ENGINE_PPOCR,
            model=READER,
            digest=reader_fingerprint(),
            prompt="",
            detector=numbers_of(self._readings.settings),
        )

    def warm_up(self) -> None:
        """Build the reader, as a run builds it, so the first page is not the build's.

        The models load when a page is read: constructing the reader reads no file, so this only
        fails when the engines were built without a reader for this engine.
        """
        self._readings.engines.reader(_spec(ENGINE_PPOCR, ""))

    def read(self, image: Path, language: str) -> Answer:
        """Read one page and return its text, the seconds it took and the peak memory."""
        text, seconds, _figures = _read(self._readings, _spec(ENGINE_PPOCR, "", language), image)
        return Answer(text=text, seconds=seconds, memory_mb=_peak_memory_mb())


class Model:
    """A reading model through the Ollama server, asked exactly as the app asks it."""

    def __init__(
        self,
        readings: Readings,
        tag: str,
        *,
        prompt: str = APP,
        cpu_only: bool = False,
        total_timeout: float | None = None,
    ) -> None:
        """Build the model *tag*, asked with the app's prompt or with its card's.

        Raises:
            ValueError: for ``card`` when no card prompt is transcribed for *tag*.
        """
        self._readings = readings
        self.tag = tag
        self.cpu_only = cpu_only
        self._card = candidates.card_prompt(tag) if prompt == CARD else ""
        if prompt == CARD and not self._card:
            raise ValueError(f"{tag}: no card prompt is transcribed for it; ask it with the app's")
        self._total_timeout = total_timeout
        self._digest: str | None = None

    @property
    def model(self) -> str:
        """The tag a record names this model by."""
        return self.tag

    def prompt(self, language: str) -> str:
        """Return the text a page in *language* is sent with: the card's, or the app's."""
        return self._card or get_ocr_prompt(language)

    def ask(self, language: str) -> Ask:
        """Return what the model is asked: the prompt, the tag's digest, the device it runs on.

        The digest is asked of the server once; ``""`` when the server did not say.
        """
        return Ask(
            engine=ENGINE_OLLAMA,
            model=self.tag,
            digest=self.digest(),
            prompt=self.prompt(language),
            cpu_only=self.cpu_only,
        )

    def digest(self) -> str:
        """Return the digest the server lists for this tag, asked once; ``""`` when it is absent."""
        if self._digest is None:
            self._digest = str(self._readings.probe.model_info(self.tag).get("digest", ""))
        return self._digest

    def warm_up(self) -> None:
        """Load the model with a one-token request, so no page's time carries the load.

        A CPU-only run warms up on the processor too: warming up on the card would load the
        weights where the pages are then not read.  The answer is not a page, so its figures are
        forgotten: only a page's numbers are the page's.
        """
        self._readings.client.chat(
            self.tag,
            WARM_UP,
            options=_on_device({"num_predict": WARM_UP_ANSWER_TOKENS}, cpu_only=self.cpu_only),
            timeout=float(TIMEOUT),
            allow_truncated=True,
        )
        self._readings.figures.clear()

    def read(self, image: Path, language: str) -> Answer:
        """Read one page and return its text, the seconds it took and the answer's tokens."""
        spec = _spec(
            ENGINE_OLLAMA,
            self.tag,
            language,
            prompt=self.prompt(language),
            deadline=self._total_timeout,
        )
        text, seconds, figures = _read(self._readings, spec, image)
        return Answer(
            text=text,
            seconds=seconds,
            answer_tokens=figures.answer_tokens or 0,
            done_reason=figures.done_reason,
            memory_mb=self.memory_mb(),
        )

    def memory_mb(self) -> int:
        """Return the memory the server holds for this model, in whole MiB."""
        wanted = normalize_tag(self.tag)
        for loaded in self._readings.probe.loaded():
            if normalize_tag(loaded.name) == wanted:
                return round(loaded.size_bytes / _BYTES_PER_MIB)
        return 0


def _on_device(options: dict[str, float | int], *, cpu_only: bool) -> dict[str, float | int]:
    """Return *options* with the device the model is kept on."""
    return {**options, **CPU_ONLY_OPTIONS} if cpu_only else options


def _read(readings: Readings, spec: ReadSpec, image: Path) -> tuple[str, float, RequestFigures]:
    """Read *image* as *spec* asks and return its plain text, its seconds and its figures.

    The seconds are the app's whole reading of the page — its encoding, its request, its
    cleaning and its notation — because that is what a page costs a teacher.

    Raises:
        OCRError: the engine failed the page, as the app reports it: no server, no model, a
            deadline, or nothing read at all.
    """
    service = readings.engines.reader(spec)
    page = service.prepare(image)
    readings.figures.clear()
    started = time.perf_counter()
    try:
        document = service.read_pages([page.path])
    except StageError as exc:
        raise _engine_error(exc) from exc
    seconds = time.perf_counter() - started
    return document.text.plain, seconds, readings.figures.take()


def _engine_error(exc: StageError) -> OCRError:
    """Return the engine's own error for a page the reading failed.

    The engines word a page's failure as the stage's, because a run names the page in its row;
    a measurement asks for the engine's error, so the policy for an outage, a model that is not
    there or a deadline is the run's own (:meth:`~.runner._Session._answer`).
    """
    cause = exc.__cause__
    if isinstance(cause, OCRError):
        return cause
    return OCRError(exc.args[0] if exc.args else "")


def _peak_memory_mb() -> int:
    """Return this process's peak memory in MiB: what the reader's models take.

    ``ru_maxrss`` is in KiB on Linux and in bytes on macOS, so the unit is what tells them apart.
    """
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(peak / (_BYTES_PER_MIB if sys.platform == "darwin" else 1024))
