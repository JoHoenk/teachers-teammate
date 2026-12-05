"""How long a run takes on this computer: rates, answer lengths, ranges and bands.

A run's time is the sum of its requests, and one request costs

    prompt tokens / reading rate + answer tokens / writing rate

so the estimate needs three things per model: how fast it reads, how fast it writes, and how
long its answers are.  The first two are properties of the machine and the model together and
are **measured** (the speed test, then real runs); the third is a property of the model and the
task and comes from the catalog (:class:`~.model_catalog.AnswerLength`).

Two rules shape everything here:

* **Estimates are ranges, never a single number.**  The middle 80 % of answer lengths of one
  model on one test set are about three times apart, so a single figure would be a promise the
  app cannot keep.  Every function returns a :class:`TimeRange`.
* **The test measures the machine, not the answer length.**  How many errors a class makes is
  not something a test can know; the catalog and real runs answer that.

Nothing here does I/O and nothing here formats a duration: the GUI turns seconds into
"about 1 h 30 min to 3 h".
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
import math
from statistics import median

from ..messages import Message
from .model_catalog import OLLAMA_CATALOG, AnswerLength, ModelCategory, OllamaModelSpec
from .ollama_snapshot import ServerSnapshot
from .proofreading.result import DEFAULT_EXCHANGE_COST, AnswerCurve, ExchangeCost, StepName
from .system_facts import ServerFacts

#: Words on a typical page of a student's essay.  Used where a page has to be turned into a
#: word count before the app knows the text: the run's time left works in pages, and a page of a
#: scanned document has no text yet.  The median of the pages measured, not the middle of the
#: 10th and 90th percentile, which a few long pages push up.
TYPICAL_PAGE_WORDS = 250

#: Characters per word, the space included.  German prose is the longest of the three languages
#: the app is used for (about 6.2), English the shortest (about 5.5).
CHARS_PER_WORD = 6.0

#: Characters per token assumed until the speed test has measured the model.  Between the
#: window budget's cautious 3 and the 4.3 to 5 measured on German prose at page length.
DEFAULT_CHARS_PER_TOKEN = 4.0

#: Tokens of one page image, until the speed test has measured the reading model.  A full A4
#: page at 300 DPI is what the app sends; how many tokens a vision model makes of it depends on
#: its own image encoder.  An estimate.
DEFAULT_IMAGE_TOKENS = 1500

#: The steps a full proofreading run sends, in order: ① correct, ② explain, ③ unclear.
PROOFREADING_STEPS: tuple[StepName, ...] = ("correct", "explain", "unclear")

#: Answer tokens per 100 words of student text for a **content review**.  A review answers with
#: a short assessment, not with the text again, and its request reserves
#: :data:`~.context_budget.EVALUATION_ANSWER_TOKENS` at most.  An estimate, deliberately wide.
CONTENT_REVIEW_ANSWER = AnswerLength(low=80, typical=120, high=200)

#: Answer tokens per page of a reading model, used while no catalogued reading model has a
#: measured figure.  A page of about 250 words plus the markup a reading model adds.  An
#: estimate.
DEFAULT_READING_ANSWER = AnswerLength(low=350, typical=600, high=1100)


class SpeedBand(StrEnum):
    """How long one page takes for one step, in words a teacher can act on."""

    FAST = "fast"
    """Up to :data:`FAST_LIMIT_S` seconds per page."""
    OK = "ok"
    """Up to :data:`OK_LIMIT_S` seconds per page."""
    SLOW = "slow"
    """Up to :data:`SLOW_LIMIT_S` seconds per page."""
    VERY_SLOW = "very_slow"
    """More than :data:`SLOW_LIMIT_S` seconds per page."""


#: Band limits in seconds per page.  They match what is already measured: on an 8 GB card a page
#: took under a minute at full speed and about seven at the bottom (see
#: :data:`~.hardware_profile.FULL_SPEED_SHARE`).
FAST_LIMIT_S = 30.0
OK_LIMIT_S = 90.0
SLOW_LIMIT_S = 300.0


class SpeedSource(StrEnum):
    """Where a step's estimate comes from."""

    MEASURED = "measured"
    """The speed test or real runs measured this model on this computer."""
    EXPECTED = "expected"
    """The model was never measured here; its speed is expected from the reference machine."""


class SpeedStep(StrEnum):
    """The steps whose speed is measured, in the order the test measures them."""

    READING = "reading"
    PROOFREADING = "proofreading"
    REVIEW = "review"


#: ``(step, model, number of the step, number of steps)``: what the speed test reports as it
#: starts a step.
ProgressFn = Callable[[SpeedStep, str, int, int], None]


class StepOutcome(StrEnum):
    """What became of one step of a measurement."""

    MEASURED = "measured"
    TOO_SLOW = "too_slow"
    """The request hit its time limit; whatever is known is kept."""
    SKIPPED = "skipped"
    """The model is not installed on the server, so there was nothing to measure."""
    FAILED = "failed"
    """The request failed for another reason (a refused window, an empty answer)."""


@dataclass(frozen=True)
class ModelSpeed:
    """One model on one machine, as the speed test or real runs measured it."""

    read_tps: float
    """Tokens of the request read per second."""
    write_tps: float
    """Tokens of the answer written per second."""
    load_s: float | None = None
    """Seconds to load the model; ``None`` when it was already loaded, so the time is unknown."""
    on_card: float | None = None
    """Share (0 to 1) of the model that sits on the graphics card, from ``/api/ps``.

    A hint, except for 0: Ollama's size figures are wrong for some models, but a zero is
    unambiguous (see :func:`card_not_used`).
    """
    image_tokens: int | None = None
    """Reading models: tokens of one page image, as the test page measured them."""
    chars_per_token: float | None = None
    """Writing models: characters of the request per token, measured on the test paragraph."""


@dataclass(frozen=True)
class TimeRange:
    """A span of seconds: the low and the high end of an estimate."""

    low_s: float
    high_s: float

    def __add__(self, other: TimeRange) -> TimeRange:
        """Return the range of doing both things one after the other."""
        return TimeRange(self.low_s + other.low_s, self.high_s + other.high_s)

    def __sub__(self, other: TimeRange) -> TimeRange:
        """Return the range left when *other*, a part of this one, is taken off."""
        return TimeRange(self.low_s - other.low_s, self.high_s - other.high_s)

    def scaled(self, factor: float) -> TimeRange:
        """Return this range multiplied by *factor*."""
        return TimeRange(self.low_s * factor, self.high_s * factor)

    @property
    def typical_s(self) -> float:
        """Return the middle of the range, for a band or a single figure."""
        return (self.low_s + self.high_s) / 2


def _chars_per_token(speed: ModelSpeed) -> float:
    """Return the measured characters per token of *speed*, else the default."""
    measured = speed.chars_per_token
    return measured if measured and measured > 0 else DEFAULT_CHARS_PER_TOKEN


def _prompt_seconds(speed: ModelSpeed, chars: float) -> float:
    """Return the seconds *speed* needs to read a request of *chars* characters."""
    return chars / _chars_per_token(speed) / speed.read_tps


def reading_page_time(speed: ModelSpeed, answer: AnswerLength) -> TimeRange:
    """Return how long one page takes a reading model.

    The image is read once (its tokens over the reading rate); the answer is written token by
    token, and its length is what the range is about.
    """
    image_tokens = speed.image_tokens or DEFAULT_IMAGE_TOKENS
    read_s = image_tokens / speed.read_tps
    return TimeRange(
        low_s=read_s + answer.low / speed.write_tps,
        high_s=read_s + answer.high / speed.write_tps,
    )


def proofreading_time(
    speed: ModelSpeed,
    words: int,
    cost: ExchangeCost,
    steps: Sequence[StepName],
    *,
    answer: AnswerLength | None = None,
    overhead_chars: int = 0,
) -> TimeRange:
    """Return how long proofreading a text of *words* words takes.

    A proofreading run sends one request per step, and every request reads the text again: step
    ② reads the student's text and the corrected one.  So the reading time is the text times the
    copies the *steps* carry, and the writing time is the answer of all of them together.

    Args:
        speed: The model's measured rates on this computer.
        words: Words of the student text.
        cost: What the exchange costs per step (its requests, answer lengths and text copies).
        steps: The steps the run sends — step ① alone for corrections only.
        answer: The answer tokens the runs measured for a text of *words* words, all *steps*
            together; ``None`` sums the exchange's own curves.
        overhead_chars: Characters of the fixed part of the requests (instructions and notes),
            when the caller knows them.
    """
    copies = sum(cost.text_copies.get(step, 0) for step in steps)
    read_s = _prompt_seconds(speed, overhead_chars + copies * words * CHARS_PER_WORD)
    tokens = answer or answer_tokens(cost, steps, words)
    return TimeRange(
        low_s=read_s + tokens.low / speed.write_tps,
        high_s=read_s + tokens.high / speed.write_tps,
    )


def answer_tokens(cost: ExchangeCost, steps: Sequence[StepName], words: int) -> AnswerLength:
    """Return the answer tokens *steps* take for a text of *words* words, as a range.

    The fixed part of a step is paid once per text, however many pages the text has, and every
    step brings its own spread: an answer that is mostly notes (:data:`AnswerCurve.fixed`) varies
    less than one that restates the text.
    """
    low = typical = high = 0.0
    for step in steps:
        curve = cost.answers.get(step)
        if curve is None:
            continue
        tokens = curve.tokens(words)
        low += tokens * curve.low
        typical += tokens
        high += tokens * curve.high
    return AnswerLength(low=round(low), typical=round(typical), high=round(high))


def fit_answer_curve(
    points: Sequence[tuple[int, int]], *, narrow: bool = False
) -> AnswerCurve | None:
    """Return the curve through *points*, ``(words, answer tokens)`` pairs of real runs.

    A straight line through the runs of one model: what an answer writes whatever the text's
    length, and what one word adds.  ``None`` without two text lengths to tell the two apart —
    one length says nothing about where the line crosses zero.  The range is what the runs
    answered against the line; *narrow* takes its 10th to 90th percentile instead of its ends,
    so one runaway answer no longer widens it.
    """
    if len(points) < 2 or len({words for words, _ in points}) < 2:
        return None
    mean_x = sum(words for words, _ in points) / len(points)
    mean_y = sum(tokens for _, tokens in points) / len(points)
    spread = sum((words - mean_x) ** 2 for words, _ in points)
    slope = sum((words - mean_x) * (tokens - mean_y) for words, tokens in points) / spread
    fixed = mean_y - slope * mean_x
    if fixed < 0:
        # A step that writes next to nothing beyond the text crosses zero through noise: the
        # line through zero keeps its per-word part.
        fixed = 0.0
        slope = sum(words * tokens for words, tokens in points) / sum(
            words * words for words, _ in points
        )
    if slope < 0:
        # Longer texts that got shorter answers are noise, not a model: keep the flat middle.
        fixed, slope = mean_y, 0.0
    ratios = sorted(tokens / (fixed + slope * words) for words, tokens in points if words > 0)
    if narrow:
        return AnswerCurve(
            fixed=fixed,
            per_word=slope,
            low=percentile(ratios, 10),
            high=percentile(ratios, 90),
        )
    return AnswerCurve(fixed=fixed, per_word=slope, low=ratios[0], high=ratios[-1])


def content_review_time(speed: ModelSpeed, words: int, *, overhead_chars: int = 0) -> TimeRange:
    """Return how long the content review of a text of *words* words takes.

    The same shape as :func:`proofreading_time`, with :data:`CONTENT_REVIEW_ANSWER`: a review
    answers with a short assessment, so its answer length does not depend on the model.
    """
    read_s = _prompt_seconds(speed, overhead_chars + words * CHARS_PER_WORD)
    return TimeRange(
        low_s=read_s + words / 100 * CONTENT_REVIEW_ANSWER.low / speed.write_tps,
        high_s=read_s + words / 100 * CONTENT_REVIEW_ANSWER.high / speed.write_tps,
    )


def batch_time(
    files: int,
    pages_per_file: int,
    steps: Sequence[TimeRange],
    *,
    further: Sequence[TimeRange] | None = None,
    swaps: bool = False,
    load_s: Sequence[float] = (),
) -> TimeRange:
    """Return how long a run of *files* files takes.

    Every file pays every step for every page.  When the models do not stay loaded together
    (*swaps*), every file pays each model's load time again: a run does all steps for one file
    before it starts the next, so the models alternate.

    Args:
        files: Number of documents in the run.
        pages_per_file: Pages of one document.
        steps: The time one page takes, per step that runs.
        further: The time each page after the first of a file adds, per step in the order of
            *steps*; ``None`` when every page costs what the first does.  A proofreading answer
            is partly paid once per text, so a second page costs less than the first.
        swaps: Whether the models swap between the steps of one file.
        load_s: The load times (seconds) of the models that swap; ignored without *swaps*.
    """
    per_file = TimeRange(0.0, 0.0)
    more = steps if further is None else further
    for first, next_page in zip(steps, more, strict=True):
        if pages_per_file > 0:
            per_file = per_file + first + next_page.scaled(pages_per_file - 1)
    if swaps:
        per_file = per_file + TimeRange(sum(load_s), sum(load_s))
    return per_file.scaled(files)


def band(seconds_per_page: float) -> SpeedBand:
    """Return the band of *seconds_per_page* (the limits are inclusive)."""
    if seconds_per_page <= FAST_LIMIT_S:
        return SpeedBand.FAST
    if seconds_per_page <= OK_LIMIT_S:
        return SpeedBand.OK
    if seconds_per_page <= SLOW_LIMIT_S:
        return SpeedBand.SLOW
    return SpeedBand.VERY_SLOW


def card_not_used(on_card: float | None, gpu_found: bool) -> bool:
    """Return whether Ollama ran the model on the processor although a card was found.

    Only a share of exactly 0 counts: a share between 0 and 1 is a hint at best, because
    Ollama's size figures are wrong for some models.
    """
    return gpu_found and on_card == 0


def default_answer_length(category: ModelCategory) -> AnswerLength:
    """Return the median answer length of the catalogued models of *category*.

    A model without a measured figure gets the middle of what its kind measured, not a constant
    of its own: the catalog is the best evidence there is for a model nobody measured.
    """
    measured = [
        spec.answer_length
        for spec in OLLAMA_CATALOG
        if spec.category == category and spec.answer_length is not None
    ]
    if not measured:
        return DEFAULT_READING_ANSWER if category == "ocr" else CONTENT_REVIEW_ANSWER
    return AnswerLength(
        low=round(median(item.low for item in measured)),
        typical=round(median(item.typical for item in measured)),
        high=round(median(item.high for item in measured)),
    )


def answer_length_for(spec: OllamaModelSpec | None, category: ModelCategory) -> AnswerLength:
    """Return the answer length of *spec*, else the median of its kind."""
    if spec is not None and spec.answer_length is not None:
        return spec.answer_length
    return default_answer_length(category)


def machine_factor(measured_tps: float, reference_tps: float) -> float | None:
    """Return how much slower this computer is than the reference machine, or ``None``.

    ``1.0`` means the same speed; ``0.5`` means half.  ``None`` when either figure is missing,
    so a caller cannot mistake "unknown" for "the same".
    """
    if measured_tps <= 0 or reference_tps <= 0:
        return None
    return measured_tps / reference_tps


def median_factor(factors: Sequence[float]) -> float | None:
    """Return the median of *factors*, or ``None`` when there is none."""
    usable = [factor for factor in factors if factor > 0]
    return median(usable) if usable else None


def percentile(values: Sequence[float], percent: float) -> float:
    """Return the *percent* percentile of the sorted *values*, interpolating between them.

    The ends of a range are one runaway answer away from being useless; the 10th and 90th
    percentile of the same figures are not.  ``0.0`` for no values, so a caller that has none
    gets a figure it can print rather than an exception.
    """
    if not values:
        return 0.0
    position = (len(values) - 1) * percent / 100
    lower, upper = math.floor(position), math.ceil(position)
    if lower == upper:
        return values[lower]
    return values[lower] + (values[upper] - values[lower]) * (position - lower)


@dataclass(frozen=True)
class MachineFactors:
    """How much slower this computer is than the reference machine, per rate.

    Two figures, because a card can be better at one than at the other: reading a page image
    and writing an answer are different work.  ``1.0`` means the same speed, ``0.5`` half.
    """

    writing: float | None = None
    """Tokens of an answer per second, against the reference machine."""
    reading: float | None = None
    """Tokens of a request per second, against the reference machine."""

    def for_category(self, category: ModelCategory) -> float | None:
        """Return the factor to use for *category*: the reading one, else the writing one.

        A reading model is measured by how fast it reads a page image, a writing model by how
        fast it writes.  Without a measured reading model the writing factor serves for both:
        it is the same card, and a guess from the wrong rate beats no figure at all.
        """
        if category == "ocr":
            return self.reading if self.reading is not None else self.writing
        return self.writing


def expected_speed(spec: OllamaModelSpec, factor: float | None) -> ModelSpeed | None:
    """Return the speed *spec* is expected to reach here, from its reference speed.

    ``None`` when the model has no reference speed or no factor is known: a model that was never
    measured anywhere gets no guess.
    """
    reference = spec.reference_speed
    if reference is None or factor is None or factor <= 0:
        return None
    read_tps = reference.read_tps if reference.read_tps is not None else reference.write_tps
    return ModelSpeed(
        read_tps=factor * read_tps,
        write_tps=factor * reference.write_tps,
        image_tokens=DEFAULT_IMAGE_TOKENS if spec.category == "ocr" else None,
    )


def expected_band(
    spec: OllamaModelSpec,
    factor: float | None,
    *,
    words: int = TYPICAL_PAGE_WORDS,
    cost: ExchangeCost = DEFAULT_EXCHANGE_COST,
    steps: Sequence[StepName] = PROOFREADING_STEPS,
) -> SpeedBand | None:
    """Return the band *spec* is expected to reach on this computer, or ``None``.

    The band of the middle of the range: the range itself is three times wide, so its ends
    would name two different bands for the same model.  A writing model is estimated with the
    exchange's own figures: the catalog's answer length was measured for the one-request
    review, which is no longer what a run sends.
    """
    speed = expected_speed(spec, factor)
    if speed is None:
        return None
    answer = answer_length_for(spec, spec.category)
    if spec.category == "ocr":
        page = reading_page_time(speed, answer)
    else:
        page = proofreading_time(speed, words, cost, steps)
    return band(page.typical_s)


@dataclass(frozen=True)
class StepResult:
    """What one step of the test found."""

    step: SpeedStep
    model: str
    outcome: StepOutcome
    speed: ModelSpeed | None = None
    message: Message | None = None
    """Why the step has no figure, when it has none; ``None`` when there is nothing to explain."""


@dataclass(frozen=True)
class ProbeResult:
    """Everything one run of the test found."""

    steps: tuple[StepResult, ...] = ()
    facts: ServerFacts = field(default_factory=ServerFacts)
    """The server's version, the model digests and what it held in memory afterwards."""
    snapshot: ServerSnapshot | None = None
    """The one answer of the server that :attr:`facts` comes from; ``None`` when the test never
    got one.  The app holds it, so the panel compares the records with the server as it was
    when it measured, not with an answer given before the test."""
    on_battery: bool | None = None
    shared: bool = False
    """Another model was loaded when the test started: the times may be too long."""
    swaps: bool = False
    """The proofreading model was evicted by the review model, so every file pays both loads."""
    gpu_found: bool = False
    """This computer has a graphics card, so a share of 0 means Ollama did not use it."""
    error: Message | None = None
    """One line when the server could not be reached at all."""

    def step(self, step: SpeedStep) -> StepResult | None:
        """Return the result of *step*, or ``None`` when it did not run."""
        return next((item for item in self.steps if item.step is step), None)
