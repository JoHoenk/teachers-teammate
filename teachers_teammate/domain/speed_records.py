"""What the speed test measured and what real runs sampled, as values.

A measurement belongs to a model on a machine: :class:`SpeedKey` carries the server, the model
tag, its digest, the server's version and the graphics card, because each of them can change what
the numbers mean.  :class:`SampleKey` carries no digest: one sample is one page's or one document's
worth of evidence, so a model the server updated replaces the evidence within a class set.

The files that hold these records are :mod:`~teachers_teammate.infrastructure.speed_store`; the
JSON shape is the store's business, not the domain's.
"""

from __future__ import annotations

from dataclasses import dataclass

from .performance_estimate import ModelSpeed, SpeedStep, StepOutcome


@dataclass(frozen=True)
class SpeedKey:
    """What a measurement belongs to: the server, the model and the machine it ran on."""

    server: str
    """The normalised Ollama URL."""
    tag: str
    """The model tag as the app asks for it."""
    digest: str = ""
    """The model's digest; ``""`` when the server did not report one."""
    ollama_version: str = ""
    """The server's version; ``""`` when it did not say."""
    gpu: str = ""
    """The graphics card's name for a local server, ``""`` for a remote one."""


@dataclass(frozen=True)
class StepRecord:
    """What one step of a measurement found."""

    step: SpeedStep
    outcome: StepOutcome
    speed: ModelSpeed | None = None
    message: str = ""


@dataclass(frozen=True)
class SpeedRecord:
    """One run of the speed test, as it is stored."""

    key: SpeedKey
    measured_at: str
    """When it was measured, as an ISO 8601 timestamp in UTC."""
    steps: tuple[StepRecord, ...] = ()
    on_battery: bool | None = None
    """Whether the computer ran on battery power, which slows the card down."""
    shared: bool = False
    """Another model was loaded when the test started, so the times may be too long."""
    swaps: bool = False
    """The models evicted each other, so every file pays both loads."""

    def step(self, step: SpeedStep) -> StepRecord | None:
        """Return the record of *step*, or ``None`` when the test did not measure it."""
        return next((item for item in self.steps if item.step is step), None)

    def measured(self, step: SpeedStep) -> ModelSpeed | None:
        """Return the speed *step* measured, or ``None`` when it was not measured."""
        record = self.step(step)
        return None if record is None else record.speed


@dataclass(frozen=True)
class StoredSpeed:
    """A stored measurement, and whether it still describes this server and this machine."""

    record: SpeedRecord
    current: bool
    """``False`` when the digest, the server version or the card changed since the measurement."""


@dataclass(frozen=True)
class SampleKey:
    """What a sample of a real run belongs to: the server, the model, the step and the mode."""

    server: str
    """The normalised Ollama URL."""
    tag: str
    """The model tag as the app asked for it."""
    step: SpeedStep
    mode: str = ""
    """``"exchange"`` or ``"text"`` for proofreading, ``""`` for the other steps.

    The mode is part of the key because it decides how long the answer is: the exchange answers
    with the text and its explanations, a text-mode answer (corrections only) is about the
    text's length.  Mixing the two would make the answer length meaningless.
    """


@dataclass(frozen=True)
class RunSample:
    """One step's requests for one page or one document, as numbers only.

    Nothing here is text: no page, no file name, no path.  The file can be read, copied or sent
    along without exposing a student's essay.
    """

    read_tps: float = 0.0
    """Tokens of the request the server read per second."""
    write_tps: float = 0.0
    """Tokens of the answer the server wrote per second."""
    load_s: float = 0.0
    """Seconds the server spent loading the model; ``0.0`` when it was already in memory."""
    image_tokens: int = 0
    """Text recognition: tokens of the page image, as the request counted them."""
    answer_tokens: int = 0
    """Tokens of the answer."""
    words: int = 0
    """Words of the text that went through: the page's text, or the text that was proofread."""
    pieces: int = 1
    """Requests the step took: a long text is proofread in several pieces."""
    at: str = ""
    """When the sample was taken, as an ISO 8601 timestamp in UTC."""
