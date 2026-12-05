"""What a run says while it works: events that carry facts, never a sentence.

The command line words them and the window words them, both through ``texts/report.py``, so a
run's lines cannot drift between the two entry points.  An event carries no clock, but it does
carry the seconds a thing took: a duration is a fact, so the run measures it and the presentation
shows it.

One run's events are told to one callable — ``events(event)`` — which the root hands in; a run
puts no policy around it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

from ..messages import Message
from .ollama_discovery import WaitDetail
from .proofreading.review import ReviewCounts
from .run_summary import FileOutcome, KeepAwakeState, RunSummary
from .stages import ProgressStage, Stage
from .storage import StorageRoot


class StepSource(StrEnum):
    """Where the text a step works on came from: the one word that says why it ran."""

    RUN = "run"
    STORED = "stored"
    """An earlier run's stored answer."""
    KEPT = "kept"
    """The teacher worked on it, so their own version is kept."""
    TEACHER = "teacher"
    """The teacher's transcription, which no page is read for."""
    PDF_TEXT = "pdf_text"
    """The text layer the PDF carries."""
    TEXT_FILE = "text_file"
    """A text file, read as it is."""


class RemarkKind(StrEnum):
    """How a remark reads: a note, a warning, or something that did not work."""

    STATUS = "status"
    WARNING = "warning"
    ERROR = "error"


@dataclass(frozen=True)
class RunSettings:
    """The settings a run announces: what its opening block states, as the run met them."""

    recognition: bool
    engine: str
    """The reader's id, as :data:`~teachers_teammate.domain.ocr_engines.ENGINES` names it."""
    model: str
    preprocess: str
    language: str
    ollama_url: str | None
    """The server the run asks, or ``None`` when it asks none."""
    input_dir: Path
    output_dir: Path
    recursive: bool
    debug: bool
    correction: tuple[str, str] | None
    """The provider and model the run proofreads with, or ``None`` when proofreading is off."""
    anonymization: bool
    evaluation: tuple[str, str] | None
    """The provider and model the run reviews with, or ``None`` when the review is off."""
    docx_format: str | None
    """The Word format the run writes, or ``None`` when it writes no Word file."""
    text_files: tuple[bool, bool]
    """Whether the plain and the anonymized text file are written."""


@dataclass(frozen=True)
class RunStarted:
    """A run opens: its settings, its storage and whether the computer is kept awake."""

    settings: RunSettings
    config_file: Path | None = None
    keep_awake: KeepAwakeState | None = None
    storage: StorageRoot | None = None


@dataclass(frozen=True)
class ServerCheck:
    """The server was asked about the model that reads pages: what it found, and that it answered."""

    findings: tuple[Message, ...] = ()


@dataclass(frozen=True)
class StepBuilt:
    """A model step is ready to run: its model was accepted."""

    step: Stage


@dataclass(frozen=True)
class FilesQueued:
    """The files the run works on, counted; a preview prepares them instead of processing them."""

    count: int
    preview: bool = False


@dataclass(frozen=True)
class NoSupportedFiles:
    """The queue holds no file this run can read: the suffixes it would have read."""

    suffixes: tuple[str, ...] = ()


@dataclass(frozen=True)
class QueueStarted:
    """The reading pass opens: it reads the whole queue before anything is proofread."""

    files: int


@dataclass(frozen=True)
class Remark:
    """Something the run says besides a step: a note, a warning, or a failure.

    *file* is the file it is about, or ``None`` when it is about the run itself.
    """

    message: Message
    file: Path | None = None
    kind: RemarkKind = RemarkKind.WARNING


@dataclass(frozen=True)
class QueueReading:
    """The reading pass, which reads the whole queue before anything is proofread, is on a file."""

    file: Path
    number: int
    total: int
    source_id: str = field(kw_only=True)
    """The id the queue, the store and the run key this file by."""


@dataclass(frozen=True)
class QueueRead:
    """The printed text the queue shares was found and stored with the documents."""

    documents: int
    files: int
    worksheets: int


@dataclass(frozen=True)
class PreviewStarted:
    """A preview run opens: the settings it prepares with, and where its pages go."""

    settings: RunSettings
    preview_dir: Path


@dataclass(frozen=True)
class PagePrepared:
    """One page a preview wrote, with the preparation steps that made it."""

    file: Path
    page: str
    steps: tuple[str, ...] = ()


@dataclass(frozen=True)
class FileStarted:
    """A file's turn begins."""

    file: Path
    number: int
    total: int
    source_id: str = field(kw_only=True)
    """The id the queue, the store and the run key this file by."""


@dataclass(frozen=True)
class StepStarted:
    """A step of the current file begins, and where its text comes from."""

    step: ProgressStage | Stage
    source: StepSource
    file: Path | None = None
    source_id: str = field(kw_only=True)
    """The id the queue, the store and the run key this file by."""


@dataclass(frozen=True)
class PagesPrepared:
    """The automatic image preparation is done: the steps it applied and the pages it left."""

    file: Path | None
    steps: tuple[str, ...] = ()
    pages: int = 0
    """``0`` for a file that needs no page prepared (a text file)."""


@dataclass(frozen=True)
class TextLayerUnused:
    """The text layer a PDF carries is not used, and why: its pages are read as scans."""

    note: Message
    file: Path | None = None


@dataclass(frozen=True)
class PlacingLines:
    """The run is finding the lines of a scan, for the Check tab."""

    file: Path | None = None


@dataclass(frozen=True)
class PageRead:
    """The reader is on a page of a file that has several."""

    page: int
    total: int
    file: Path | None = None


@dataclass(frozen=True)
class TextInParts:
    """A text is proofread in several pieces, whose boundaries no edit can cross."""

    parts: int
    step: ProgressStage | Stage
    file: Path | None = None
    """The document the text belongs to; ``None`` in a comparison, which names none."""


@dataclass(frozen=True)
class NamesHidden:
    """Personal data was replaced: before a step, and how much of it."""

    step: ProgressStage | Stage | None
    """The step the hiding was made for; ``None`` for the pass a file makes for its text file."""
    hidden: int
    file: Path | None = None
    before_model: bool = False
    """A pass made for one request of its own (the review), not the one the step shares."""


@dataclass(frozen=True)
class ReadingDone:
    """The pages of a file are read."""

    pages: int
    file: Path | None = None
    in_reading_pass: bool = False
    """The reading pass read the file, ahead of its turn."""
    source_id: str = field(kw_only=True)
    """The id the queue, the store and the run key this file by."""


@dataclass(frozen=True)
class Waiting:
    """A request has no answer yet, and what the server is doing about it."""

    detail: WaitDetail
    file: Path | None = None
    source_id: str = field(kw_only=True)
    """The id the queue, the store and the run key this file by; ``""`` when about no file."""


@dataclass(frozen=True)
class FirstToken:
    """The model began answering: whoever times the request starts its clock here."""

    file: Path | None = None
    source_id: str = field(kw_only=True)
    """The id the queue, the store and the run key this file by; ``""`` when about no file."""


@dataclass(frozen=True)
class FileSeconds:
    """How long a file took, as the run measured it on the clock it was handed."""

    reading: float = 0.0
    proofreading: float = 0.0

    @property
    def total(self) -> float:
        """Return every second the file took."""
        return self.reading + self.proofreading


@dataclass(frozen=True)
class FileDone:
    """A file's turn is over: what happened to it, and what was written for it."""

    outcome: FileOutcome
    saved: tuple[str, ...] = ()
    """The files this turn wrote; empty when nothing was written."""
    review: ReviewCounts = field(default_factory=ReviewCounts)
    """How many changes and unclear places the answer was found to have."""
    seconds: FileSeconds = field(kw_only=True)
    """What the file took: its reading, the reading pass's turn included, and its proofreading."""


@dataclass(frozen=True)
class RunFinished:
    """A run is over: its summary, the files it never started, and the folder it kept."""

    summary: RunSummary
    files_left: int = 0
    """Files the run never started because it was stopped."""
    debug_folder: Path | None = None
    """Where the preparation's steps were kept; ``None`` when a run keeps none."""
    preview_dir: Path | None = None
    """Where a preview put its pages; ``None`` for a run that processed them."""


#: Everything a run says, one closed set: whoever words a run handles every case of this union.
RunEvent = (
    RunStarted
    | ServerCheck
    | StepBuilt
    | FilesQueued
    | NoSupportedFiles
    | QueueStarted
    | Remark
    | QueueReading
    | QueueRead
    | PreviewStarted
    | PagePrepared
    | FileStarted
    | StepStarted
    | PagesPrepared
    | TextLayerUnused
    | PlacingLines
    | PageRead
    | TextInParts
    | NamesHidden
    | ReadingDone
    | Waiting
    | FirstToken
    | FileDone
    | RunFinished
)


#: What a run hands the outside: one callable, no policy around it.
Events = Callable[[RunEvent], None]
