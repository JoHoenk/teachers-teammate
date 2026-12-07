"""What a run is handed from outside: its stores, its ports and the builder of its engines.

A run builds none of these: the composition root builds each adapter once and hands it over, so a
run and the window that started it read and write the same folders.  The one exception is the
engines: they are assembled per job, because a job carries its stop, its anonymizer and its
language — a job says what it is (:class:`EngineJob`) and the one
:class:`~teachers_teammate.application.run._jobs.JobBuilder` makes the engines of it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
import threading
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ...config import Config
    from ...domain.anonymization import AnonymizerNotice
    from ...domain.context_budget import RunWindows
    from ...domain.engine_specs import ReadSpec
    from ...domain.hardware_profile import HardwareDetection
    from ...domain.key_facts import KeyFacts
    from ...domain.ollama_address import ServerLocator
    from ...domain.ollama_discovery import WaitDetail
    from ...domain.run_events import Events
    from ...domain.run_summary import KeepAwakeState
    from ..engines import JobAdditions, TextEngines
    from ..ports import (
        DocumentWriter,
        InputFile,
        InputFolder,
        ModelFiles,
        NameHider,
        OllamaClientFactory,
        PagePreparer,
        PageReader,
        ResultCache,
        RunClient,
        SpeedStore,
        TaskTextMarker,
        WorkLookup,
    )
    from ._jobs import JobBuilder


@dataclass(frozen=True)
class ServerNotes:
    """What a job's client says of the server it asks, while a request is made."""

    #: Told what the server is doing while a request waits; ``None`` keeps quiet about it.
    on_wait: Callable[[WaitDetail], None] | None = None
    #: Called when the answer of a request begins, which is where a run's clock starts.
    on_first_token: Callable[[], None] | None = None


@dataclass(frozen=True)
class JobPages:
    """What a job that reads pages is given for them."""

    #: Where the prepared pages go.
    tmp_dir: Path
    #: Whether the preparation keeps its steps, as the debug folder asks.
    save_steps: bool
    #: Why reading pages with a spec is refused: the privacy rule above every reader.
    refusal: Callable[[ReadSpec], str]


@dataclass(frozen=True)
class EngineJob:
    """One job's engines: the server it asks, the pages it reads and what it carries.

    A run asks for one per start, and the comparison and the speed test ask the same builder for
    theirs (:class:`~teachers_teammate.application.run._jobs.JobBuilder`), so every job reads a
    page, proofreads a text and reviews it the same way.  The client itself is not the job's: the
    root builds the one client from the address, the job's stop and its notes.
    """

    #: The Ollama server this job asks; the root builds the one client that carries its stop.
    ollama_url: str
    #: What this job says as it works; ``None`` for a job whose narrative nobody shows.
    events: Events | None
    #: What the client of this job says of the server.
    notes: ServerNotes
    #: The pages this job reads; ``None`` builds engines that read none (a comparison).
    pages: JobPages | None
    #: What this job adds to the engines: its stop, its anonymizer, its figures.  Its stop also
    #: builds the one client the engines send their requests through.
    added: JobAdditions
    #: The context windows its requests ask for and are checked against.
    windows: RunWindows
    #: The seconds one request may take.
    timeout: float
    #: Privacy's answer to whether a request leaves this computer, for one provider and model.
    online: Callable[[str, str], bool]


if TYPE_CHECKING:
    #: Builds one job's text engines: the reader, the proofreader, the review.
    BuildEngines = Callable[[EngineJob], TextEngines]

    #: The preparation of a run's pages: the folder its images go to, and whether steps are kept.
    PreparerFor = Callable[[Path, bool], PagePreparer]

    #: The built-in reader that keeps the places of a scan's lines, over the run's stop event.
    PlacesReader = Callable[[threading.Event | None], PageReader]

    #: Privacy's anonymizer of one config, and what was left out of it.
    NamesFor = Callable[[Config], tuple[NameHider, AnonymizerNotice | None]]


@dataclass(frozen=True)
class RunDependencies:
    """What a run is given from outside; a run builds none of these itself."""

    #: What the run says as it works, as the events its adapters word: a run has no line of its own.
    events: Events
    #: The files a run reads: the ones a folder holds, and the suffixes they may carry.
    input_folder: InputFolder
    #: What one of those files holds: its pages or its text, its count and the stamp it is keyed
    #: by.
    input_file: InputFile
    #: The results a run stores, one cache per output folder.
    result_cache: ResultCache
    #: The one sample store of this process: the speed estimates read what a run writes.
    samples: SpeedStore
    #: Where the teacher's work is.  The application layer passes the store the window writes to,
    #: so a run reads the corrections the teacher made.
    work_store: WorkLookup
    #: Builds the one client a run keeps for itself: the model check, which carries the run's stop
    #: event.  A job's engines send through the client the root builds of that job.
    client_factory: OllamaClientFactory[RunClient]
    #: Builds the engines of a job: the one builder the comparison and the speed test ask too.
    jobs: JobBuilder
    #: Builds the preparation of a run's pages, into the folder the run names.
    preparer_for: PreparerFor
    #: Builds the built-in reader that keeps the places of a scan's lines.
    places_reader: PlacesReader
    #: Where the page models and the built-in reader's files are; they decide whether it reads.
    model_files: ModelFiles
    #: Privacy's anonymizer of one config, and what it left out: one analyser per session.
    names_for: NamesFor
    #: The writer of this run's output files.
    writer: DocumentWriter
    #: The name a document's stored files carry, from the path the volume spells it by.
    stem_of: Callable[[Path], str]
    #: Tells the time a speed sample was taken.
    clock: Callable[[], str]
    #: The clock a file's seconds are measured with: monotonic, so a clock set back does not make
    #: a file's time negative.
    monotonic: Callable[[], float]
    #: What this computer adds to a cache key: the queue and the run key a result the same way.
    key_facts: KeyFacts
    #: Says whose computer the Ollama address is.  The app's one answer, so a stage and the
    #: privacy badge cannot disagree about a run.
    locate: ServerLocator
    #: Finds the printed text the queue shares, between the reading pass and the rest.  ``None``
    #: proofreads every file as it was read.
    task_text: TaskTextMarker | None = None
    #: Whether the computer is kept awake for this run; the banner says so, and warns when the
    #: run is on battery power.
    keep_awake: KeepAwakeState | None = None
    #: The hardware of the computer that runs Ollama; sizes the context window of local models.
    hardware: HardwareDetection | None = None
