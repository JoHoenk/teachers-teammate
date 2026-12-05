"""What a run is handed from outside: its stores, its ports and the engines of one job.

A run builds none of these: the composition root builds each adapter once and hands it over, so a
run and the window that started it read and write the same folders.  The one exception is the
engines: they are assembled per job, because a job carries its stop, its anonymizer and its
language — the root answers that with :class:`EngineJob`, one call each.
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
    from ...domain.run_events import Events
    from ...domain.run_summary import KeepAwakeState
    from ..engines import JobAdditions, TextEngines
    from ..ports import (
        DocumentWriter,
        InputReader,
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


@dataclass(frozen=True)
class EngineJob:
    """One job's engines: the client it asks, the folder its pages go to and what it carries.

    A run builds one per start, and the comparison, the speed test and a tool build their own; the
    engines are assembled from it by the root's one builder, so every job reads a page, proofreads a
    text and reviews it the same way.
    """

    #: The Ollama client this job asks, carrying its stop and its statistics sink.
    client: RunClient
    #: Where the prepared pages go; ``None`` builds engines that read no pages (a comparison).
    tmp_dir: Path | None
    #: Whether the preparation keeps its steps, as the debug folder asks.
    save_steps: bool
    #: Why reading pages with a spec is refused: the privacy rule above every reader.
    refusal: Callable[[ReadSpec], str]
    #: What this job adds to the engines: its stop, its anonymizer, its sampler, its figures.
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
    #: The files a run reads: the ones a folder holds, and what one of them holds.
    reader: InputReader
    #: The results a run stores, one cache per output folder.
    result_cache: ResultCache
    #: The one sample store of this process: the speed estimates read what a run writes.
    samples: SpeedStore
    #: Where the teacher's work is.  The application layer passes the store the window writes to,
    #: so a run reads the corrections the teacher made.
    work_store: WorkLookup
    #: Builds every Ollama client a run uses, so a run's clients carry its stop event and its
    #: statistics sink.
    client_factory: OllamaClientFactory[RunClient]
    #: Assembles one job's engines, as the comparison, the speed test and a run ask for them.
    engines_for: BuildEngines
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
    #: Privacy's classification of a writing model: ``(provider, model, ollama_url)`` → whether a
    #: request leaves this computer.
    llm_online: Callable[[str, str, str], bool]
    #: Finds the printed text the queue shares, between the reading pass and the rest.  ``None``
    #: proofreads every file as it was read.
    task_text: TaskTextMarker | None = None
    #: Whether the computer is kept awake for this run; the banner says so, and warns when the
    #: run is on battery power.
    keep_awake: KeepAwakeState | None = None
    #: The hardware of the computer that runs Ollama; sizes the context window of local models.
    hardware: HardwareDetection | None = None
