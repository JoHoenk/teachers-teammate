"""One run: the folders it opens, the client it shares, and its file loop.

:class:`RunBatch` is what one start over the selected files is: it refuses a run that may not
write, opens the output folder's cache, builds this run's engines and hands each file to
:class:`~teachers_teammate.application.run._file.FileProcessor`.  The parts it needs are handed in
(:class:`~teachers_teammate.application.run._parts.RunDependencies`); it builds no adapter itself,
and it words nothing: its lines come from ``texts``.

It does not implement a stage: reading, proofreading, the review and the output are
:mod:`~teachers_teammate.application.run._reading` and its neighbours.  It does not define
freshness policy (:mod:`teachers_teammate.domain.freshness`) or store anything itself (the
*ResultCache* port).
"""

from __future__ import annotations

from collections.abc import Sequence
import logging
from pathlib import Path
import threading
from typing import NamedTuple

from ...config import Config
from ...domain.language import Language
from ...domain.ocr_engines import reads_with_model
from ...domain.ollama_discovery import WaitDetail
from ...domain.output_files import output_folder_problem
from ...domain.run_events import (
    FileDone,
    FilesQueued,
    FileStarted,
    FirstToken,
    NoSupportedFiles,
    QueueReading,
    Remark,
    RemarkKind,
    RunEvent,
    RunFinished,
    RunStarted,
    ServerCheck,
    StepBuilt,
    Waiting,
)
from ...domain.run_summary import KeepAwakeState, RunSummary
from ...domain.stages import Stage
from ...domain.storage import StorageRoot
from ...domain.task_text import MIN_DOCUMENTS
from ...exceptions import OllamaUnreachableError, ProviderNotAvailableError
from ...messages import (
    Message,
    evaluation_needs_correction,
    kind_of,
    message_of,
    text_in_input_folder,
)
from ..documents import source_id_of
from ..engines import JobAdditions, ProofreadText, TextEngines
from ..ports import (
    DocumentWriter,
    Evaluator,
    NameHider,
    OutputCache,
    RunClient,
)
from . import _preview
from ._file import FileProcessor, FileProcessorDeps
from ._files import run_files as _run_files_coordinator
from ._freshness import CacheReconciliationService
from ._output import OutputPlan, create_output_folder
from ._parts import EngineJob, RunDependencies
from ._preprocess import PreprocessService
from ._results import ProcessingResult
from ._samples import RunStatsCollector, StepSampler
from ._settings import settings_of
from ._stages import RunStages
from ._task_text_pass import mark_task_text
from ._timing import RunTiming

_logger = logging.getLogger(__name__)


# ── Pipeline ───────────────────────────────────────────────────────────────


class _RunStart(NamedTuple):
    """What a run needs set up before it reads the first file."""

    tmp_dir: Path
    """Where the intermediate images, the previews and the state of the run go."""
    cache: OutputCache
    """What is already done for each file, and the pages a teacher sees of it."""


class RunBatch:
    """One start over the selected files: the files it is given, and the summary it leaves.

    Parameters
    ----------
    config:
        Full runtime configuration.
    files:
        The files this run processes, in the order the adapter listed them.  The run does not
        look for files itself: the queue the teacher sees and the files that are read are the
        same list.
    config_file:
        Path to the loaded config file, shown in the startup banner.
    stop_event:
        Optional threading event ("Stop now"); when set the run cancels the Ollama request
        being made, stops the file being processed before its next step and starts no further
        file.  What was already done stays stored.
    stop_after_file_event:
        Optional threading event ("Stop after this file"); when set the file being processed
        is finished completely and no further file is started.
    dependencies:
        What the run is given from outside: its stores, its ports and its engines' builder;
        see :class:`~teachers_teammate.application.run._parts.RunDependencies`.
    """

    def __init__(
        self,
        config: Config,
        files: Sequence[Path],
        stop_event: threading.Event | None = None,
        *,
        stop_after_file_event: threading.Event | None = None,
        config_file: Path | None = None,
        dependencies: RunDependencies,
    ) -> None:
        self._config = config
        self._files = list(files)
        self._config_file = config_file
        self._stop_event = stop_event
        self._stop_after_file_event = stop_after_file_event
        #: The file the run is on, so a note from the Ollama client can name it.
        self._current_file: Path | None = None
        #: The id of each file this run resolved, so no event resolves a path a second time.
        self._source_ids: dict[Path, str] = {}
        self._debug_folder: Path | None = None
        deps = dependencies
        self._deps = deps
        self._keep_awake: KeepAwakeState | None = deps.keep_awake
        self._hardware = deps.hardware
        self._stages = RunStages(config, deps, events=deps.events, hardware=deps.hardware)
        #: How long this run's files take, measured on the clock the root handed in.  Per run, so
        #: a stopped run's open reading pass and its stamps end with it.
        self._timing = RunTiming(deps.monotonic)

    # ── public ────────────────────────────────────────────────────────────

    def run(self) -> RunSummary:
        """Run the batch, and end what the run says with its summary, whatever it is."""
        summary = self._run()
        self._emit(
            RunFinished(
                summary=summary,
                files_left=len(summary.not_started),
                debug_folder=self._debug_folder,
            )
        )
        return summary

    def _run(self) -> RunSummary:
        """Execute the full pipeline and return what happened to each file.

        A stopped run is no failure: ``exit_code`` is ``1`` only when a file failed or the run
        could not start.
        """
        refusal = self._refuse_folders() or create_output_folder(
            self._deps.writer, self._config.output_dir
        )
        if refusal is not None:
            self._refused(refusal)
            return RunSummary(error=refusal)
        start = self._prepare_run()
        # One client for the whole run, built before the model check so that check can be
        # abandoned by "Stop now" like any other request.
        client, run_stats = self._ollama_client()
        unreadable = self._check_ocr_model(client)
        if unreadable is not None:
            return RunSummary(error=unreadable)
        try:
            file_processor = self._setup_services(start.tmp_dir, start.cache, client, run_stats)
        except (ValueError, RuntimeError, ProviderNotAvailableError) as exc:
            said = message_of(exc)
            self._refused(said)
            return RunSummary(error=said)
        files = self._files
        if not files:
            self._emit(NoSupportedFiles(suffixes=tuple(self._deps.reader.suffixes())))
            return RunSummary()
        self._emit(FilesQueued(count=len(files)))
        unread = self._mark_task_text(files, file_processor)
        summary = self._run_files(files, file_processor, start.cache, unread=unread)
        if self._config.debug:
            self._debug_folder = start.tmp_dir
        return summary

    def _refused(self, said: Message) -> None:
        """Say why this run does not start, or the file with it: the command line and the log."""
        self._emit(Remark(message=said, kind=RemarkKind.ERROR))

    def _refuse_folders(self) -> Message | None:
        """Return why a run may not write there, or ``None`` when both folders are fine."""
        cfg = self._config
        problem = output_folder_problem(
            writes_text_files=cfg.output.writes_text_files,
            output_dir=cfg.output_dir.resolve(),
            input_dir=cfg.input_dir.resolve(),
            recursive=cfg.recursive,
        )
        # ``output_folder_problem`` names one problem: the text files would land where the run
        # reads its inputs, so that is the message the row and the log carry.
        return None if problem is None else text_in_input_folder()

    def _prepare_run(self) -> _RunStart:
        """Open the run's cache, and say where the teacher's work is kept."""
        cfg = self._config
        cache = self._deps.result_cache.for_output(cfg.output_dir, debug=cfg.debug)
        tmp_dir = cache.folder
        storage: StorageRoot = self._deps.result_cache.storage()
        self._emit(
            RunStarted(
                settings=settings_of(cfg),
                config_file=self._config_file,
                keep_awake=self._keep_awake,
                storage=storage,
            )
        )
        return _RunStart(tmp_dir, cache)

    def _check_ocr_model(self, client: RunClient) -> Message | None:
        """Return why the model that reads the pages cannot be used, or ``None``.

        Asks through the run's own *client*, so the request it makes belongs to the run and
        "Stop now" abandons it.
        """
        cfg = self._config
        if not (cfg.recognition_enabled and reads_with_model(cfg.ocr.engine)):
            return None
        try:
            findings = client.check_model(cfg.ocr.model)
        except (RuntimeError, OllamaUnreachableError) as exc:
            said = message_of(exc)
            self._refused(said)
            return said
        self._emit(ServerCheck(findings=tuple(findings)))
        return None

    def run_preview_only(self) -> RunSummary:
        """Prepare every selected file's pages and report what the preparation did.

        No page is read, no text proofread and no output written: the teacher sees exactly the
        pages the reader would be sent.
        """
        return _preview.run_preview(
            self._config,
            self._files,
            dependencies=self._deps,
            stop_event=self._stop_event,
        )

    # ── private ───────────────────────────────────────────────────────────

    def _run_files(
        self,
        files: list[Path],
        file_processor: FileProcessor,
        cache: OutputCache,
        *,
        unread: dict[Path, ProcessingResult],
    ) -> RunSummary:
        """Run every file; one the reading pass could not read reports why, without a second try."""

        def process(file: Path) -> ProcessingResult:
            result = unread.pop(file, None)
            return result if result is not None else file_processor.process(file)

        return _run_files_coordinator(
            files,
            process_file=process,
            cleanup_tmp=lambda: self._cleanup_tmp(cache),
            stop_event=self._stop_event,
            stop_after_file_event=self._stop_after_file_event,
            events=self._emit,
            seconds=self._timing.seconds_of,
            source_id=self._source_id,
        )

    def _mark_task_text(
        self, files: list[Path], file_processor: FileProcessor
    ) -> dict[Path, ProcessingResult]:
        """Read the queue first and mark the printed text it shares, before anything is proofread.

        Two passes are only made when there is something to compare: the switch is on and the
        queue holds at least :data:`~teachers_teammate.domain.task_text.MIN_DOCUMENTS`
        documents.  A stop in the reading pass, by either button, ends the work there: nothing is
        proofread, and the run that follows reports every file as not started.
        """
        marker = self._deps.task_text
        if (
            marker is None
            or not self._config.proofreading.skip_task_text
            or len(files) < MIN_DOCUMENTS
        ):
            return {}
        return mark_task_text(
            files,
            read=file_processor.read,
            mark=lambda queued: marker.mark_a_queue(self._config, queued),
            stopping=self._stopping,
            events=self._emit,
            started=self._on_read_first,
        ).unread

    def _stopping(self) -> bool:
        """Return whether the run was asked to stop."""
        return bool(
            (self._stop_event and self._stop_event.is_set())
            or (self._stop_after_file_event and self._stop_after_file_event.is_set())
        )

    def _on_read_first(self, file: Path, idx: int, total: int) -> None:
        """Remember which file the reading pass is on, then say it."""
        self._emit(
            QueueReading(file=file, number=idx, total=total, source_id=self._source_id(file))
        )

    def _emit(self, event: RunEvent) -> None:
        """Say *event*, following which file the run is on and how long it has been on it."""
        self._timing.feed(event)
        match event:
            case FileStarted() | QueueReading():
                self._current_file = event.file
            case FileDone():
                self._current_file = None
        self._deps.events(event)

    def _source_id(self, file: Path) -> str:
        """Return the id *file* is keyed by, resolved once for this run."""
        known = self._source_ids.get(file)
        if known is None:
            known = self._source_ids[file] = source_id_of(file)
        return known

    def _current_id(self) -> str:
        """Return the id of the file the run is on, or ``""`` between files."""
        return "" if self._current_file is None else self._source_id(self._current_file)

    def _waiting(self, detail: WaitDetail) -> None:
        """Say what the server is doing with the request that has no answer yet."""
        self._emit(Waiting(detail=detail, file=self._current_file, source_id=self._current_id()))

    def _first_token(self) -> None:
        """Say that the model began answering: the run's clock starts here, not at the request."""
        self._emit(FirstToken(file=self._current_file, source_id=self._current_id()))

    def _ollama_client(self) -> tuple[RunClient, RunStatsCollector]:
        """Return the one client every Ollama stage shares, and the collector it fills.

        It comes from the factory composition passes in, with this run's stop event — so "Stop
        now" abandons the request being made, whichever stage made it.  What each request costs
        is read off its answer, so the run's figures reach the collector through the engines and
        the client keeps no sink of its own.
        """
        cfg = self._config
        run_stats = RunStatsCollector(
            cfg.ollama_url, self._deps.samples.add, clock=self._deps.clock
        )
        # The client is the only place that sees a request waiting for the server, so it is where
        # the run learns what the server is doing and when the answer really began: it is built
        # with the run's two notes, not told them afterwards.
        client = self._deps.client_factory(
            cfg.ollama_url,
            cancel_event=self._stop_event,
            on_wait=self._waiting,
            on_first_token=self._first_token,
        )
        return client, run_stats

    def _setup_services(
        self,
        tmp_dir: Path,
        cache: OutputCache,
        ollama_client: RunClient,
        run_stats: RunStatsCollector,
    ) -> FileProcessor:
        """Build all pipeline services and return a ready-to-use FileProcessor."""
        cfg = self._config
        stages = self._stages

        anonymizer = stages.build_anonymizer_for_run()
        job = self._engine_job(tmp_dir, ollama_client, anonymizer, run_stats)
        engines = self._deps.engines_for(job)
        page_reading = engines.reader(engines.read_spec(cfg))

        correction, evaluation = self._text_steps(engines)

        writer: DocumentWriter = self._deps.writer
        text_anonymizer = stages.build_text_anonymizer(anonymizer)

        cache_service = CacheReconciliationService(
            state_repo=cache.documents,
            artifact_store=cache.pages,
            config=cfg,
            windows=stages.resolved_windows(),
            facts=self._deps.key_facts,
            work_store=self._deps.work_store,
            stem=self._deps.stem_of,
        )
        preprocess_service = PreprocessService(
            tmp_dir=tmp_dir,
            prepare=page_reading.prepare,
            reader=self._deps.reader,
            ocr=cfg.ocr,
        )
        return FileProcessor(
            FileProcessorDeps(
                output_dir=cfg.output_dir,
                plan=OutputPlan.of(cfg),
                text_anonymizer=text_anonymizer,
                language=Language(cfg.language),
                cache_service=cache_service,
                reader=self._deps.reader,
                writer=writer,
                preprocess_service=preprocess_service,
                page_reading=page_reading,
                correction=correction,
                evaluation=evaluation,
                anonymizer=anonymizer,
                scan_places=stages.build_scan_places(self._stop_event),
                recognize=cfg.recognition_enabled,
                stop_event=self._stop_event,
                events=self._emit,
                source_id=self._source_id,
                stats=run_stats,
            )
        )

    def _engine_job(
        self,
        tmp_dir: Path,
        client: RunClient,
        anonymizer: NameHider | None,
        stats: RunStatsCollector,
    ) -> EngineJob:
        """Return what this run's engines are assembled from: its client and what it carries."""
        cfg = self._config
        stages = self._stages
        return EngineJob(
            client=client,
            tmp_dir=tmp_dir,
            save_steps=cfg.debug,
            refusal=stages.reading_refusal,
            added=JobAdditions(
                stop_event=self._stop_event,
                names=anonymizer,
                sampler=StepSampler(stats),
                figures=stats.record,
            ),
            windows=stages.resolved_windows(),
            timeout=float(cfg.ocr_timeout),
            online=lambda provider, model: self._deps.llm_online(provider, model, cfg.ollama_url),
        )

    def _text_steps(self, engines: TextEngines) -> tuple[ProofreadText | None, Evaluator | None]:
        """Return what this run proofreads with and what it reviews with, either one ``None``.

        The two are asked of the same engines, so the review is always sent to the model the run
        proofreads with, and a review asked for without a proofreading says why it is skipped.
        """
        cfg = self._config
        correction = None
        if cfg.proofreading.enabled:
            correction = engines.proofreader(engines.proofread_spec(cfg))
            self._emit(StepBuilt(step=Stage.CORRECTION))
        evaluation = None
        if cfg.review.enabled:
            if correction is None:
                # A review judges a corrected text; without one there is nothing to review.
                self._emit(Remark(message=evaluation_needs_correction()))
            else:
                evaluation = engines.reviewer(engines.review_spec(cfg))
                self._emit(StepBuilt(step=Stage.EVALUATION))
        return correction, evaluation

    def _cleanup_tmp(self, cache: OutputCache) -> None:
        if self._config.debug:
            return
        try:
            cache.pages.cleanup_intermediate_images()
        except OSError as exc:
            _logger.warning("Could not remove temporary images: %s", kind_of(exc))
