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
from ...domain.ocr_engines import reads_with_model
from ...domain.ollama_discovery import WaitDetail
from ...domain.output_files import output_folder_problem
from ...domain.run_summary import KeepAwakeState, RunSummary
from ...domain.storage import StorageRoot
from ...domain.task_text import MIN_DOCUMENTS
from ...exceptions import OllamaUnreachableError, ProviderNotAvailableError
from ...messages import Message, kind_of, message_of, text_in_input_folder
from ...texts import report as report_text
from ..engines import JobAdditions, ProofreadText, TextEngines
from ..ports import (
    DocumentWriter,
    Evaluator,
    NameHider,
    OutputCache,
    ProgressCallbacks,
    Reporter,
    RunClient,
)
from . import _preview, _report
from ._file import FileProcessor, FileProcessorDeps
from ._files import run_files as _run_files_coordinator
from ._freshness import CacheReconciliationService
from ._output import OutputPlan
from ._parts import EngineJob, RunDependencies
from ._preprocess import PreprocessService
from ._results import ProcessingResult
from ._samples import RunStatsCollector, StepSampler
from ._stages import RunStages
from ._task_text_pass import mark_task_text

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
    progress:
        Optional per-file progress hooks; see
        :class:`~teachers_teammate.application.ports.ProgressCallbacks`.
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
        progress: ProgressCallbacks | None = None,
    ) -> None:
        self._config = config
        self._files = list(files)
        self._config_file = config_file
        self._stop_event = stop_event
        self._stop_after_file_event = stop_after_file_event
        self._progress = progress or ProgressCallbacks()
        #: The file the run is on, so a note from the Ollama client can name it.
        self._current_source_id = ""
        deps = dependencies
        self._deps = deps
        self._keep_awake: KeepAwakeState | None = deps.keep_awake
        self._battery_warning = deps.battery_warning
        self._reporter: Reporter = deps.reporter
        self._hardware = deps.hardware
        self._stages = RunStages(config, deps, reporter=deps.reporter, hardware=deps.hardware)

    # ── public ────────────────────────────────────────────────────────────

    def run(self) -> RunSummary:
        """Execute the full pipeline and return what happened to each file.

        A stopped run is no failure: ``exit_code`` is ``1`` only when a file failed or the run
        could not start.
        """
        refusal = self._refuse_folders()
        if refusal is not None:
            self._reporter.error(str(refusal))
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
            self._reporter.error(str(said))
            return RunSummary(error=said)
        files = self._files
        if not files:
            return self._report_no_files()
        self._reporter.status(report_text.files_to_process(len(files)))
        unread = self._mark_task_text(files, file_processor)
        summary = self._run_files(files, file_processor, start.tmp_dir, start.cache, unread=unread)
        _report.summary(summary, self._reporter)
        return summary

    def _refuse_folders(self) -> Message | None:
        """Return why a run may not write there, or ``None`` when both folders are fine."""
        cfg = self._config
        problem = output_folder_problem(
            writes_text_files=cfg.writes_text_files,
            output_dir=cfg.output_dir.resolve(),
            input_dir=cfg.input_dir.resolve(),
            recursive=cfg.recursive,
        )
        # ``output_folder_problem`` names one problem: the text files would land where the run
        # reads its inputs, so that is the message the row and the log carry.
        return None if problem is None else text_in_input_folder()

    def _prepare_run(self) -> _RunStart:
        """Create the run's folders and stores, and say where the teacher's work is kept."""
        cfg = self._config
        reporter = self._reporter
        cache = self._deps.result_cache.for_output(cfg.output_dir, debug=cfg.debug)
        tmp_dir = cache.folder
        storage: StorageRoot = self._deps.result_cache.storage()
        reporter.status(report_text.storage_root(storage.path.resolve(), storage.source))
        _report.banner(
            cfg,
            reporter,
            config_file=self._config_file,
            keep_awake=self._keep_awake,
            battery_warning=self._battery_warning,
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
            client.check_model(cfg.ocr.model, self._reporter)
        except (RuntimeError, OllamaUnreachableError) as exc:
            said = message_of(exc)
            self._reporter.error(str(said))
            return said
        self._reporter.status(report_text.OLLAMA_CHECKED)
        return None

    def _report_no_files(self) -> RunSummary:
        """Say which files a run reads; the queue holds none of them."""
        supported = ", ".join(s.lstrip(".").upper() for s in sorted(self._deps.reader.suffixes()))
        self._reporter.status(report_text.no_supported_files(supported))
        return RunSummary()

    def run_preview_only(self) -> RunSummary:
        """Prepare every selected file's pages and report what the preparation did.

        No page is read, no text proofread and no output written: the teacher sees exactly the
        pages the reader would be sent.
        """
        if not self._files:
            return self._report_no_files()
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
        tmp_dir: Path,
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
            cleanup_tmp=lambda: self._cleanup_tmp(tmp_dir, cache),
            stop_event=self._stop_event,
            stop_after_file_event=self._stop_after_file_event,
            on_file_started=self._on_file_started,
            on_file_done=self._progress.on_file_done,
            reporter=self._reporter,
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
        if marker is None or not self._config.skip_task_text or len(files) < MIN_DOCUMENTS:
            return {}
        return mark_task_text(
            files,
            read=file_processor.read,
            mark=lambda queued: marker.mark_a_queue(self._config, queued),
            stopping=self._stopping,
            reporter=self._reporter,
            started=self._on_read_first,
        ).unread

    def _stopping(self) -> bool:
        """Return whether the run was asked to stop."""
        return bool(
            (self._stop_event and self._stop_event.is_set())
            or (self._stop_after_file_event and self._stop_after_file_event.is_set())
        )

    def _on_read_first(self, file: Path, idx: int, total: int) -> None:
        """Remember which file the reading pass is on, then pass the event on."""
        self._current_source_id = str(file.resolve())
        if self._progress.on_read_first is not None:
            self._progress.on_read_first(self._current_source_id, file.name, idx, total)

    def _on_file_started(self, source_id: str, name: str, idx: int, total: int) -> None:
        """Remember which file the run is on, then pass the event on."""
        self._current_source_id = source_id
        if self._progress.on_file_started is not None:
            self._progress.on_file_started(source_id, name, idx, total)

    def _on_ollama_detail(self, detail: WaitDetail) -> None:
        """Pass what the server is doing with the request to the run's progress hooks."""
        if self._progress.on_stage_detail is not None:
            self._progress.on_stage_detail(self._current_source_id, detail)

    def _on_ollama_first_token(self) -> None:
        """Say that the model began answering: the run's clock starts here, not at the request."""
        if self._progress.on_first_token is not None:
            self._progress.on_first_token(self._current_source_id)

    def _ollama_client(self) -> tuple[RunClient, RunStatsCollector]:
        """Return the one client every Ollama stage shares, and the collector it reports to.

        It comes from the factory composition passes in, with this run's stop event — so "Stop
        now" abandons the request being made, whichever stage made it — and with the collector
        as its sink, so one sink sees the whole run and can turn each step into a sample of how
        fast this machine is.
        """
        cfg = self._config
        run_stats = RunStatsCollector(
            cfg.ollama_url, self._deps.samples.add, clock=self._deps.clock
        )
        client = self._deps.client_factory(
            cfg.ollama_url, cancel_event=self._stop_event, stats_sink=run_stats.record
        )
        # The client is the only place that sees a request waiting for the server, so it is where
        # the run learns what the server is doing and when the answer really began.
        client.detail_sink = self._on_ollama_detail
        client.first_token_sink = self._on_ollama_first_token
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
        sampler = StepSampler(run_stats)
        job = self._engine_job(tmp_dir, ollama_client, anonymizer, sampler)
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
                language=cfg.language,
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
                on_ocr_done=self._progress.on_ocr_done,
                on_stage_started=self._progress.on_stage_started,
                reporter=self._reporter,
                stats=run_stats,
            )
        )

    def _engine_job(
        self,
        tmp_dir: Path,
        client: RunClient,
        anonymizer: NameHider | None,
        sampler: StepSampler | None,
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
                sampler=sampler,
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
        if cfg.correction_enabled:
            correction = engines.proofreader(engines.proofread_spec(cfg))
            self._reporter.status(report_text.CORRECTION_LLM_BUILT)
        evaluation = None
        if cfg.evaluation_enabled:
            if correction is None:
                # A review judges a corrected text; without one there is nothing to review.
                self._reporter.warn(report_text.EVALUATION_NEEDS_CORRECTION)
            else:
                evaluation = engines.reviewer(engines.review_spec(cfg))
                self._reporter.status(report_text.EVALUATION_LLM_BUILT)
        return correction, evaluation

    def _cleanup_tmp(self, tmp_dir: Path, cache: OutputCache) -> None:
        if self._config.debug:
            self._reporter.status(report_text.debug_files_kept(tmp_dir))
            return
        try:
            cache.pages.cleanup_intermediate_images()
        except OSError as exc:
            _logger.warning("Could not remove temporary images: %s", kind_of(exc))
