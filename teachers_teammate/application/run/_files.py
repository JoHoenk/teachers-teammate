"""Workflow coordinator for per-file batch execution orchestration."""

from __future__ import annotations

from collections.abc import Callable
import logging
from pathlib import Path
import threading

from ...domain.proofreading.review import ReviewCounts, align
from ...domain.run_events import Events, FileDone, FileSeconds, FileStarted
from ...domain.run_summary import FileOutcome, FileStatus, RunSummary
from ...messages import log_failure, unexpected_error
from ..documents import source_id_of
from ._results import ProcessingResult

_logger = logging.getLogger(__name__)

ProcessFileFn = Callable[[Path], ProcessingResult]
CleanupFn = Callable[[], None]
SecondsFn = Callable[[str], FileSeconds]
SourceIdFn = Callable[[Path], str]


def run_files(
    files: list[Path],
    *,
    process_file: ProcessFileFn,
    cleanup_tmp: CleanupFn,
    stop_event: threading.Event | None = None,
    stop_after_file_event: threading.Event | None = None,
    events: Events,
    seconds: SecondsFn,
    source_id: SourceIdFn = source_id_of,
) -> RunSummary:
    """Iterate *files*, calling *process_file* for each, and return the names by outcome.

    Two events end a run.  *stop_after_file_event* keeps new files from starting: the one being
    processed finishes completely.  *stop_event* ("Stop now") also makes the file being
    processed stop at its next step (see ``FileProcessor``); both leave the files that never
    started in ``not_started``.

    One file never ends the run: an error no stage expected fails that file alone, with its
    traceback in the log, and the next file runs.  A stop and an interrupt are not such an
    error and are left to the layers above.

    *seconds* answers how long a file took, by its source id: the run keeps the time of its own
    files, so every ``FileDone`` carries its own.
    """
    total = len(files)
    succeeded: list[str] = []
    failed: list[str] = []
    skipped: list[str] = []
    stopped: list[str] = []
    not_started: list[str] = []
    try:
        for idx, file in enumerate(files, start=1):
            file_id = source_id(file)
            if (stop_event and stop_event.is_set()) or (
                stop_after_file_event and stop_after_file_event.is_set()
            ):
                not_started = [f.name for f in files[idx - 1 :]]
                break
            events(FileStarted(file=file, number=idx, total=total, source_id=file_id))
            result, review = _process_one(process_file, file)
            outcome = _outcome(file_id, file.name, result)
            events(
                FileDone(
                    outcome=outcome, saved=result.saved, review=review, seconds=seconds(file_id)
                )
            )
            if outcome.status is FileStatus.STOPPED:
                stopped.append(file.name)
            elif outcome.status is FileStatus.SKIPPED:
                skipped.append(file.name)
            elif outcome.status is FileStatus.SAVED:
                for warning in outcome.warnings:
                    _logger.warning("%s", warning)
                succeeded.append(file.name)
            else:
                failed.append(file.name)
    finally:
        cleanup_tmp()
    return RunSummary(
        succeeded=tuple(succeeded),
        failed=tuple(failed),
        skipped=tuple(skipped),
        stopped=tuple(stopped),
        not_started=tuple(not_started),
    )


def _process_one(process_file: ProcessFileFn, file: Path) -> tuple[ProcessingResult, ReviewCounts]:
    """Return what *process_file* says about *file* and the figures of its review.

    The safety net of the run: whatever a stage lets escape — counting the review's changes
    included — becomes this one file's failure, so the files around it are processed and saved
    all the same.  ``KeyboardInterrupt`` and ``SystemExit`` derive from ``BaseException`` and
    reach the caller as they should.
    """
    try:
        result = process_file(file)
        return result, _review_counts(result)
    except Exception as exc:  # noqa: BLE001  # the net of the run: any stage may raise anything
        log_failure(_logger, f"Unexpected error while processing {file.name}", exc)
        return ProcessingResult.failure(unexpected_error()), ReviewCounts()


def _outcome(source_id: str, name: str, result: ProcessingResult) -> FileOutcome:
    """Return what happened to one file, as the adapters read it."""
    if result.stopped:
        return FileOutcome(
            source_id=source_id,
            name=name,
            status=FileStatus.STOPPED,
            stopped_stage=result.stopped_stage,
        )
    if result.skipped:
        return FileOutcome(
            source_id=source_id, name=name, status=FileStatus.SKIPPED, error=result.message
        )
    if result.ok:
        return FileOutcome(
            source_id=source_id, name=name, status=FileStatus.SAVED, warnings=result.warnings
        )
    return FileOutcome(
        source_id=source_id, name=name, status=FileStatus.FAILED, error=result.message
    )


def _review_counts(result: ProcessingResult) -> ReviewCounts:
    """Return the figures of the review of a saved *result*, counted on the diff of its texts."""
    if not result.ok or result.transcription is None or result.corrected is None:
        return ReviewCounts()
    if result.answer_review is None:
        return ReviewCounts()
    aligned = align(result.transcription.plain, result.corrected.plain, result.answer_review)
    return aligned.counts
