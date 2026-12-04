"""The run's preview: what the preparation makes of each page, and nothing read.

A preview is for the teacher to see what the reader would be sent: every selected file is loaded
through the *InputReader*, each page goes through the preparation the run would use, and the
prepared pages are reported.  No page is read, no text proofread, no output written.

:func:`run_preview` is the preview of a batch;
:class:`~teachers_teammate.application.engines.PagePreview` is the preview of one page, which the
image-preparation settings ask.
"""

from __future__ import annotations

from collections.abc import Sequence
import logging
from pathlib import Path
import threading

from ...config import Config
from ...domain.run_summary import RunSummary
from ...messages import kind_of, log_failure, reported_message
from ...texts import report as report_text
from ..ports import OutputCache, Reporter
from . import _report
from ._output import create_output_folder
from ._parts import RunDependencies
from ._preprocess import PreprocessService

_logger = logging.getLogger(__name__)


def run_preview(
    config: Config,
    files: Sequence[Path],
    *,
    dependencies: RunDependencies,
    stop_event: threading.Event | None = None,
) -> RunSummary:
    """Prepare every page of *files* and report what the preparation did to each."""
    reporter = dependencies.reporter
    refusal = create_output_folder(dependencies.writer, config.output_dir)
    if refusal is not None:
        reporter.error(str(refusal))
        return RunSummary(error=refusal)
    cache = dependencies.result_cache.for_output(config.output_dir, debug=config.debug)
    artifacts = cache.folder

    _report.preview_banner(config, reporter, artifacts)
    if not files:
        return _report.no_files(dependencies.reader, reporter)

    # Nothing is read, so no reader is built and no reading is refused: only the preparation.
    preparer = dependencies.preparer_for(artifacts, config.debug)
    recipe = config.ocr.recipe
    service = PreprocessService(
        tmp_dir=artifacts,
        prepare=lambda image: preparer.prepare(image, recipe),
        reader=dependencies.reader,
        ocr=config.ocr,
    )
    try:
        summary = _each_file(service, files, reporter, stop_event)
    finally:
        _cleanup(cache)
    _report.preview_summary(summary, reporter, artifacts)
    return summary


def _each_file(
    service: PreprocessService,
    files: Sequence[Path],
    reporter: Reporter,
    stop_event: threading.Event | None,
) -> RunSummary:
    """Prepare every file, and return the names sorted by what happened to them."""
    total = len(files)
    reporter.status(report_text.files_to_preprocess(total))

    succeeded: list[str] = []
    failed: list[str] = []
    for idx, file in enumerate(files, start=1):
        if stop_event and stop_event.is_set():
            reporter.status(report_text.STOPPED_BY_USER)
            break
        reporter.status(report_text.processing(idx, total, file.name))
        try:
            _prepare_one(file, service, reporter)
        except Exception as exc:  # noqa: BLE001  # a page the preparation cannot make skips the file; the batch must go on
            log_failure(_logger, f"preview of {file.name}", exc)
            reporter.error(_failure_line(file, exc))
            failed.append(file.name)
        else:
            succeeded.append(file.name)
    return RunSummary(succeeded=tuple(succeeded), failed=tuple(failed))


def _failure_line(file: Path, error: BaseException) -> str:
    """Return the row of a file whose preparation failed.

    A foreign error's own words can quote the page that choked it, so they stay in the log's
    frames: the teacher reads the app's own sentence instead.
    """
    return f"{file.name}: {reported_message(error)}"


def _prepare_one(file: Path, service: PreprocessService, reporter: Reporter) -> None:
    """Prepare one file's pages and report what each page went through."""
    prepared = service.preprocess_input(file)
    if prepared.reading_hint is not None:
        reporter.status(report_text.PREPROCESSING_SKIPPED_TEXT)
        return
    for out_path, page_steps in zip(prepared.ocr_inputs, prepared.steps_per_page, strict=False):
        reporter.status(report_text.prepared_page(out_path.name, ", ".join(page_steps)))


def _cleanup(cache: OutputCache) -> None:
    """Delete what the preview wrote besides its result, in the cache it wrote to.

    The stored previews of a file live in the same folder and are named after it, and the
    prepared pages are what the run was for, so only the step snapshots and the pages as they
    were rendered go.
    """
    try:
        cache.pages.cleanup_intermediate_images(keep_prepared_pages=True)
    except OSError as exc:
        _logger.warning("Could not remove preview images: %s", kind_of(exc))
