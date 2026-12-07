"""The run's preview: what the preparation makes of each page, and nothing read.

A preview is for the teacher to see what the reader would be sent: every selected file is loaded
through the *InputFile*, each page goes through the preparation the run would use, and the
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
from ...domain.run_events import (
    Events,
    FilesQueued,
    FileStarted,
    NoSupportedFiles,
    PagePrepared,
    PagesPrepared,
    PreviewStarted,
    Remark,
    RemarkKind,
    RunFinished,
)
from ...domain.run_summary import RunSummary
from ...messages import kind_of, log_failure, reported_message
from ..documents import source_id_of
from ..ports import OutputCache
from ._output import create_output_folder
from ._parts import RunDependencies
from ._preprocess import PreprocessService
from ._settings import settings_of

_logger = logging.getLogger(__name__)


def run_preview(
    config: Config,
    files: Sequence[Path],
    *,
    dependencies: RunDependencies,
    stop_event: threading.Event | None = None,
) -> RunSummary:
    """Prepare every page of *files* and report what the preparation did to each.

    A preview that returns has said ``RunFinished``, a refused one and one over no files
    included: a run ends once, and the caller ends it no other way.
    """
    events = dependencies.events
    refusal = create_output_folder(dependencies.writer, config.output_dir)
    if refusal is not None:
        events(Remark(message=refusal, kind=RemarkKind.ERROR))
        summary = RunSummary(error=refusal)
        events(RunFinished(summary=summary))
        return summary
    cache = dependencies.result_cache.for_output(config.output_dir, debug=config.debug)
    artifacts = cache.folder

    events(PreviewStarted(settings=settings_of(config), preview_dir=artifacts))
    if not files:
        events(NoSupportedFiles(suffixes=tuple(dependencies.input_folder.suffixes())))
        summary = RunSummary()
        events(RunFinished(summary=summary))
        return summary

    # Nothing is read, so no reader is built and no reading is refused: only the preparation.
    preparer = dependencies.preparer_for(artifacts, config.debug)
    recipe = config.ocr.recipe
    service = PreprocessService(
        tmp_dir=artifacts,
        prepare=lambda image: preparer.prepare(image, recipe),
        input_file=dependencies.input_file,
        ocr=config.ocr,
    )
    try:
        summary, left = _each_file(service, files, events, stop_event)
    finally:
        _cleanup(cache)
    events(RunFinished(summary=summary, files_left=left, preview_dir=artifacts))
    return summary


def _each_file(
    service: PreprocessService,
    files: Sequence[Path],
    events: Events,
    stop_event: threading.Event | None,
) -> tuple[RunSummary, int]:
    """Prepare every file, and return the names sorted by what happened, and those left over."""
    total = len(files)
    events(FilesQueued(count=total, preview=True))

    succeeded: list[str] = []
    failed: list[str] = []
    prepared = 0
    for idx, file in enumerate(files, start=1):
        if stop_event and stop_event.is_set():
            break
        events(FileStarted(file=file, number=idx, total=total, source_id=source_id_of(file)))
        try:
            _prepare_one(file, service, events)
        except Exception as exc:  # noqa: BLE001  # a page the preparation cannot make skips the file; the batch must go on
            log_failure(_logger, f"preview of {file.name}", exc)
            events(Remark(message=reported_message(exc), file=file, kind=RemarkKind.ERROR))
            failed.append(file.name)
        else:
            succeeded.append(file.name)
        prepared += 1
    return RunSummary(succeeded=tuple(succeeded), failed=tuple(failed)), total - prepared


def _prepare_one(file: Path, service: PreprocessService, events: Events) -> None:
    """Prepare one file's pages and report what each page went through."""
    prepared = service.preprocess_input(file)
    if prepared.reading_hint is not None:
        events(PagesPrepared(file=file, pages=0))
        return
    for out_path, page_steps in zip(prepared.ocr_inputs, prepared.steps_per_page, strict=False):
        events(PagePrepared(file=file, page=out_path.name, steps=tuple(page_steps)))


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
