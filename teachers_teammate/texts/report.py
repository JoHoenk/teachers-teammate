"""What a run says while it works: the banner, the progress lines, the closing block.

A run says *what* happened (an event of :mod:`teachers_teammate.domain.run_events`); the line a
teacher reads is here, so the command line, the window's log and a test word one run the same
way.  The banner is a table of ``label : value`` rows; a progress line under a file starts with
an arrow.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import assert_never

from ..domain.local_models import READER_MODEL_NAME
from ..domain.ocr_engines import engine_info, engine_name
from ..domain.proofreading.review import ReviewCounts
from ..domain.run_events import (
    FileDone,
    FilesQueued,
    FileStarted,
    FirstToken,
    NamesHidden,
    NoSupportedFiles,
    PagePrepared,
    PageRead,
    PagesPrepared,
    PlacingLines,
    PreviewStarted,
    QueueRead,
    QueueReading,
    QueueStarted,
    ReadingDone,
    Remark,
    RemarkKind,
    RunEvent,
    RunFinished,
    RunStarted,
    ServerCheck,
    StepBuilt,
    StepSource,
    StepStarted,
    TextInParts,
    TextLayerUnused,
    Waiting,
)
from ..domain.run_summary import FileStatus, RunSummary
from ..domain.stages import ProgressStage, Stage
from ..messages import Message, MessageKey
from . import run as run_text
from .app import NAME
from .dialogs import cli_error, cli_warning

LINE = "=" * 64
TITLE = NAME
PREVIEW_TITLE = f"{NAME} — Preview (preprocess only)"

# ── The banner ────────────────────────────────────────────────────────────────

CONFIG_FILE = "Config file"
RECOGNITION = "Recognition"
OCR_ENGINE = "OCR engine"
OCR_MODEL = "OCR model"
PREPROCESS = "Preprocess"
LANGUAGE = "Language"
OLLAMA_URL = "Ollama URL"
INPUT = "Input"
OUTPUT = "Output"
RECURSIVE = "Recursive"
DEBUG = "Debug"
CORRECTION = "Correction"
ANONYMIZATION = "Anonymization"
EVALUATION = "Evaluation"
DOCX_OUTPUT = "DOCX output"
DOCX_FORMAT = "DOCX format"
TEXT_FILES = "Text files"
PREVIEW_DIR = "Preview dir"
KEEP_AWAKE = "Keep awake"

DISABLED = "disabled"
RECOGNITION_DISABLED = "disabled (scans are skipped)"
ANONYMIZATION_ENABLED = "enabled (PII removed after text recognition)"
AWAKE_OFF = "off (the computer may go to sleep)"
AWAKE_YES = "yes"
AWAKE_UNAVAILABLE = "no (not available on this computer)"
AWAKE_REFUSED = "no (the system did not allow it)"


def row(label: str, value: object) -> str:
    """Return one ``label : value`` row of the banner."""
    return f"  {label:<14}: {value}"


def reader_engine(engine: str, model: str) -> str:
    """Return the built-in reader as the banner names it: its *engine* name and *model*."""
    return f"{engine} ({model})"


def provider_model(provider: str, model: str) -> str:
    """Return the service and the model a step uses."""
    return f"{provider} / {model}"


def text_files(*, plain: bool, anonymized: bool) -> str:
    """Return which text files a run writes, or that it writes none."""
    names = [name for name, on in (("plain", plain), ("anonymized", anonymized)) if on]
    return ", ".join(names) or DISABLED


def storage_root(path: object, source: str) -> str:
    """Return the line that says where the app keeps its data."""
    return f"Storage root: {path} ({source})"


# ── The progress lines ────────────────────────────────────────────────────────

_STEP = "       → "

OLLAMA_CHECKED = "Checking Ollama connection... OK"
CORRECTION_LLM_BUILT = "Building correction LLM... OK"
EVALUATION_LLM_BUILT = "Building evaluation LLM... OK"
STOPPED_BY_USER = "\nStopped by user."
RESULTS_CACHED = "results cached (no output files)"

CACHED_OCR = f"{_STEP}Using cached OCR output"
PREPROCESSING = f"{_STEP}Preprocessing..."
PREPROCESSING_TEXT_INPUT = f"{_STEP}Preprocessing skipped (text input)"
PREPROCESSING_NO_STEPS = f"{_STEP}Preprocessing applied no steps"
PREPROCESSING_SKIPPED_TEXT = f"{_STEP}skipped preprocessing (text input)"
RUNNING_OCR = f"{_STEP}Running OCR..."
PLACING_LINES = f"{_STEP}Finding the lines on the scan for the Check tab..."
USED_TRANSCRIPTION = f"{_STEP}Your transcription used (pages not read again)"
USED_PDF_TEXT = f"{_STEP}Embedded PDF text used (OCR skipped)"
USED_TEXT_INPUT = f"{_STEP}Text input loaded (OCR skipped)"
KEPT_PROOFREADING = f"{_STEP}Proofreading kept: you worked on it (made with other settings)"
CACHED_CORRECTION = f"{_STEP}Using cached correction output"
RUNNING_CORRECTION = f"{_STEP}Running correction..."
CACHED_EVALUATION = f"{_STEP}Using cached evaluation output"
RUNNING_EVALUATION = f"{_STEP}Running evaluation..."


def no_supported_files(supported: str) -> str:
    """Return the line for an input with no file of a type the app reads."""
    return f"No supported files found ({supported}). Nothing to do."


def files_to_process(count: int) -> str:
    """Return the line that opens a run: how many files it works on."""
    return f"Found {count} file(s) to process.\n"


def files_to_preprocess(count: int) -> str:
    """Return the line that opens a preview run: how many files it prepares."""
    return f"Found {count} file(s) to preprocess.\n"


def reading_the_queue(count: int) -> str:
    """Return the line that opens the reading pass: the queue is read before it is proofread."""
    return f"Reading {count} document(s) first, to find the text they share.\n"


def task_text_found(documents: int, total: int, worksheets: int) -> str:
    """Return the line for the printed text a run left alone, and how many worksheets it saw.

    *documents* is how many documents have task text, *total* how many the run works on, and
    *worksheets* how many worksheets the detection told apart.
    """
    sheet = "worksheet" if worksheets == 1 else "worksheets"
    return (
        f"Task text found in {documents} of {total} documents ({worksheets} {sheet}) "
        "— not proofread."
    )


def processing(index: int, total: int, name: str) -> str:
    """Return the line that opens the work on one file."""
    return f"[{index}/{total}] Processing: {name}"


def stopped_with_files_left(count: int) -> str:
    """Return the line for a stop that left *count* files unstarted."""
    return f"\nStopped by user: {count} file(s) not started."


def saved(message: str) -> str:
    """Return the line for a file whose result was saved, with what the run said about it."""
    return f"{_STEP}Saved: {message}"


def step(text: str) -> str:
    """Return *text* as a progress line under a file."""
    return f"{_STEP}{text}"


def file_skipped(reason: str) -> str:
    """Return the line for a file that was skipped, and why."""
    return f"{_STEP}Skipped: {reason}"


def prepared_page(name: str, steps: str) -> str:
    """Return the line for a page image a preview wrote, with the steps that made it."""
    return f"{_STEP}{name}  ({steps})"


def preprocessing_done(steps: str, pages: int) -> str:
    """Return the line for a finished image preparation: its *steps* and the page count."""
    return f"{_STEP}Preprocessing done: {steps} ({pages} page(s))"


def ocr_page(page: int, total: int) -> str:
    """Return the line for the page the reader is on."""
    return f"{_STEP}OCR page {page}/{total}..."


def ocr_done(pages: int) -> str:
    """Return the line for a finished text recognition."""
    return f"{_STEP}OCR done ({pages} page(s))"


def pdf_text_layer_note(note: Message) -> str:
    """Return the line for a PDF whose text layer is not used, and why."""
    return f"{_STEP}PDF {note} — using OCR"


def anonymized_before(stage: str) -> str:
    """Return the line for names replaced before the step *stage*."""
    return f"{_STEP}PII anonymized before {stage}"


def personal_info_removed(count: int) -> str:
    """Return the line for the names and other personal data that were replaced."""
    return f"{_STEP}Personal info removed ({count} items)"


def proofreading_in_parts(name: str, parts: int) -> str:
    """Return the line for a text that is proofread in several pieces."""
    return f"{_STEP}Proofreading {name} in {parts} parts..."


def debug_files_kept(folder: object) -> str:
    """Return the line that says where the preprocessing files stay after a debug run."""
    return f"{_STEP}DEBUG: preprocessing files kept in {folder}"


# ── The closing block ─────────────────────────────────────────────────────────

FAILED_FILES = "Failed files:"
SKIPPED_FILES = "Skipped files (see the lines above for why):"
UNFINISHED_FILES = "Unfinished files (stopped by user; what was done is kept):"


def done(
    *, succeeded: int, failed: int, skipped: int = 0, stopped: int = 0, not_started: int = 0
) -> str:
    """Return the count line that closes a run; a count of nothing is left out where it can be."""
    counts = [f"{succeeded} succeeded", f"{failed} failed"]
    if skipped:
        counts.append(f"{skipped} skipped")
    if stopped:
        counts.append(f"{stopped} stopped")
    if not_started:
        counts.append(f"{not_started} not started")
    return f"Done: {', '.join(counts)}."


def file_item(name: str) -> str:
    """Return one file of a list in the closing block."""
    return f"  - {name}"


def review_line(counts: ReviewCounts) -> str:
    """Return ``"7 changes, 2 unclear"`` for *counts*, empty when there is nothing to count."""
    if not counts.listed and not counts.unclear:
        minor = counts.minor
        return f"{minor} minor {'correction' if minor == 1 else 'corrections'}" if minor else ""
    parts = [f"{counts.listed} {'change' if counts.listed == 1 else 'changes'}"]
    if counts.unclear:
        parts.append(f"{counts.unclear} unclear")
    return ", ".join(parts)


def preview_done(prepared: int, failed: int) -> str:
    """Return the count line that closes a preview run."""
    return f"Done: {prepared} preprocessed, {failed} failed."


def images_saved(folder: object) -> str:
    """Return the line that says where a preview run put its images."""
    return f"Images saved to: {folder}"


# ── What a run says, event by event ───────────────────────────────────────────


@dataclass(frozen=True)
class Line:
    """One line a run's event words, and where it goes: on stdout, or on stderr as a warning."""

    level: RemarkKind
    text: str


#: One line for a step that begins, by what begins it and where its text comes from.
_STEP_STARTED: dict[tuple[str, StepSource], str] = {
    (ProgressStage.PREPROCESSING, StepSource.RUN): PREPROCESSING,
    (ProgressStage.OCR, StepSource.RUN): RUNNING_OCR,
    (ProgressStage.OCR, StepSource.STORED): CACHED_OCR,
    (ProgressStage.OCR, StepSource.TEACHER): USED_TRANSCRIPTION,
    (ProgressStage.OCR, StepSource.PDF_TEXT): USED_PDF_TEXT,
    (ProgressStage.OCR, StepSource.TEXT_FILE): USED_TEXT_INPUT,
    (Stage.CORRECTION, StepSource.RUN): RUNNING_CORRECTION,
    (Stage.CORRECTION, StepSource.STORED): CACHED_CORRECTION,
    (Stage.CORRECTION, StepSource.KEPT): KEPT_PROOFREADING,
    (Stage.EVALUATION, StepSource.RUN): RUNNING_EVALUATION,
    (Stage.EVALUATION, StepSource.STORED): CACHED_EVALUATION,
}

#: One line for a model step that is ready, by the step.
_STEP_BUILT: dict[str, str] = {
    Stage.CORRECTION: CORRECTION_LLM_BUILT,
    Stage.EVALUATION: EVALUATION_LLM_BUILT,
}


#: The events about the run as a whole.
_OfTheRun = (
    RunStarted
    | ServerCheck
    | StepBuilt
    | FilesQueued
    | NoSupportedFiles
    | QueueStarted
    | Remark
    | QueueRead
    | PreviewStarted
    | RunFinished
)

#: The events about one file that word a line.
_OfAFile = (
    PagePrepared
    | FileStarted
    | StepStarted
    | PagesPrepared
    | TextLayerUnused
    | PlacingLines
    | PageRead
    | TextInParts
    | NamesHidden
    | ReadingDone
    | FileDone
)


def lines(event: RunEvent) -> tuple[Line, ...]:
    """Return what *event* says, as the lines a teacher reads, in the order they are said."""
    match event:
        case QueueReading() | Waiting() | FirstToken():
            return ()  # shown by a window's progress, worded in no line
        case (
            RunStarted()
            | ServerCheck()
            | StepBuilt()
            | FilesQueued()
            | NoSupportedFiles()
            | QueueStarted()
            | Remark()
            | QueueRead()
            | PreviewStarted()
            | RunFinished()
        ):
            return _of_the_run(event)
        case (
            PagePrepared()
            | FileStarted()
            | StepStarted()
            | PagesPrepared()
            | TextLayerUnused()
            | PlacingLines()
            | PageRead()
            | TextInParts()
            | NamesHidden()
            | ReadingDone()
            | FileDone()
        ):
            return _of_a_file(event)
        case _:
            assert_never(event)


def _of_the_run(event: _OfTheRun) -> tuple[Line, ...]:  # noqa: PLR0911  # one branch per event
    """Return the lines of an event about the run as a whole."""
    match event:
        case RunStarted():
            return _run_started(event)
        case ServerCheck():
            return (*map(_finding, event.findings), _status(OLLAMA_CHECKED))
        case StepBuilt():
            return _a_line(_STEP_BUILT.get(str(event.step)))
        case FilesQueued():
            return (
                _status(
                    files_to_preprocess(event.count)
                    if event.preview
                    else files_to_process(event.count)
                ),
            )
        case NoSupportedFiles():
            supported = ", ".join(s.lstrip(".").upper() for s in sorted(event.suffixes))
            return (_status(no_supported_files(supported)),)
        case QueueStarted():
            return (_status(reading_the_queue(event.files)),)
        case Remark():
            return _remark(event)
        case QueueRead():
            return (_status(task_text_found(event.documents, event.files, event.worksheets)),)
        case PreviewStarted():
            return _preview_started(event)
        case RunFinished():
            return _run_finished(event)
        case _:
            assert_never(event)


def _of_a_file(event: _OfAFile) -> tuple[Line, ...]:  # noqa: PLR0911  # one branch per event
    """Return the lines of an event about one file."""
    match event:
        case PagePrepared():
            return (_status(prepared_page(event.page, ", ".join(event.steps))),)
        case FileStarted():
            return (_status(processing(event.number, event.total, event.file.name)),)
        case StepStarted():
            return _a_line(_STEP_STARTED.get((str(event.step), event.source)))
        case PagesPrepared():
            return _pages_prepared(event)
        case TextLayerUnused():
            return (_status(pdf_text_layer_note(event.note)),)
        case PlacingLines():
            return (_status(PLACING_LINES),)
        case PageRead():
            return (_status(ocr_page(event.page, event.total)),) if event.total > 1 else ()
        case TextInParts():
            name = "" if event.file is None else event.file.name
            return (_status(proofreading_in_parts(name, event.parts)),)
        case NamesHidden():
            return _names_hidden(event)
        case ReadingDone():
            return (_status(ocr_done(event.pages)),) if event.pages else ()
        case FileDone():
            return _file_done(event)
        case _:
            assert_never(event)


def _finding(finding: Message) -> Line:
    """Return the line of one finding of the server check: a note, or else a warning."""
    if finding.key is MessageKey.MODEL_NOT_LOADED:
        return _status(str(finding))
    return _warning(str(finding))


def _status(text: str) -> Line:
    """Return *text* as a line of progress."""
    return Line(RemarkKind.STATUS, text)


def _warning(text: str) -> Line:
    """Return *text* as a warning line: what the command line and the log both mark as one."""
    return Line(RemarkKind.WARNING, cli_warning(text))


def _error(text: str) -> Line:
    """Return *text* as the line of a failure."""
    return Line(RemarkKind.ERROR, cli_error(text))


def _a_line(text: str | None) -> tuple[Line, ...]:
    """Return *text* as the one line of progress, or nothing when the event words none."""
    return () if text is None else (_status(text),)


def _run_started(event: RunStarted) -> tuple[Line, ...]:
    """Return the block a run starts with: where it keeps its data, and with which settings."""
    cfg = event.settings
    said: list[Line] = []
    if event.storage is not None:
        said.append(_status(storage_root(event.storage.path, event.storage.source)))
    said += [_status(LINE), _status(TITLE), _status(LINE)]
    if event.config_file is not None:
        said.append(_status(row(CONFIG_FILE, event.config_file)))
    if not cfg.recognition:
        said.append(_status(row(RECOGNITION, RECOGNITION_DISABLED)))
    else:
        info = engine_info(cfg.engine)
        if info is not None and info.own_models:
            engine = reader_engine(engine_name(cfg.engine), READER_MODEL_NAME)
            said.append(_status(row(OCR_ENGINE, engine)))
        else:
            said.append(_status(row(OCR_ENGINE, cfg.engine)))
        if info is not None and info.reads_with_model:
            said.append(_status(row(OCR_MODEL, cfg.model)))
    said.append(_status(row(PREPROCESS, cfg.preprocess)))
    said.append(_status(row(LANGUAGE, cfg.language)))
    if cfg.ollama_url is not None:
        said.append(_status(row(OLLAMA_URL, cfg.ollama_url)))
    said.append(_status(row(INPUT, cfg.input_dir)))
    said.append(_status(row(OUTPUT, cfg.output_dir)))
    said.append(_status(row(RECURSIVE, cfg.recursive)))
    said.append(_status(row(DEBUG, cfg.debug)))
    said.append(_status(row(CORRECTION, _provider_model(cfg.correction))))
    if cfg.anonymization:
        said.append(_status(row(ANONYMIZATION, ANONYMIZATION_ENABLED)))
    said.append(_status(row(EVALUATION, _provider_model(cfg.evaluation))))
    if cfg.docx_format is None:
        said.append(_status(row(DOCX_OUTPUT, DISABLED)))
    else:
        said.append(_status(row(DOCX_FORMAT, cfg.docx_format)))
    plain, anonymized = cfg.text_files
    said.append(_status(row(TEXT_FILES, text_files(plain=plain, anonymized=anonymized))))
    said.extend(_keep_awake(event))
    return tuple(said)


def _provider_model(step: tuple[str, str] | None) -> str:
    """Return the service and model a step uses, or that the step is off."""
    return DISABLED if step is None else provider_model(*step)


def _keep_awake(event: RunStarted) -> tuple[Line, ...]:
    """Return how the banner closes: whether the computer is kept awake, and a battery warning."""
    awake = event.keep_awake
    said: list[Line] = []
    if awake is not None:
        if not awake.enabled:
            value = AWAKE_OFF
        elif awake.held:
            value = AWAKE_YES
        elif not awake.available:
            value = AWAKE_UNAVAILABLE
        else:
            value = AWAKE_REFUSED
        said.append(_status(row(KEEP_AWAKE, value)))
    said.append(_status(LINE))
    if awake is not None and awake.enabled and awake.on_battery:
        said.append(_warning(run_text.BATTERY_WARNING))
    return tuple(said)


def _preview_started(event: PreviewStarted) -> tuple[Line, ...]:
    """Return the block a preview run starts with: what it prepares and where it writes."""
    cfg = event.settings
    return (
        _status(LINE),
        _status(PREVIEW_TITLE),
        _status(LINE),
        _status(row(PREPROCESS, cfg.preprocess)),
        _status(row(INPUT, cfg.input_dir)),
        _status(row(PREVIEW_DIR, event.preview_dir.resolve())),
        _status(LINE),
    )


def _remark(event: Remark) -> tuple[Line, ...]:
    """Return the line of something the run says besides a step, with the file it is about."""
    text = str(event.message)
    if event.file is not None:
        text = f"{event.file.name}: {text}"
    match event.kind:
        case RemarkKind.STATUS:
            return (_status(text),)
        case RemarkKind.ERROR:
            return (_error(text),)
    return (_warning(text),)


def _pages_prepared(event: PagesPrepared) -> tuple[Line, ...]:
    """Return what the automatic preparation did with the pages of a file."""
    if not event.pages:
        return (_status(PREPROCESSING_TEXT_INPUT),)
    if not event.steps:
        return (_status(PREPROCESSING_NO_STEPS),)
    applied = ", ".join(dict.fromkeys(event.steps))
    return (_status(preprocessing_done(applied, event.pages)),)


def _names_hidden(event: NamesHidden) -> tuple[Line, ...]:
    """Return what hiding personal data says: before a step, or how much was replaced."""
    if event.before_model:
        return (_status(anonymized_before(str(event.step))),)
    return (_status(personal_info_removed(event.hidden)),)


def _file_done(event: FileDone) -> tuple[Line, ...]:
    """Return what became of one file: what was written for it, or why it was left out."""
    outcome = event.outcome
    if outcome.status is FileStatus.SKIPPED:
        return () if outcome.error is None else (_status(file_skipped(str(outcome.error))),)
    if outcome.status is not FileStatus.SAVED:
        return ()
    said = [_status(saved(", ".join(event.saved) or RESULTS_CACHED))]
    review = review_line(event.review)
    if review:
        said.append(_status(step(review)))
    return tuple(said)


def _run_finished(event: RunFinished) -> tuple[Line, ...]:
    """Return the closing block of a run: the counts, then the files that need attention.

    A run that did not start, or had no file, closes without one: it has said why.
    """
    summary = event.summary
    if summary.error is not None or (summary == RunSummary() and not event.files_left):
        return ()
    said: list[Line] = []
    if event.files_left:
        preview = event.preview_dir is not None
        stopped = STOPPED_BY_USER if preview else stopped_with_files_left(event.files_left)
        said.append(_status(stopped))
    if event.debug_folder is not None:
        said.append(_status(debug_files_kept(event.debug_folder)))
    said += [_status(""), _status(LINE)]
    if event.preview_dir is not None:
        said.append(_status(preview_done(len(summary.succeeded), len(summary.failed))))
        said.append(_status(images_saved(event.preview_dir.resolve())))
        said.extend(_file_list(FAILED_FILES, summary.failed))
        said.append(_status(LINE))
        return tuple(said)
    said.append(
        _status(
            done(
                succeeded=len(summary.succeeded),
                failed=len(summary.failed),
                skipped=len(summary.skipped),
                stopped=len(summary.stopped),
                not_started=len(summary.not_started),
            )
        )
    )
    said.extend(_file_list(FAILED_FILES, summary.failed))
    said.extend(_file_list(SKIPPED_FILES, summary.skipped))
    said.extend(_file_list(UNFINISHED_FILES, (*summary.stopped, *summary.not_started)))
    said.append(_status(LINE))
    return tuple(said)


def _file_list(heading: str, names: tuple[str, ...]) -> tuple[Line, ...]:
    """Return *heading* and one line for each of *names*, or nothing when there is none."""
    if not names:
        return ()
    return (_status(heading), *[_status(file_item(name)) for name in names])
