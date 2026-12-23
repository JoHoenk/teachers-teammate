"""What a run says about itself: the notes a teacher sees while it works.

The pipeline reports *what* happened (a file was saved, a run is on battery power); the
sentence is here, so the wording is reviewable in one place.
"""

from __future__ import annotations

from pathlib import Path

from ..domain.pdf_text_layer import TextLayerFault
from ..domain.stages import Stage
from .app import stage_title

#: What the banner and the main window say when a run starts on battery power.
BATTERY_WARNING = "Running on battery: plug in the charger, and keep the lid open."

#: What a run says when a review is asked for without a proofreading, and is left off.
EVALUATION_NEEDS_CORRECTION = "Evaluation requires correction; disabling evaluation."


def scans_skipped_note(count: int) -> str:
    """Return the line for a run with text recognition off that leaves *count* scans out."""
    noun = "scan" if count == 1 else "scans"
    return f"{count} {noun} will be skipped because text recognition is off."


#: What a row says about a file a stop cut short, by the step it did not get to.
_STOPPED: dict[str, str] = {
    Stage.OCR: "Stopped before the text was read.",
    Stage.CORRECTION: "Stopped before proofreading.",
    Stage.EVALUATION: "Stopped before the review.",
}

#: What a row says about a file the stop reached before any step of it ran.
STOPPED_BY_USER = "Stopped by user."

# ── The run's own controls and notes ──────────────────────────────────────────

STOP = "Stop"
STOP_TOOLTIP = "Finish the document being processed, then stop."
STOP_NOW = "Stop now"
STOP_NOW_TOOLTIP = (
    "Stop at once. The document being processed is left unfinished; what is already done "
    "is kept and reused next time."
)
STOPPING = "Stopping…"
#: What the progress line adds once the run was asked to stop.
STOPPING_SUFFIX = " — stopping after this document"

#: What the progress bar says when no run is going, and while one checks its requirements first.
IDLE = "Idle"
CHECKING_REQUIREMENTS = "Checking requirements…"


def starting_selection(count: int) -> str:
    """Return the bar's line once *count* documents are selected: ``"Selected 2 file(s) — …"``."""
    return f"Selected {count} file(s) — Starting…"


def starting_file(label: str) -> str:
    """Return the bar's line while *label* starts: ``"[2/5] a.png — starting…"``."""
    return f"{label} — starting…"


def time_left(left: str) -> str:
    """Return the note the progress bar carries: ``"about 40 min left"``."""
    return f"about {left} left"


def time_left_range(low: str, high: str) -> str:
    """Return the tooltip behind that note: the range the figure comes from."""
    return f"Between {low} and {high} left, at the pace of this run."


#: What the line under the progress bar says about keeping the computer awake.
AWAKE_HELD = "Keeping the computer awake while documents are processed. The screen may turn off."
AWAKE_REFUSED = "This computer did not allow staying awake; it may go to sleep during the run."
AWAKE_UNAVAILABLE = (
    "The app cannot keep this computer awake (the system decides); "
    "check its power settings if a long run must not be interrupted."
)


def stopped_message(stage: str) -> str:
    """Return what a row says for a file a stop cut short at *stage*."""
    return _STOPPED.get(stage, STOPPED_BY_USER)


# ── A file the run cannot use ─────────────────────────────────────────────────


def unsupported_input_suffix(suffix: str, supported: str) -> str:
    """Return what a run says about an input file whose type no provider reads."""
    return f"Unsupported input suffix '{suffix}'. Supported: {supported}"


def input_without_units(name: str) -> str:
    """Return what a run says about an input file that yielded no unit at all."""
    return f"Input '{name}' produced no units."


def input_without_content(name: str) -> str:
    """Return what a run says about an input file that had neither an image nor text."""
    return f"Input '{name}' produced no usable image or text content."


#: What a run says when the built-in reader failed on a page it was given.  What the library
#: answered goes to the log: it names a file and a line of OpenCV, which no teacher can act on.
READER_PAGE_FAILED = "The built-in reader could not process this page."


def image_unreadable(path: Path) -> str:
    """Return what a run says about a page image it could not load."""
    return f"Cannot read image: {path}"


def image_not_encoded(path: Path) -> str:
    """Return what a run says about a page image that could not be encoded."""
    return f"Cannot encode image: {path}"


def image_not_written(path: Path, reason: str) -> str:
    """Return what a run says about a page image that could not be written to disk."""
    return f"Cannot write image: {path}: {reason}"


def preview_needs_images(name: str) -> str:
    """Return what a preview says about a file whose pages are not images."""
    return f"Preview is only available for image-based inputs: '{name}'."


def config_file_missing(path: Path) -> str:
    """Return what a run says about a settings file that is not there."""
    return f"Config file not found: {path}"


def config_file_unreadable(path: Path, reason: str) -> str:
    """Return what a run says about a settings file it cannot read, *reason* saying why."""
    return f"Cannot read the config file: {path} ({reason})"


def config_file_not_utf8(path: Path, position: int) -> str:
    """Return what a run says about a settings file that is not saved as UTF-8."""
    return f"The config file is not saved as UTF-8: {path} (byte {position})"


def storage_root_unresolved(reasons: str) -> str:
    """Return what the app says when it found no folder it may write to, *reasons* one per line."""
    return f"Could not resolve writable storage root:\n{reasons}"


# ── A stage that failed ───────────────────────────────────────────────────────


def input_read_failed(reason: str) -> str:
    """Return what a run says about an input file it could not read from disk."""
    return f"Could not read input file: {reason}"


def preprocessing_failed(reason: str) -> str:
    """Return what a run says about a page it could not prepare."""
    return f"Preprocessing failed: {reason}"


def output_folder_not_created(reason: str) -> str:
    """Return why a run does not start: its output folder cannot be made."""
    return f"The output folder could not be created: {reason}"


def preview_save_failed(reason: str) -> str:
    """Return what a run says about a preview image it could not store."""
    return f"Could not persist preview image: {reason}"


def cache_save_failed(reason: str) -> str:
    """Return what a run says about the text of a file it read but could not keep."""
    return f"Could not persist OCR cache state: {reason}"


#: What a run says about a page the model answered with nothing at all.
EMPTY_OCR_ANSWER = "Empty response from OCR model."


def ocr_failed(page: int | None, reason: str) -> str:
    """Return what a run says about one page, or the one image, the reader could not read."""
    what = "image" if page is None else f"page {page}"
    return f"OCR failed ({what}): {reason}"


def personal_info_setup_failed(reason: str) -> str:
    """Return what a run says about the anonymizer it could not build."""
    return f"Cannot initialise anonymizer: {reason}"


def personal_info_removal_failed(reason: str) -> str:
    """Return what a run says about a file whose personal data could not be hidden."""
    return f"Personal info removal failed: {reason}"


def personal_info_restore_failed(reason: str) -> str:
    """Return what a run says about a file whose personal data could not be put back."""
    return f"PII restore failed: {reason}"


def personal_info_pattern_invalid(tag: str, reason: str) -> str:
    """Return what a run says about a pattern of the personal-info list that does not compile."""
    return f"Personal info pattern '{tag}' is not valid: {reason}"


def reader_not_downloaded() -> str:
    """Return what a result stored by an earlier version says about the built-in reader."""
    return "The built-in reader's model files were not downloaded when this was read."


#: What an answer says when the model's working memory cut it off.
CONTEXT_TRUNCATED = "The text was too long for the model's working memory."


def output_not_saved(reason: str) -> str:
    """Return what a run says about output files it refused to write."""
    return f"Output files not saved: {reason}"


def docx_failed(reason: str) -> str:
    """Return what a run says about a Word document it could not create."""
    return f"DOCX creation failed: {reason}"


def text_files_failed(reason: str, saved: str) -> str:
    """Return what a run says about text files it could not write, naming what was saved."""
    already = f" (already saved: {saved})" if saved else ""
    return f"Text file creation failed: {reason}{already}"


def personal_info_not_removed(reason: str) -> str:
    """Return what a run says when personal information is not removed, and nothing is sent."""
    return f"{reason}; personal info is not removed in this run."


# ── Where the output files go ─────────────────────────────────────────────────


def output_overwrites_input(name: str) -> str:
    """Return what a run says about the text file that would replace its own input document."""
    return f"{name} is the input document and would be overwritten"


def output_read_back_as_input(shown: str) -> str:
    """Return what a run says about an output file the next run would read as an input."""
    return (
        f"{shown} would be read as an input document by the next run; "
        "choose an output folder outside the input folder."
    )


def output_replaces_another(shown: str, owner: str) -> str:
    """Return what a run says about two documents that would write the same output file."""
    return f"{shown} would replace the output of {owner}; rename one of the two documents."


# ── How a finished run is announced ───────────────────────────────────────────

RUN_DONE = "Done \u2713"
RUN_FAILED = "Finished with errors"


def run_failed_count(failed: int) -> str:
    """Return the announcement of a run with *failed* files that failed."""
    return f"{RUN_FAILED} — {failed} failed"


def run_stopped(
    done: int, total: int, *, skipped: int = 0, unfinished: int = 0, not_started: int = 0
) -> str:
    """Return the announcement of a stopped run: how far it got, and what was left."""
    parts = [f"{done} of {total} done"]
    if skipped:
        parts.append(f"{skipped} skipped")
    if unfinished:
        parts.append(f"{unfinished} unfinished")
    if not_started:
        parts.append(f"{not_started} not started")
    return "Stopped — " + ", ".join(parts)


def run_done_tray(done: int, skipped: int = 0) -> str:
    """Return the notification of a run that finished: *done* files, and any skipped."""
    text = f"Done — {done} file(s) processed"
    return f"{text}, {skipped} skipped" if skipped else text


# ── What an input file says about its own text layer, and a cached result ─────

PDF_NO_PAGES = "PDF has no pages"
PDF_TEXT_LAYER_IGNORED = "text layer ignored (mode: never)"
NO_EMBEDDED_TEXT = "no embedded text"

_TEXT_LAYER_FAULTS: dict[str, str] = {
    TextLayerFault.NO_TEXT: NO_EMBEDDED_TEXT,
    TextLayerFault.TOO_LITTLE_TEXT: "too little embedded text",
    TextLayerFault.GARBLED: "embedded text is garbled",
    TextLayerFault.IMAGES: "contains images (scanned or pasted)",
    TextLayerFault.ANNOTATIONS: "contains annotations or form fields",
    TextLayerFault.FREEHAND: "contains hand-drawn strokes",
}


def text_layer_page_note(page: int, reason: str) -> str:
    """Return why the text layer of a PDF is not used: the *page* that ruled it out."""
    return f"page {page}: {_TEXT_LAYER_FAULTS.get(reason, NO_EMBEDDED_TEXT)}"


# ── A file the run leaves out, and one it cannot process ─────────────────────

#: What a file says that was queued and is gone when its turn comes.
FILE_GONE = "The file is no longer there."

#: Why a file is left out when text recognition is switched off.
NEEDS_RECOGNITION = "Needs text recognition, which is switched off."

#: What a file says that ended on an error no step expected; the traceback goes to the log.
UNEXPECTED_ERROR = (
    "An unexpected error occurred; the file was not processed. "
    "The details are in the log file in the app's data folder, under logs."
)


def needs_recognition(name: str = "") -> str:
    """Return why *name* is left out: it needs text recognition, which is switched off."""
    return f"{name}: {NEEDS_RECOGNITION}" if name else NEEDS_RECOGNITION


# ── A run that broke off ──────────────────────────────────────────────────────

#: What the window says when a run stopped on an error no step expected; the log has the rest.
RUN_BROKE_OFF = (
    "The run stopped on an unexpected error. "
    "The details are in the log file in the app's data folder, under logs."
)

#: What a run says when an unmet requirement stopped it before it wrote anything.
RUN_NOT_READY = "The run did not start."


def not_ready(sentence: str, stage: str = "") -> str:
    """Return why a run did not start: its step where one owns the issue, then the check's words.

    *sentence* is what the requirement check says about the issue, so the window, the command
    line and the run's own line word one gap the same way.
    """
    step = f" {stage_title(stage)}:" if stage else ""
    return f"{RUN_NOT_READY}{step} {sentence}"


# ── The work a teacher did on a document ──

# ── The work a teacher did on a document ──────────────────────────────────────


def work_saved_by_newer_version(name: str) -> str:
    """Return why the saved work of *name* is left alone: a newer version of the app wrote it."""
    return f"the work of {name} was saved by a newer version of the app"
