"""The Check tab: its views, its side panel, its banners, and the page it shows.

Everything the tab says about one document is here — the tooltips of the two editable views, the
⋯ button, the side panel's list and filters, the header's banners, the prepared page's caption
and the switch that marks a document as checked.
"""

from __future__ import annotations

from collections.abc import Sequence

from ..domain.ollama_discovery import WaitDetail, WaitKind

MORE = "\u22ef"
"""The label of the ⋯ button: everything else that can be done with this document."""

MORE_TIP = "More for this document"

SOURCE_CLOSE = "Close"

FORMAT_BOLD = "Bold"
FORMAT_ITALIC = "Italic"
FORMAT_UNDERLINE = "Underline"
FORMAT_STRIKE = "Crossed out"
FORMAT_INSERT = "Inserted above the line"
"""The formatting an editable view offers in its context menu, with the key that applies it."""

READ_TIP = (
    "The text as it was read. Fix a reading mistake here; the corrections of this "
    "document are removed when you do."
)
"""Says what typing into *What was read* costs, next to the banner that says it again."""

SENT_CAPTION = "As it was sent"
WILL_BE_SENT_CAPTION = "As it will be sent"
"""What the line above *What was read* says while names are hidden: the box holds the string a
request is made from, not a re-masked copy of the transcription."""

NAMES_SENT_AS_WRITTEN = "Names are sent as written"
"""The box holds the transcription because nothing is hidden in what goes out."""

NAMES_HIDDEN_HERE_CAPTION = "Names are hidden here only: a run sends them as written"
"""The teacher hides names on this screen while the run does not: the box says so."""

NAMES_SENT_HIDDEN_HERE_CAPTION = "Names are hidden here only: they were sent as written"
"""The same for a proofreading that is already made."""

NAMES_SHOWN_CAPTION = "Names are shown here: hiding is off"
"""Hiding is off, so the box holds the transcription with the names in it."""

NAMES_NOT_HIDDEN_CAPTION = (
    "Names are not hidden: the Privacy add-on or its model for this language is missing"
)
"""Hiding is asked for but impossible, so what goes out would carry the names."""

CROSSED_OUT_NOT_SENT = "Words crossed out are not sent"
"""Said under the caption when the text holds words the student crossed out: they stay here."""

HIDE_THIS = "Hide this"
"""The menu entry of a selected word of *What was read*: hide it in every later send."""

KEEP_THIS = "Don't hide this"
"""The menu entry of a placeholder: send its name as written from now on."""

HIDE_THIS_TIP = "Hide exactly these words, whole, in the texts of later runs too."
KEEP_THIS_TIP = "Leave this name as it is in the texts of later runs too."

NEXT_PROOFREADING_ONLY = "It applies to the next proofreading."


def hiding_from_now_on(literal: str) -> str:
    """Return what the status bar says after *Hide this* was chosen for *literal*."""
    return f"From now on '{literal}' is hidden."


def keeping_from_now_on(literal: str) -> str:
    """Return what the status bar says after *Don't hide this* was chosen for *literal*."""
    return f"From now on '{literal}' is sent as written."


SCAN_PREPARED = "Prepared"
SCAN_PREPARED_TIP = "Show the pages as they were fixed for reading"
SCAN_ORIGINAL = "Original"
SCAN_ORIGINAL_TIP = "Show the pages as scanned, before they were prepared"
SCAN_SHOWING_ORIGINAL = "Showing the original pages"
"""The scan's two-part switch, their tooltips and the caption while *Original* is on."""

SCAN_ZOOM_IN = "+"
SCAN_ZOOM_IN_TIP = "Zoom in (Ctrl + mouse wheel)"
SCAN_ZOOM_OUT = "\u2212"
SCAN_ZOOM_OUT_TIP = "Zoom out (Ctrl + mouse wheel)"
SCAN_FIT_PAGE = "Fit page"
SCAN_FIT_PAGE_TIP = "Show a whole page in the pane"
SCAN_FIT_WIDTH = "Fit width"
SCAN_FIT_WIDTH_TIP = "Make the page as wide as the pane; scroll down to read it"
"""The scan's zoom buttons and their tooltips; the checked one says which fit is on."""

SCAN_MARK_TIP = (
    "The shaded place on the page belongs to the sentence the cursor is in; the stronger the "
    "shade, the harder the line was to read."
)
"""What the scan says about the mark of the sentence under the cursor of the text."""

TEXT_ZOOM_IN = "T+"
TEXT_ZOOM_IN_TIP = "Larger text (Ctrl + mouse wheel)"
TEXT_ZOOM_OUT = "T\u2212"
TEXT_ZOOM_OUT_TIP = "Smaller text (Ctrl + mouse wheel)"
"""The header's buttons that change the size of the texts, and their tooltips."""

TAB_DOCUMENTS = "Documents"
TAB_DOCUMENTS_TIP = "Documents (Ctrl+1)"
TAB_CHECK = "Check"
TAB_CHECK_TIP = "Check (Ctrl+2)"
"""The window's two tabs and the tooltips that name their shortcuts."""


def tab_documents_progress(done: int, total: int) -> str:
    """The Documents tab while a batch runs: how many documents are through."""
    return f"{TAB_DOCUMENTS} \u00b7 {done} of {total}"


def tab_check_named(name: str) -> str:
    """The Check tab with the name of the document it shows."""
    return f"{TAB_CHECK} \u2014 {name}"


def tab_check_tip_named(name: str) -> str:
    """The Check tab's tooltip: the document's full name above the shortcut."""
    return f"{name}\n{TAB_CHECK_TIP}"


NEXT_STEP = "Check the text against the scan and fix reading mistakes, then proofread."
NEXT_STEP_SET_UP = "Set up proofreading…"
NEXT_STEP_SET_UP_TIP = "Choose the AI that proofreads, in Settings"
NEXT_STEP_READ_BADLY = "Read badly? Change how pages are read…"
NEXT_STEP_READ_BADLY_TIP = "Open Settings where the reading of the pages is chosen"
"""The strip above a transcription that has not been proofread: what to do next, and how to
read the pages differently when the reading itself is poor."""

RUN_PROOFREADING = "Proofreading with {model}…"
RUN_PROOFREADING_PLAIN = "Proofreading…"
RUN_PREPARING = "Preparing the pages…"
RUN_READING = "Reading the text…"
RUN_WAITING = "Waiting for its turn in this run…"
RUN_STEP = "Step {number} of {total}: {step}"
RUN_TIME_LEFT_SEPARATOR = " · "
"""The strip in the header while the open document is in a run: what is being done to it."""

RUN_WAITING_FOR_MODEL = "Waiting for Ollama: it is still working with {other}"
RUN_LOADING_MODEL = "Loading {model} into memory…"
RUN_QUEUED_FOR_MODEL = (
    "The first file waits until Ollama has finished with {other} and loaded {model}"
)
"""Why a request to Ollama has no answer yet: another model is generating, this one loads, or
another one is in the way before the run starts."""

PROGRESS_PREPROCESSING = "preprocessing…"
PROGRESS_OCR = "OCR…"
PROGRESS_CORRECTING = "correcting…"
PROGRESS_READING_FIRST = "reading first, to find the task text…"
"""The step named after a file's name in the progress line of a run."""

TAB_CORRECTIONS = "Corrections"
TAB_CONTENT = "Content"
"""The side panel's two tabs: the list of corrections, and the content review."""

FILTER_NOT_LOOKED_AT = "Not looked at"
FILTER_NOT_LOOKED_AT_TIP = "Narrow the list to the corrections you have not looked at yet"
FILTER_CATEGORY_TIP = "Show the {category} corrections"
FILTER_UNCLEAR = "Unclear"
FILTER_UNCLEAR_TIP = "Show the passages whose meaning is unclear"
FILTER_LEFT_OUT = "Not proofread"
FILTER_LEFT_OUT_TIP = "Show the passages the AI did not proofread"
"""The boxes above the list: what is left, one per category, and the two kinds without one."""

BADGE_UNCLEAR = "unclear"
BADGE_LEFT_OUT = "not proofread"
BADGE_OWN = "your change"
BADGE_TAKEN_OUT = "taken out"
"""The badge of an item the list has no category for: what kind of thing it is."""

# ── The legend of the marks ──────────────────────────────────────────────

LEGEND_TIP = "What the marks mean"
"""The info button beside *Next*: its accessible name, and what its legend is."""

LEGEND_CORRECTION = "Correction by the AI"
LEGEND_OWN = "Your change"
LEGEND_UNCLEAR = "Unclear or not proofread: read it yourself"
LEGEND_TAKEN_OUT = "Taken out: the student's words are back"
LEGEND_PALER = "Paler: a spelling or punctuation change"
LEGEND_UNDERLINE = (
    "Underlined solid for a change, dotted for something unclear or not proofread, dashed for "
    "what you took out"
)
LEGEND_STRIKES = "With corrections"
LEGEND_STRIKE_MODEL = "removed by the AI"
LEGEND_STRIKE_STUDENT = "crossed out by the student"
LEGEND_LIST = "In the list: \u2022 and bold, not looked at yet; grey, looked at"
"""The legend of the tab's marks, one line per colour and per mark of the text and the list."""


def filter_label(label: str, count: int) -> str:
    """Return a filter chip's text with its count, e.g. ``"Grammar 4"``."""
    return f"{label} {count}"


# ── The strip of a document's page: queue buttons and Copy ────────────────

PREVIOUS_DOCUMENT = "Previous document in the queue"
NEXT_DOCUMENT = "Next document in the queue"
PREVIOUS_ARROW = "\u25c0"
NEXT_ARROW = "\u25b6"
COPY = "Copy"
COPY_TOOLTIP = "Copy the text of this document, or save it as a text file"
COPIED = "Copied"
COPY_RAW = "Copy what was read"
COPY_RAW_ANONYMIZED = "Copy what was read, names hidden"
COPY_CORRECTED = "Copy corrected text"
COPY_CORRECTED_ANONYMIZED = "Copy corrected text, names hidden"
SAVE_RAW = "Save what was read as text file\u2026"
SAVE_ANONYMIZED = "Save it with names hidden\u2026"


def run_proofreading(model: str) -> str:
    """Return the run strip's line for proofreading with *model*."""
    return RUN_PROOFREADING.format(model=model)


def run_step(number: int, total: int, step: str) -> str:
    """Return the run strip's line for *step*, the *number*-th of the document's *total*."""
    return RUN_STEP.format(number=number, total=total, step=step)


def run_waiting_for_model(other: str) -> str:
    """Return why a request waits: Ollama still works with the model *other*."""
    return RUN_WAITING_FOR_MODEL.format(other=other)


def run_loading_model(model: str) -> str:
    """Return why a request waits: *model* is loaded into memory."""
    return RUN_LOADING_MODEL.format(model=model)


def run_queued_for_model(other: str, model: str) -> str:
    """Return why the first file waits: Ollama finishes with *other*, then loads *model*."""
    return RUN_QUEUED_FOR_MODEL.format(other=other, model=model)


def filter_category_tip(category: str) -> str:
    """Return the tooltip of the filter chip of the correction *category*."""
    return FILTER_CATEGORY_TIP.format(category=category)


def wait_detail_text(detail: WaitDetail) -> str:
    """Return what to say about a request to Ollama that has no answer yet."""
    if detail.kind is WaitKind.BUSY:
        return run_waiting_for_model(detail.other)
    if detail.kind is WaitKind.LOADING:
        return run_loading_model(detail.model)
    if detail.kind is WaitKind.QUEUED:
        return run_queued_for_model(detail.other, detail.model)
    return ""


# ── printed text ──────────────────────────────────────────────────────────────

TASK_TEXT_NOT_PROOFREAD = "Task text — not proofread"
"""What the strip above a text that leaves printed text alone begins with."""
PROOFREAD_TASK_TEXT_AGAIN = "Proofread this after all"
"""The strip's button on a document that leaves printed text alone."""
TASK_TEXT_PROOFREAD = "Task text — proofread in this document."
"""The strip above a text whose printed text the teacher chose to proofread after all."""
LEAVE_TASK_TEXT_ALONE = "Leave it alone again"
"""That strip's button: the printed text is left alone again."""


def task_text_notice(count: int) -> str:
    """Return the line above a text that leaves *count* passages of printed text alone."""
    if count < 1:
        return ""
    passages = "passage" if count == 1 else "passages"
    return f"{TASK_TEXT_NOT_PROOFREAD} ({count} {passages}, grey)."


# ── The page as it was prepared ──

#: What each step of the automatic preparation did, as the preview caption says it.  A step
#: that is not listed (the gray conversion) is not worth a word.
STEP_LABELS = {
    "page": "page cut out",
    "flatten": "page flattened",
    "turn": "page turned",
    "size": "scaled down",
    "light": "shadows evened out",
    "deskew": "tilt corrected",
    "turned by tag": "turned by the photo's rotation tag",
}


def preparation_changed_pages(steps: Sequence[str]) -> bool:
    """Return whether a step that is worth a word acted, so the original differs from the page."""
    return any(name in STEP_LABELS for name in steps)


def prepared_caption(steps: Sequence[str]) -> str:
    """Return the preview caption for the steps that acted on the page.

    "Fixed for reading: page turned, shadows evened out"; "As scanned — no fixes needed" when
    no step that is worth a word acted.  Under "Original page" the only step there can be is the
    rotation tag: "Original page (rotation tag applied)".  The steps' own reasons ("tilt 1.4°")
    go to the debug log only.
    """
    if list(steps) == ["turned by tag"]:
        return "Original page (rotation tag applied)"
    words = [STEP_LABELS[name] for name in steps if name in STEP_LABELS]
    if not words:
        return "As scanned — no fixes needed"
    return f"Fixed for reading: {', '.join(words)}"


# ── The Check tab's side panel ────────────────────────────────────────────────

TAKE_OUT = "Take out"
TAKE_OUT_TOOLTIP = "Put the student's words back and take this correction out of the text"
PUT_BACK = "Put back"
PUT_BACK_TOOLTIP = "Put this correction back into the text"
USE_SUGGESTION = "Use suggestion"
USE_SUGGESTION_TOOLTIP = "Write the suggested wording into the text"
REPLACE_WITH = "Replace with"
REPLACE_TOOLTIP = "Write other words in place of these"
REPLACE_OK = "OK"
TAKE_OUT_ALL = "Take out all"
TAKE_OUT_ALL_TOOLTIP = "Put the student's words back for every one of these corrections"
NEXT = "Next \u203a"
NEXT_TOOLTIP = "The next correction you have not looked at"
ALL_LOOKED_AT = "All looked at"

OPTIONAL_CHANGE = "optional"
AI_NOT_SURE = "AI not sure"
NO_EXPLANATION_MADE = "No explanation given."
TAKEN_OUT = "taken out"
SHOW_NAMES_TO_CHANGE = "Show the names to change the text"
COULD_NOT_MARK = "The corrections could not be marked in this text."
NO_ITEMS = "Nothing to correct in this text."


def take_out_all_label(count: int) -> str:
    """Return the button that takes out every spelling and punctuation change, e.g. ``"Take out all 9"``."""
    return f"{TAKE_OUT_ALL} {count}"


def take_out_all_tooltip(count: int) -> str:
    """Return what the *Take out all* button does, naming how many changes it takes out."""
    noun = "correction" if count == 1 else "corrections"
    return f"{TAKE_OUT_ALL_TOOLTIP}: {count} spelling and punctuation {noun}"


def item_counts(corrections: int, unclear: int, left_out: int = 0) -> str:
    """Return the footer of the list: corrections, unclear passages and passages not proofread."""
    parts: list[str] = []
    if corrections:
        parts.append(
            f"{corrections} correction" if corrections == 1 else f"{corrections} corrections"
        )
    if unclear:
        parts.append(f"{unclear} unclear")
    if left_out:
        parts.append(f"{left_out} not proofread")
    return " · ".join(parts)


def looked_at_progress_text(looked_at: int, countable: int) -> str:
    """Return how far the teacher has read the list, e.g. ``"8 of 12 looked at"``."""
    if not countable:
        return ""
    return f"{looked_at} of {countable} looked at"


# ── The Check tab's header and banners ────────────────────────────────────────

VIEW_READ = "What was read"
VIEW_MARKED = "With corrections"
VIEW_FINAL = "Final text"

READING_FIX_WARNING = (
    "Changing what was read can remove the corrections of this document and your changes to them."
)
READING_FIX_FELL_BACK = (
    "The proofreading is gone: the change was in or next to a correction. Proofread this "
    "document again; a new proofreading starts without your changes."
)
READING_FIX_NOT_CARRIED = (
    "The proofreading is gone: it could not be kept over this change. Proofread this document "
    "again; a new proofreading starts without your changes."
)
EDIT_ANYWAY = "Edit anyway"
SHOW_NAMES = "Show names"
SHOW_SCAN = "Show scan"
PROOFREAD_THIS_DOCUMENT = "Proofread this document"
PROOFREAD_AGAIN = "Proofread again"
SHOW_MARKDOWN_SOURCE = "Show Markdown source"
SOURCE_DIALOG_TITLE = "The stored text of this document"
WAITING_FOR_RUN = "Waiting for this run"
BEING_PROOFREAD = "Being proofread — you can edit it when it is done"


# ── Checked ───────────────────────────────────────────────────────────────────

MARK_AS_CHECKED = "Mark as checked"
CHECKED_BUTTON = "\u2713 Checked"
TEXT_CHECKED_BUTTON = "\u2713 Text checked"
CHECKED_TOOLTIP = (
    "Mark this document as checked. With a proofreading it is the corrections that are "
    "checked; without one, the text that was read."
)


#: The header toggle's text, by the ``checked_label`` of the document's work.
_CHECKED_BUTTONS = {"checked": CHECKED_BUTTON, "text": TEXT_CHECKED_BUTTON}


def checked_button_label(label: str) -> str:
    """Return the header toggle's text for a document whose work says *label*."""
    return _CHECKED_BUTTONS.get(label, MARK_AS_CHECKED)
