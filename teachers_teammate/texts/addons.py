"""What the Add-ons page says: the reading engine, a model file and its download.

The Add-ons page, the download dialog and the readiness line read their wording here: which
reading engine is which, the status lines of a download, and the sentence for one that failed.
"""

from __future__ import annotations

from ..domain.ocr_engines import ENGINE_OLLAMA, ENGINE_PPOCR
from .settings import WHERE_ADDONS

#: The Add-ons page's tabs, in the order it shows them.
TAB_LOCAL_MODELS = "AI models for this computer"
TAB_NAME_DETECTION = "Name detection"

# ── The engines and the built-in reader ──────────────────────────────────────

#: The engine choice, by engine id.
OCR_ENGINE_LABELS = {
    ENGINE_OLLAMA: "Ollama (AI model)",
    ENGINE_PPOCR: "Built-in reader (PP-OCR)",
}
_READER_HINT = (
    "Works on any computer without a server. Best for printed pages; reads handwriting less well."
)
OCR_ENGINE_HINTS = {
    ENGINE_OLLAMA: "Best for handwriting. Fast with a graphics card.",
    ENGINE_PPOCR: _READER_HINT,
}

# ── Model files on disk and a download ────────────────────────────────────────

#: The built-in reader's model files, when they are not the ones this version of the app expects.
READER_MODEL_MISMATCH = "The built-in reader's model files don't match this version of the app."


def reader_model_mismatch(reason: str | None = None) -> str:
    """Return the same sentence, naming *reason* when the reader failed as it loaded."""
    return READER_MODEL_MISMATCH if reason is None else f"{READER_MODEL_MISMATCH} ({reason})"


def models_not_downloaded(repo: str) -> str:
    """Return what a result stored by an earlier version says about the model files of *repo*."""
    return f"The model files of {repo} were not downloaded when this was read."


#: What only a result stored by an earlier version says: the app installs no packages.
ADDONS_UPDATE_NEEDS_INSTALL = "Add-ons are updated only in the installed app"
ADDONS_DISK_FULL = "There is not enough space on the disk."
ADDONS_FILE_IN_USE = "A file in the add-on folder is in use. Close the app and try again."
ADDONS_OFFLINE = "There is no internet connection."
ADDONS_NO_VERSION = (
    "No version of this add-on fits this version of the app. Look for an app update."
)
ADDONS_MERGE_FAILED = (
    "The add-on could not be put in the add-on folder. Check the free space and try again."
)
ADDONS_INSTALL_FAILED = "The installation failed."
ADDONS_DOWNLOAD_FAILED = "The model could not be downloaded."
SPACY_REQUIRED = "Removing personal info needed spaCy, which was not installed."


def spacy_not_loadable(reason: str) -> str:
    """Return what a stored result says about a spaCy that could not be imported."""
    return f"spaCy could not be loaded: {reason}"


def package_not_installed(package: str, *, installed_app: bool) -> str:
    """Return what a stored result says about a provider package that was missing."""
    _ = installed_app  # a stored record carries it
    return f"{package} was not installed."


def app_files_missing(repo: str) -> str:
    """Return what the app says when a model file it carries itself is not there."""
    return f"The app's own model files ({repo}) are missing. Install the app again."


def name_model_missing(model: str) -> str:
    """Return what the app says when a name-detection model it should load is not there."""
    return (
        f"The name-detection model {model} is not on this computer. Download it under "
        f"{WHERE_ADDONS} → Name detection (command line: --download-name-model {model}), "
        "or choose another model."
    )


def download_damaged(name: str) -> str:
    """Return what a download says about a file whose checksum does not match."""
    return (
        f"The download of {name} was damaged on the way (the checksum does not match). "
        "Please try again."
    )


def download_too_large(name: str) -> str:
    """Return what a download says when the answer is bigger than the file it should be."""
    return (
        f"The download of {name} sent more data than the file holds, so it was stopped. "
        "Please try again."
    )


def model_host_unreachable(host: str, error: str) -> str:
    """Return what an unreachable host says, so the network people know what to allow."""
    return (
        f"Could not reach {host}. Check the internet connection, or ask whoever looks after "
        f"the network to allow {host}. ({error})"
    )


def model_folder_not_writable(folder: str, reason: str) -> str:
    """Return what a folder a model cannot be saved in says."""
    return f"The model files cannot be saved in {folder}: {reason}"


def model_archive_damaged(name: str) -> str:
    """Return what an archive that does not hold the model it should says."""
    return (
        f"The download of {name} holds no model the app can read, so it was not unpacked. "
        "Please try again."
    )


def model_pull_failed(reason: str) -> str:
    """Return what a download of a model from the AI server says when it breaks off."""
    return f"Download failed: {reason}"


# ── Online services ───────────────────────────────────────────────────────────


def provider_not_loaded(provider: str) -> str:
    """Return what the app says about a provider whose own library cannot be loaded."""
    return f"Provider '{provider}' could not be loaded. Install the app again."


def unknown_provider_error(provider: str, available: str) -> str:
    """Return what the app says about a provider name no module of the app has."""
    return f"Unknown correction provider '{provider}'. Available: {available}."


# ── The Add-ons page and a download ───────────────────────────────────────────

#: The Add-ons page's one status line, and the controls around it.
ADDONS_INSTALL = "Download Selected"
ADDONS_INSTALLING = "Downloading…"
ADDONS_ABORT = "Abort"
ADDONS_ABORT_TOOLTIP = "Stop the current download after the current chunk."
ADDONS_SHOW_DETAILS = "Show details"
ADDONS_HIDE_DETAILS = "Hide details"
ADDONS_COPY_LOG = "Copy"
ADDONS_COPIED = "Copied."
ADDONS_DETECTING = "Detecting installed models…"
ADDONS_DETECTED = "Detection complete."
ADDONS_DETECT_FAILED = "Detection failed: {reason}"
ADDONS_DETECT_UNEXPECTED = "unexpected result"
ADDONS_STATUS_STEP = "{verb} {item} (step {number} of {total})…"
ADDONS_STATUS_STEP_PERCENT = "{verb} {item} (step {number} of {total}), {percent} %"
ADDONS_STATUS_INSTALLED = "✓ {count} downloaded"
ADDONS_STATUS_FAILED = "✗ {item} failed: {reason}"
ADDONS_ABORTED = "Aborted."
ADDONS_VERB_DOWNLOAD = "Downloading"
ADDONS_ITEM_SPACY_MODEL = "the {language} model"
ADDONS_ITEM_MULTILINGUAL = "multilingual"


def addons_status_step(verb: str, item: str, number: int, total: int) -> str:
    """Return the status line of a running download step: ``"Downloading the German model (step 1 of 2)…"``."""
    return ADDONS_STATUS_STEP.format(verb=verb, item=item, number=number, total=total)


def addons_status_percent(verb: str, item: str, number: int, total: int, percent: int) -> str:
    """Return the status line of a download that has come *percent* of the way."""
    return ADDONS_STATUS_STEP_PERCENT.format(
        verb=verb, item=item, number=number, total=total, percent=percent
    )


def addons_installed(count: int) -> str:
    """Return the status line after a round that installed *count* items."""
    return ADDONS_STATUS_INSTALLED.format(count=count)


def addons_failed(item: str, reason: str) -> str:
    """Return the status line of a step that failed, naming the item and the reason."""
    return ADDONS_STATUS_FAILED.format(item=item, reason=reason)


def addons_detect_failed(reason: str = "") -> str:
    """Return the status line of a detection that could not run."""
    return ADDONS_DETECT_FAILED.format(reason=reason or ADDONS_DETECT_UNEXPECTED)


def addons_spacy_model(language: str) -> str:
    """Return the name of a name-detection model by its language: ``"the German model"``."""
    return ADDONS_ITEM_SPACY_MODEL.format(language=language)


# ── The download dialog ───────────────────────────────────────────────────────

#: The buttons of the download dialog.
BUTTON_CLOSE = "Close"
BUTTON_RETRY = "Retry"
BUTTON_DOWNLOAD = "Download"
BUTTON_INSTALLED = "Installed ✓"
BUTTON_DOWNLOADED = "Downloaded ✓"
BUTTON_DOWNLOADING = "Downloading…"

DOWNLOAD_LOG_PLACEHOLDER = "Download log will appear here…"
SAVED_LOG_PLACEHOLDER = "Download log will appear here…"
DOWNLOAD_CANCELLED = "The download was cancelled."
MODEL_DOWNLOADED_LOG = "\n✓ Model downloaded."

SPACY_DOWNLOAD_TITLE = "Download spaCy Model"
SPACY_DOWNLOAD_INTRO = (
    "Select a name detection model to download. It is used to hide people's names in the "
    "text that was read."
)

#: The field of the name-detection models tab.
NAME_DETECTION_MODELS_GROUP = "Name detection models"


def megabytes(done: int, total: int) -> str:
    """Return a download's progress in megabytes: ``"1.2 / 3.4 MB"``."""
    return f"{done / 1_000_000:.1f} / {total / 1_000_000:.1f} MB"


def size_label(size: int) -> str:
    """Return a model's size the way the Add-ons page writes it: ``"16.3 MB"``."""
    return f"{size / 1_000_000:.1f} MB"


def model_file_label(label: str, size: int) -> str:
    """Return the box label of a model that is downloaded, with the bytes it costs."""
    return f"{label}  ({size_label(size)})"


# ── The lines a download writes to the log ────────────────────────────────────

LOG_SPACY_DONE = "✓ spaCy model downloaded."
LOG_OLLAMA_DONE = "✓ Ollama model pulled."


def log_spacy_start(model: str) -> str:
    """Return the log line for the start of a spaCy *model* download."""
    return f"Downloading spaCy model: {model}"


def log_ollama_start(model: str) -> str:
    """Return the log line for the start of an Ollama *model* pull."""
    return f"Pulling Ollama model: {model}"


# ── The name detection's extra model ─────────────────────────────────────────

INSTALLED_MARK = "✓ Installed"
BUNDLED_MARK = "✓ Included"


def extra_model_language_unknown(document_language: str) -> str:
    """Return the warning for a computer whose language is not known: no extra model is used."""
    return (
        "The language of this computer could not be determined, so no "
        f"extra detection model is used (the model for {document_language} is "
        "enough). Choose a model in the personal-info settings."
    )


def fallback_model_missing(model: str, document_language: str, fallback: str) -> str:
    """Return the warning for a document language whose own model is not downloaded."""
    return (
        f"The name detection model '{model}' for {document_language} is not downloaded, so "
        f"names are hidden with '{fallback}'. Download it under {WHERE_ADDONS} → "
        f"Name detection: the {document_language} model finds more."
    )


def extra_model_missing(
    model: str, system_language: str, primary: str, document_language: str
) -> str:
    """Return the warning for the extra detection *model* that is not downloaded."""
    return (
        f"The extra detection model '{model}' for the language of this "
        f"computer ({system_language}) is not downloaded, so only '{primary}' is "
        f"used. Download it under {WHERE_ADDONS} → Name detection, or with "
        f"`teachers-teammate --download-name-model {model}`, to catch names the "
        f"{document_language} model misses."
    )
