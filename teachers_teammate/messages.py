"""What a failure says below the adapters: the key of a sentence and the data it needs.

A message is not a sentence: the :class:`Message` says *which* sentence and carries the values
it needs, and ``texts`` words it (``texts/messages.py``, one renderer per key).  A failure that
``infrastructure`` raises carries one, so its wording cannot drift from the call site and
nothing compares two failures as text.  A message holds only text, numbers, ``None`` and other
messages, so it can be written as JSON.

``str(message)`` gives the sentence once ``teachers_teammate.texts`` has installed a language.
Until then it gives ``"key: args"``, which keeps a traceback, a log line and a test readable
without the wording.

A failure is logged by :func:`log_failure`, the one place that tells an expected error — one
carrying a message — from a bug.  :func:`log_once` is the same call for an error another catch
point may have written already.

A store keeps a message with :func:`message_record` and reads it back with
:func:`message_from_record`: the key's value becomes part of the file, so it never changes.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
import logging
from pathlib import Path
import traceback
from types import MappingProxyType

_logger = logging.getLogger(__name__)


class MessageKey(StrEnum):
    """The sentence a message stands for.  A value names that sentence, so it never changes."""

    #: A foreign error's own words, unchanged: there is nothing else to say.
    DETAIL = "detail"

    # ── The reading engines, their downloads and the Add-ons page ─────────────────
    PROVIDER_NOT_LOADED = "provider_not_loaded"
    UNKNOWN_PROVIDER_ERROR = "unknown_provider_error"
    DOWNLOAD_CANCELLED = "download_cancelled"
    DOWNLOAD_DAMAGED = "download_damaged"
    DOWNLOAD_TOO_LARGE = "download_too_large"
    MODEL_HOST_UNREACHABLE = "model_host_unreachable"
    MODEL_FOLDER_NOT_WRITABLE = "model_folder_not_writable"
    MODEL_ARCHIVE_DAMAGED = "model_archive_damaged"
    MODELS_NOT_DOWNLOADED = "models_not_downloaded"
    READER_MODEL_MISMATCH = "reader_model_mismatch"
    MODEL_PULL_FAILED = "model_pull_failed"
    READER_PAGE_FAILED = "reader_page_failed"
    READER_NOT_DOWNLOADED = "reader_not_downloaded"
    APP_FILES_MISSING = "app_files_missing"
    NAME_MODEL_MISSING = "name_model_missing"
    # Only a result stored by an earlier version holds these.
    ADDONS_UPDATE_NEEDS_INSTALL = "addons_update_needs_install"
    ADDON_DISK_FULL = "addon_disk_full"
    ADDON_FILE_IN_USE = "addon_file_in_use"
    ADDON_OFFLINE = "addon_offline"
    ADDON_NO_VERSION = "addon_no_version"
    ADDON_MERGE_FAILED = "addon_merge_failed"
    ADDON_INSTALL_FAILED = "addon_install_failed"
    ADDON_DOWNLOAD_FAILED = "addon_download_failed"
    SPACY_REQUIRED = "spacy_required"
    SPACY_NOT_LOADABLE = "spacy_not_loadable"
    PACKAGE_NOT_INSTALLED = "package_not_installed"

    # ── A service's model list ────────────────────────────────────────────────────
    MODEL_LIST_NO_KEY = "model_list_no_key"
    MODEL_LIST_KEY_REFUSED = "model_list_key_refused"
    MODEL_LIST_NO_CONNECTION = "model_list_no_connection"
    MODEL_LIST_UNEXPECTED = "model_list_unexpected"
    MODEL_LIST_EMPTY = "model_list_empty"
    MODEL_LIST_UNREADABLE = "model_list_unreadable"
    MODEL_LIST_ERROR = "model_list_error"

    # ── The saved work ────────────────────────────────────────────────────────────
    WORK_SAVED_BY_NEWER_VERSION = "work_saved_by_newer_version"

    # ── A run that broke off as a whole, or did not start ─────────────────────────
    RUN_BROKE_OFF = "run_broke_off"
    RUN_NOT_READY = "run_not_ready"

    # ── What a run says about a file it cannot use, and why it does not start ──────
    TEXT_IN_INPUT_FOLDER = "text_in_input_folder"
    OUTPUT_FOLDER_NOT_CREATED = "output_folder_not_created"
    FILE_GONE = "file_gone"
    RECOGNITION_OFF = "recognition_off"
    UNEXPECTED_ERROR = "unexpected_error"

    # ── What a run says about a file and what it writes ───────────────────────────
    IMAGE_NOT_ENCODED = "image_not_encoded"
    IMAGE_NOT_WRITTEN = "image_not_written"
    UNSUPPORTED_INPUT_SUFFIX = "unsupported_input_suffix"
    PREVIEW_NEEDS_IMAGES = "preview_needs_images"
    IMAGE_UNREADABLE = "image_unreadable"
    EMPTY_OCR_ANSWER = "empty_ocr_answer"
    CACHE_SAVE_FAILED = "cache_save_failed"
    INPUT_READ_FAILED = "input_read_failed"
    OUTPUT_OVERWRITES_INPUT = "output_overwrites_input"
    OUTPUT_READ_BACK_AS_INPUT = "output_read_back_as_input"
    OUTPUT_REPLACES_ANOTHER = "output_replaces_another"
    PERSONAL_INFO_PATTERN_INVALID = "personal_info_pattern_invalid"
    PERSONAL_INFO_REMOVAL_FAILED = "personal_info_removal_failed"
    PERSONAL_INFO_RESTORE_FAILED = "personal_info_restore_failed"
    PREPROCESSING_FAILED = "preprocessing_failed"
    PREVIEW_SAVE_FAILED = "preview_save_failed"
    PERSONAL_INFO_SETUP_FAILED = "personal_info_setup_failed"
    STORAGE_ROOT_UNRESOLVED = "storage_root_unresolved"
    OCR_FAILED = "ocr_failed"
    INPUT_WITHOUT_CONTENT = "input_without_content"
    INPUT_WITHOUT_UNITS = "input_without_units"
    PDF_NO_PAGES = "pdf_no_pages"
    PDF_TEXT_LAYER_IGNORED = "pdf_text_layer_ignored"
    PDF_TEXT_LAYER_PAGE = "pdf_text_layer_page"

    # ── What a proofreading and a content review say about their answers ──────────
    FRAMING_WARNING = "framing_warning"
    LOST_TEXT_WARNING = "lost_text_warning"
    ADDED_TEXT_WARNING = "added_text_warning"
    UNSTYLED_WARNING = "unstyled_warning"
    EXPLANATIONS_MISSING = "explanations_missing"
    CORRECT_FAILED = "correct_failed"
    UNCLEAR_FAILED = "unclear_failed"
    PROOFREADING_FAILED = "proofreading_failed"
    PROOFREADING_NO_ANSWER = "proofreading_no_answer"
    CHUNK_FAILURE = "chunk_failure"
    CORRECTION_FAILED = "correction_failed"
    LEFT_OUT = "left_out"
    LEFT_OUT_ONE = "left_out_one"
    TOO_LONG_FOR_REVIEW = "too_long_for_review"
    EVALUATION_FAILED = "evaluation_failed"
    REVIEW_UNMATCHED = "review_unmatched"
    PERSONAL_INFO_STILL_HIDDEN = "personal_info_still_hidden"
    CONTEXT_TRUNCATED = "context_truncated"

    # ── What a run says while it works ───────────────────────────────────────────
    EVALUATION_NEEDS_CORRECTION = "evaluation_needs_correction"
    PERSONAL_INFO_NOT_REMOVED = "personal_info_not_removed"
    ANONYMIZER_EXTRA_MODEL_MISSING = "anonymizer_extra_model_missing"
    ANONYMIZER_EXTRA_MODEL_UNKNOWN = "anonymizer_extra_model_unknown"
    ANONYMIZER_FALLBACK_MODEL = "anonymizer_fallback_model"

    # ── What a run says about a stored review and its own output ──────────────────
    REVIEW_DOES_NOT_FIT = "review_does_not_fit"
    OUTPUT_NOT_SAVED = "output_not_saved"
    DOCX_FAILED = "docx_failed"
    TEXT_FILES_FAILED = "text_files_failed"

    # ── A server and the answers it gives ─────────────────────────────────────────
    EMPTY_ANSWER = "empty_answer"
    EMPTY_ANSWER_CUT_OFF = "empty_answer_cut_off"
    ANSWER_ABANDONED = "answer_abandoned"
    CANNOT_CONNECT = "cannot_connect"
    CANNOT_REACH = "cannot_reach"
    CONNECTION_TIMED_OUT = "connection_timed_out"
    CONTACT_FAILED = "contact_failed"
    HTTP_ERROR = "http_error"
    MODEL_NOT_FOUND = "model_not_found"
    NO_FIRST_TOKEN = "no_first_token"
    NO_MODELS_INSTALLED = "no_models_installed"
    UNREACHABLE = "unreachable"

    # ── A server that did not answer a check, as one line ────────────────────────
    CHECK_CANNOT_CONNECT = "check_cannot_connect"
    CHECK_TIMED_OUT = "check_timed_out"
    CHECK_UNEXPECTED = "check_unexpected"
    VISION_NOT_SUPPORTED = "vision_not_supported"
    MODEL_NOT_LOADED = "model_not_loaded"

    # ── Comparing writing models on one text ─────────────────────────────────────
    MODEL_NOT_COMPARED = "model_not_compared"
    PROOFREADING_NOT_COMPARED = "proofreading_not_compared"
    MARKS_NOT_REPLACED = "marks_not_replaced"

    # ── The speed test ───────────────────────────────────────────────────────────
    SPEED_NO_TOKEN_COUNTS_PAGE = "speed_no_token_counts_page"
    SPEED_NO_TOKEN_COUNTS_PARAGRAPH = "speed_no_token_counts_paragraph"

    # ── The settings file and the command line ────────────────────────────────────
    CONFIG_FILE_MISSING = "config_file_missing"
    CONFIG_FILE_UNREADABLE = "config_file_unreadable"
    CONFIG_FILE_NOT_UTF8 = "config_file_not_utf8"

    # ── The files of the config root and the keychain ────────────────────────────
    CONFIG_FILE_NOT_WRITTEN = "config_file_not_written"
    KEYCHAIN_REFUSED = "keychain_refused"


@dataclass(frozen=True)
class Message:
    """One sentence a teacher can read, as its key and the values it needs."""

    key: MessageKey
    args: Mapping[str, Arg] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Refuse a value that could neither be stored nor rendered, and freeze a copy."""
        for name, value in self.args.items():
            if not _storable(value):
                raise TypeError(f"{self.key}: {name} holds a {type(value).__name__}")
        object.__setattr__(self, "args", MappingProxyType(dict(self.args)))

    def __hash__(self) -> int:
        """Return a hash of the key and the data, so a message can sit in a set."""
        return hash((self.key, tuple(self.args.items())))

    def __str__(self) -> str:
        """Return the sentence, or its plain form while no language is installed."""
        render = _Words.render
        return plain_text(self) if render is None else render(self)


#: What one message carries: a value JSON holds, a nested message, or a tuple of messages.
Arg = str | int | float | None | Message | tuple[Message, ...]

#: What separates the messages of one line, in the order they were produced.
SEPARATOR = " "


class _Words:
    """The one that words a message; empty until ``texts`` installs a language."""

    render: Callable[[Message], str] | None = None


def set_renderer(render: Callable[[Message], str] | None) -> None:
    """Install *render* as the worder of every message, or ``None`` to drop it."""
    _Words.render = render


def plain_text(message: Message, *, own_words: bool = True) -> str:
    """Return *message* as ``"key: args"``: for the log, and for a message with no wording.

    A ``detail`` holds a foreign error's own words, which can quote a document.  The log passes
    ``own_words=False`` and gets the bare key for it.
    """
    if message.key is MessageKey.DETAIL and not own_words:
        return str(message.key)
    if not message.args:
        return str(message.key)
    values = ", ".join(
        f"{name}={_plain_value(value, own_words)}" for name, value in message.args.items()
    )
    return f"{message.key}: {values}"


def message_of(error: BaseException) -> Message:
    """Return the message *error* was raised with, or the own words of a foreign error."""
    if error.args and isinstance(error.args[0], Message):
        return error.args[0]
    return detail(str(error))


def reported_message(error: BaseException) -> Message:
    """Return the message a run reports for *error*: its own, or the one for a foreign error.

    A foreign error's own words can quote the document that choked it, so an error that carries
    no message of its own is reported as the run's own sentence.
    """
    said = message_of(error)
    return unexpected_error() if said.key is MessageKey.DETAIL else said


def reported_run_message(error: BaseException) -> Message:
    """Return the message a run reports for *error* when it broke off as a whole.

    ``reported_message`` words a file's row; this one words the run, which no file names.  A
    foreign error's own words can quote a document, so they stay in the log.
    """
    said = message_of(error)
    return run_broke_off() if said.key is MessageKey.DETAIL else said


def log_failure(logger: logging.Logger, what: str, error: BaseException) -> None:
    """Write *error*, named by *what*, to *logger*: an expected error or a bug.

    Expected is an error that carries a message — ``infrastructure`` worded it, so the line
    holds that message at WARNING, with no traceback.  Anything else is a bug: its kind and
    its frames at ERROR.  Neither line holds a foreign error's own words, which can quote the
    text that choked it; the kinds of the errors it was raised from say what they were.

    The one that handles an error logs it: catching it and not re-raising, or handing it to a
    caller that shows it.  Raising it, or passing it on, logs nothing.
    """
    causes = _causes_of(error)
    _mark_logged(error)
    if _is_expected(error):
        said = plain_text(message_of(error), own_words=False)
        if causes:
            said += f" (caused by {', '.join(kind_of(cause) for cause in causes)})"
        logger.warning("%s: %s", what, said)
        return
    lines = [f"{what}: {kind_of(error)}\n{_frames_of(error)}"]
    lines += [f"caused by {kind_of(cause)}\n{_frames_of(cause)}" for cause in causes]
    logger.error("%s", "".join(lines))


def log_once(logger: logging.Logger, what: str, error: BaseException) -> None:
    """Write *error* like :func:`log_failure`, unless a catch point already wrote it.

    A failure travels: the task that raised it writes it, and the one that shows it to the
    teacher would write the same failure a second time.  The error carries the mark of its line
    (``__dict__``), so the second one is skipped and the file keeps one line per failure.
    """
    if getattr(error, LOGGED, False):
        return
    log_failure(logger, what, error)


#: How many errors of a chain a line names: a chain longer than this is a loop in disguise.
_MAX_CAUSES = 5
#: The attribute an error carries once a line about it was written; see :func:`log_once`.
LOGGED = "_teachers_teammate_logged"


def _mark_logged(error: BaseException) -> None:
    """Let *error* say that a line about it was written, when its kind lets it."""
    try:
        setattr(error, LOGGED, True)
    except AttributeError:
        pass  # an error of a kind without a __dict__: the mark is only a saving, not a rule


def _causes_of(error: BaseException) -> list[BaseException]:
    """Return the errors *error* was raised from or while handling, nearest first."""
    causes: list[BaseException] = []
    seen = {id(error)}
    current = error
    while len(causes) < _MAX_CAUSES:
        nxt = current.__cause__ or (None if current.__suppress_context__ else current.__context__)
        if nxt is None or id(nxt) in seen:
            break
        causes.append(nxt)
        seen.add(id(nxt))
        current = nxt
    return causes


def _frames_of(error: BaseException) -> str:
    """Return the frames *error* travelled through, without its own words."""
    return "".join(traceback.format_tb(error.__traceback__))


def _is_expected(error: BaseException) -> bool:
    """Whether *error* carries a message, which makes it expected rather than a bug."""
    return bool(error.args) and isinstance(error.args[0], Message)


def kind_of(error: BaseException) -> str:
    """Return what a line says of *error*: its kind, and an ``OSError``'s code and reason."""
    if not isinstance(error, OSError) or error.errno is None:
        return type(error).__name__
    return f"{type(error).__name__} (errno {error.errno}: {error.strerror})"


def _plain_value(value: Arg, own_words: bool) -> str:
    """Return *value* for the plain form of a message."""
    if isinstance(value, Message):
        return plain_text(value, own_words=own_words)
    if isinstance(value, tuple):
        return SEPARATOR.join(_plain_value(item, own_words) for item in value)
    return str(value)


def _storable(value: object) -> bool:
    """Whether *value* is one of the values a message may carry."""
    if isinstance(value, str | int | float | Message) or value is None:
        return True
    return isinstance(value, tuple) and all(isinstance(item, Message) for item in value)


def render_all(messages: Iterable[Message]) -> str:
    """Return *messages* as one line, in the order they were produced, each worded."""
    return SEPARATOR.join(str(message) for message in messages)


# ── What a store writes ───────────────────────────────────────────────────────


def message_record(message: Message) -> dict[str, object]:
    """Return *message* as the JSON-ready dict a store writes: its key, and what it carries."""
    return {
        "key": str(message.key),
        "args": {name: _record_value(value) for name, value in message.args.items()},
    }


def message_from_record(data: object) -> Message | None:
    """Return the message *data* holds, or ``None`` when this version cannot read it.

    A record names its sentence by the key's value, so a key this version does not know is a
    sentence it cannot word: it reads as nothing, and a line says so without naming the key.
    """
    try:
        return _message_of(data)
    except _Unreadable:
        # A key and its args say what the sentence is; neither belongs in a log line.
        _logger.warning("A stored remark names a sentence this version cannot word")
        return None


class _Unreadable(Exception):
    """A record that does not hold a message this version can read."""


def _message_of(data: object) -> Message:
    """Return the message *record* holds, refusing one this version cannot read."""
    if not isinstance(data, dict):
        raise _Unreadable("not a record")
    key = data.get("key")
    args = data.get("args", {})
    if not isinstance(key, str) or not isinstance(args, dict):
        raise _Unreadable(f"{key!r}")
    try:
        known = MessageKey(key)
    except ValueError as exc:
        raise _Unreadable(key) from exc
    return Message(known, {name: _arg_from_record(value) for name, value in args.items()})


def _arg_from_record(value: object) -> Arg:
    """Return what one argument of a record holds."""
    if isinstance(value, list):
        return tuple(_message_of(item) for item in value)
    if isinstance(value, dict):
        return _message_of(value)
    if isinstance(value, str | int | float) or value is None:
        return value
    raise _Unreadable(f"a {type(value).__name__}")


def _record_value(value: Arg) -> object:
    """Return *value* as a record holds it."""
    if isinstance(value, Message):
        return message_record(value)
    if isinstance(value, tuple):
        return [message_record(item) for item in value]
    return value


# ── The base cases ────────────────────────────────────────────────────────────


def detail(text: str) -> Message:
    """Return the own words of an error the app did not write."""
    return Message(MessageKey.DETAIL, {"text": text})


# ── The reading engines, their downloads and the Add-ons page ────────────────


def provider_not_loaded(provider: str) -> Message:
    """Return what the app says about a provider whose own package cannot be loaded."""
    return Message(MessageKey.PROVIDER_NOT_LOADED, {"provider": provider})


def unknown_provider_error(provider: str, available: str) -> Message:
    """Return what the app says about a provider name no module of the app has."""
    return Message(
        MessageKey.UNKNOWN_PROVIDER_ERROR,
        {
            "provider": provider,
            "available": available,
        },
    )


def download_cancelled() -> Message:
    """Return the note about a download the teacher cancelled."""
    return Message(MessageKey.DOWNLOAD_CANCELLED)


def download_damaged(name: str) -> Message:
    """Return what a download says about a file whose checksum does not match."""
    return Message(MessageKey.DOWNLOAD_DAMAGED, {"name": name})


def download_too_large(name: str) -> Message:
    """Return what a download says when the answer is bigger than the file it should be."""
    return Message(MessageKey.DOWNLOAD_TOO_LARGE, {"name": name})


def model_host_unreachable(host: str, error: str) -> Message:
    """Return what a download says about a host it could not reach."""
    return Message(MessageKey.MODEL_HOST_UNREACHABLE, {"host": host, "error": error})


def model_folder_not_writable(folder: Path, reason: Message) -> Message:
    """Return what a download says about a folder it cannot write its files in."""
    return Message(MessageKey.MODEL_FOLDER_NOT_WRITABLE, {"folder": str(folder), "reason": reason})


def model_archive_damaged(name: str) -> Message:
    """Return what a download says about an archive that does not hold the model it should."""
    return Message(MessageKey.MODEL_ARCHIVE_DAMAGED, {"name": name})


def models_not_downloaded(repo: str) -> Message:
    """Return what a result stored by an earlier version says about the model files of *repo*."""
    return Message(MessageKey.MODELS_NOT_DOWNLOADED, {"repo": repo})


def reader_not_downloaded() -> Message:
    """Return what a result stored by an earlier version says about the built-in reader."""
    return Message(MessageKey.READER_NOT_DOWNLOADED)


def addons_update_needs_install() -> Message:
    """Return a sentence only a result stored by an earlier version holds."""
    return Message(MessageKey.ADDONS_UPDATE_NEEDS_INSTALL)


def addon_disk_full() -> Message:
    """Return a sentence only a result stored by an earlier version holds."""
    return Message(MessageKey.ADDON_DISK_FULL)


def addon_file_in_use() -> Message:
    """Return a sentence only a result stored by an earlier version holds."""
    return Message(MessageKey.ADDON_FILE_IN_USE)


def addon_offline() -> Message:
    """Return a sentence only a result stored by an earlier version holds."""
    return Message(MessageKey.ADDON_OFFLINE)


def addon_no_version() -> Message:
    """Return a sentence only a result stored by an earlier version holds."""
    return Message(MessageKey.ADDON_NO_VERSION)


def addon_merge_failed() -> Message:
    """Return a sentence only a result stored by an earlier version holds."""
    return Message(MessageKey.ADDON_MERGE_FAILED)


def addon_install_failed() -> Message:
    """Return a sentence only a result stored by an earlier version holds."""
    return Message(MessageKey.ADDON_INSTALL_FAILED)


def addon_download_failed() -> Message:
    """Return a sentence only a result stored by an earlier version holds."""
    return Message(MessageKey.ADDON_DOWNLOAD_FAILED)


def spacy_required() -> Message:
    """Return a sentence only a result stored by an earlier version holds."""
    return Message(MessageKey.SPACY_REQUIRED)


def spacy_not_loadable(reason: Message) -> Message:
    """Return what a stored result says about a spaCy that could not be imported."""
    return Message(MessageKey.SPACY_NOT_LOADABLE, {"reason": reason})


def package_not_installed(package: str, *, installed_app: bool) -> Message:
    """Return what a stored result says about a provider package that was missing."""
    return Message(
        MessageKey.PACKAGE_NOT_INSTALLED, {"package": package, "installed_app": installed_app}
    )


def app_files_missing(repo: str) -> Message:
    """Return what the app says when a model file it carries itself is not there."""
    return Message(MessageKey.APP_FILES_MISSING, {"repo": repo})


def name_model_missing(model: str) -> Message:
    """Return what the app says when a name-detection model it should load is not there."""
    return Message(MessageKey.NAME_MODEL_MISSING, {"model": model})


def reader_page_failed() -> Message:
    """Return what the built-in reader says about a page it could not read."""
    return Message(MessageKey.READER_PAGE_FAILED)


def reader_model_mismatch(reason: Message | None = None) -> Message:
    """Return the same sentence for a reader that failed as it loaded, naming *reason*."""
    return Message(MessageKey.READER_MODEL_MISMATCH, {"reason": reason})


def model_pull_failed(reason: Message) -> Message:
    """Return what a download of a model from the AI server says when it breaks off."""
    return Message(MessageKey.MODEL_PULL_FAILED, {"reason": reason})


# ── A service's model list ─────────────────────────────────────────────────


def model_list_no_key(service: str) -> Message:
    """Return why a service was not asked for its models: the app holds no key for it."""
    return Message(MessageKey.MODEL_LIST_NO_KEY, {"service": service})


def model_list_key_refused(service: str) -> Message:
    """Return why a service listed no model: it did not accept the key."""
    return Message(MessageKey.MODEL_LIST_KEY_REFUSED, {"service": service})


def model_list_no_connection(service: str) -> Message:
    """Return why a service listed no model: it could not be reached."""
    return Message(MessageKey.MODEL_LIST_NO_CONNECTION, {"service": service})


def model_list_unexpected(service: str) -> Message:
    """Return why a service listed no model: it answered in a way the app cannot read."""
    return Message(MessageKey.MODEL_LIST_UNEXPECTED, {"service": service})


def model_list_empty(service: str) -> Message:
    """Return why a service listed no model: it answered with an empty list."""
    return Message(MessageKey.MODEL_LIST_EMPTY, {"service": service})


def model_list_unreadable() -> Message:
    """Return why no service could be asked at all: its plug-in could not be read."""
    return Message(MessageKey.MODEL_LIST_UNREADABLE)


def model_list_error(service: str, status: int) -> Message:
    """Return why a service listed no model: it answered with an HTTP error *status*."""
    return Message(MessageKey.MODEL_LIST_ERROR, {"service": service, "status": status})


# ── The saved work ─────────────────────────────────────────────────────────


def work_saved_by_newer_version(name: str) -> Message:
    """Return why the saved work of *name* is left alone: a newer version of the app wrote it."""
    return Message(MessageKey.WORK_SAVED_BY_NEWER_VERSION, {"name": name})


# ── A run that broke off as a whole ────────────────────────────────────────


def run_broke_off() -> Message:
    """What a run says when it stopped on an error no step expected, no file of it to name."""
    return Message(MessageKey.RUN_BROKE_OFF)


def run_not_ready(sentence: str, *, stage: str = "") -> Message:
    """What a run says when an unmet requirement stopped it before it wrote anything.

    *sentence* is the check's own wording of what is missing; *stage* names the step that
    requirement belongs to, ``""`` when it belongs to the run itself.
    """
    return Message(MessageKey.RUN_NOT_READY, {"sentence": sentence, "stage": stage})


# ── What a run says while it works ────────────────────────────────────────


def evaluation_needs_correction() -> Message:
    """What a run says when a review is asked for without a proofreading, and is left off."""
    return Message(MessageKey.EVALUATION_NEEDS_CORRECTION)


def personal_info_not_removed(reason: Message) -> Message:
    """What a run says when personal information is not removed, and nothing is sent."""
    return Message(MessageKey.PERSONAL_INFO_NOT_REMOVED, {"reason": reason})


def anonymizer_extra_model_missing(
    model: str, system_language: str, primary: str, document_language: str
) -> Message:
    """What a run says about the extra detection *model* that is not downloaded."""
    return Message(
        MessageKey.ANONYMIZER_EXTRA_MODEL_MISSING,
        {
            "model": model,
            "system_language": system_language,
            "primary": primary,
            "document_language": document_language,
        },
    )


def anonymizer_fallback_model(model: str, document_language: str, fallback: str) -> Message:
    """What a run says about the document language's model that is not downloaded."""
    return Message(
        MessageKey.ANONYMIZER_FALLBACK_MODEL,
        {"model": model, "document_language": document_language, "fallback": fallback},
    )


def anonymizer_extra_model_language_unknown(document_language: str) -> Message:
    """What a run says when the language of this computer is unknown, so no extra model is used."""
    return Message(
        MessageKey.ANONYMIZER_EXTRA_MODEL_UNKNOWN, {"document_language": document_language}
    )


# ── A run that does not start, and a file it cannot use ────────────────────


def text_in_input_folder() -> Message:
    """Why a run may not save its text files in the folder it reads its inputs from."""
    return Message(MessageKey.TEXT_IN_INPUT_FOLDER)


def output_folder_not_created(reason: Message) -> Message:
    """What a run says when its output folder cannot be made, so it does not start."""
    return Message(MessageKey.OUTPUT_FOLDER_NOT_CREATED, {"reason": reason})


def file_gone() -> Message:
    """What a run says about a file that was queued and is gone when its turn comes."""
    return Message(MessageKey.FILE_GONE)


def recognition_off(name: str) -> Message:
    """Return why *name* is left out: it needs text recognition, which is switched off."""
    return Message(MessageKey.RECOGNITION_OFF, {"name": name})


def unexpected_error() -> Message:
    """What a run says about a file that ended on an error no step expected."""
    return Message(MessageKey.UNEXPECTED_ERROR)


# ── What a run says about a file and what it writes ────────────────────────


def image_not_encoded(path: Path) -> Message:
    """Return what a run says about a page image that could not be encoded."""
    return Message(MessageKey.IMAGE_NOT_ENCODED, {"path": str(path)})


def image_not_written(path: Path, reason: Message) -> Message:
    """Return what a run says about a page image that could not be written to disk."""
    return Message(MessageKey.IMAGE_NOT_WRITTEN, {"path": str(path), "reason": reason})


def unsupported_input_suffix(suffix: str, supported: str) -> Message:
    """Return what a run says about an input file whose type no provider reads."""
    return Message(MessageKey.UNSUPPORTED_INPUT_SUFFIX, {"suffix": suffix, "supported": supported})


def preview_needs_images(name: str) -> Message:
    """Return what a preview says about a file whose pages are not images."""
    return Message(MessageKey.PREVIEW_NEEDS_IMAGES, {"name": name})


def image_unreadable(path: Path) -> Message:
    """Return what a run says about a page image it could not load."""
    return Message(MessageKey.IMAGE_UNREADABLE, {"path": str(path)})


def empty_ocr_answer() -> Message:
    """What a run says about a page the model answered with nothing at all."""
    return Message(MessageKey.EMPTY_OCR_ANSWER)


def cache_save_failed(reason: Message) -> Message:
    """Return what a run says about the text of a file it read but could not keep."""
    return Message(MessageKey.CACHE_SAVE_FAILED, {"reason": reason})


def input_read_failed(reason: Message) -> Message:
    """Return what a run says about an input file it could not read from disk."""
    return Message(MessageKey.INPUT_READ_FAILED, {"reason": reason})


def output_overwrites_input(name: str) -> Message:
    """Return what a run says about the text file that would replace its own input document."""
    return Message(MessageKey.OUTPUT_OVERWRITES_INPUT, {"name": name})


def output_read_back_as_input(shown: str) -> Message:
    """Return what a run says about an output file the next run would read as an input."""
    return Message(MessageKey.OUTPUT_READ_BACK_AS_INPUT, {"shown": shown})


def output_replaces_another(shown: str, owner: str) -> Message:
    """Return what a run says about two documents that would write the same output file."""
    return Message(MessageKey.OUTPUT_REPLACES_ANOTHER, {"shown": shown, "owner": owner})


def personal_info_pattern_invalid(tag: str, reason: Message) -> Message:
    """Return what a run says about a pattern of the personal-info list that does not compile."""
    return Message(MessageKey.PERSONAL_INFO_PATTERN_INVALID, {"tag": tag, "reason": reason})


def personal_info_removal_failed(reason: Message) -> Message:
    """Return what a run says about a file whose personal data could not be hidden."""
    return Message(MessageKey.PERSONAL_INFO_REMOVAL_FAILED, {"reason": reason})


def personal_info_restore_failed(reason: Message) -> Message:
    """Return what a run says about a file whose personal data could not be put back."""
    return Message(MessageKey.PERSONAL_INFO_RESTORE_FAILED, {"reason": reason})


def preprocessing_failed(reason: Message) -> Message:
    """Return what a run says about a page it could not prepare."""
    return Message(MessageKey.PREPROCESSING_FAILED, {"reason": reason})


def preview_save_failed(reason: Message) -> Message:
    """Return what a run says about a preview image it could not store."""
    return Message(MessageKey.PREVIEW_SAVE_FAILED, {"reason": reason})


def personal_info_setup_failed(reason: Message) -> Message:
    """Return what a run says about the anonymizer it could not build."""
    return Message(MessageKey.PERSONAL_INFO_SETUP_FAILED, {"reason": reason})


def storage_root_unresolved(reasons: str) -> Message:
    """Return what the app says when it found no folder it may write to, *reasons* one per line."""
    return Message(MessageKey.STORAGE_ROOT_UNRESOLVED, {"reasons": reasons})


def ocr_failed(page: int | None, reason: Message) -> Message:
    """Return what a run says about one *page* the reader could not read."""
    return Message(MessageKey.OCR_FAILED, {"page": page, "reason": reason})


def input_without_content(name: str) -> Message:
    """Return what a run says about an input file that had neither an image nor text."""
    return Message(MessageKey.INPUT_WITHOUT_CONTENT, {"name": name})


def input_without_units(name: str) -> Message:
    """Return what a run says about an input file that yielded no unit at all."""
    return Message(MessageKey.INPUT_WITHOUT_UNITS, {"name": name})


def pdf_no_pages() -> Message:
    """Return what a run says about a PDF that has no pages."""
    return Message(MessageKey.PDF_NO_PAGES)


def pdf_text_layer_ignored() -> Message:
    """Return why a PDF's text layer is not read: the setting says never."""
    return Message(MessageKey.PDF_TEXT_LAYER_IGNORED)


def pdf_text_layer_page(page: int, reason: str) -> Message:
    """Return why a PDF's text layer is not used: the *page* that ruled it out, and why.

    *reason* is a ``TextLayerFault`` value.
    """
    return Message(MessageKey.PDF_TEXT_LAYER_PAGE, {"page": page, "reason": reason})


# ── What a proofreading and a content review say about their answers ───────


def framing_warning() -> Message:
    """Return why step ① kept the original text: its answer carried a remark around it."""
    return Message(MessageKey.FRAMING_WARNING)


def lost_text_warning() -> Message:
    """Return why step ① kept the original text: its answer dropped part of it."""
    return Message(MessageKey.LOST_TEXT_WARNING)


def added_text_warning() -> Message:
    """Return why step ① kept the original text: its answer wrote text of its own."""
    return Message(MessageKey.ADDED_TEXT_WARNING)


def unstyled_warning() -> Message:
    """Return what a Markdown text says when its answer could not be restored everywhere."""
    return Message(MessageKey.UNSTYLED_WARNING)


def explanations_missing() -> Message:
    """Return what a file says when step ② left part of its edits unexplained."""
    return Message(MessageKey.EXPLANATIONS_MISSING)


def correct_failed() -> Message:
    """Return why a file kept its original text: step ① gave no usable answer."""
    return Message(MessageKey.CORRECT_FAILED)


def unclear_failed() -> Message:
    """Return what a file says when step ③ did not answer."""
    return Message(MessageKey.UNCLEAR_FAILED)


def proofreading_failed() -> Message:
    """Return what a file says when its proofreading failed without saying why."""
    return Message(MessageKey.PROOFREADING_FAILED)


def proofreading_no_answer() -> Message:
    """Return what a file says when its proofreading request got no answer at all."""
    return Message(MessageKey.PROOFREADING_NO_ANSWER)


def chunk_failure() -> Message:
    """Return why a text proofread in pieces kept its original text: one piece failed."""
    return Message(MessageKey.CHUNK_FAILURE)


def correction_failed(reason: Message) -> Message:
    """Return the warning of a proofreading request that failed in transport."""
    return Message(MessageKey.CORRECTION_FAILED, {"reason": reason})


def left_out(count: int, words: int) -> Message:
    """Return the warning about *count* passages of *words* words the AI did not proofread."""
    return Message(MessageKey.LEFT_OUT, {"count": count, "words": words})


def left_out_one(words: int) -> Message:
    """Return the same warning for one passage."""
    return Message(MessageKey.LEFT_OUT_ONE, {"words": words})


def too_long_for_review() -> Message:
    """Return what a content review says when the text does not fit a local model's window."""
    return Message(MessageKey.TOO_LONG_FOR_REVIEW)


def evaluation_failed(reason: Message) -> Message:
    """Return the warning of a content review request that failed in transport."""
    return Message(MessageKey.EVALUATION_FAILED, {"reason": reason})


def review_unmatched() -> Message:
    """Return why a review of an anonymized text was left out: it did not match the real names."""
    return Message(MessageKey.REVIEW_UNMATCHED)


def personal_info_still_hidden(shown: str, more: int) -> Message:
    """Return the warning about *shown* stand-ins still in the text, and *more* besides them."""
    return Message(MessageKey.PERSONAL_INFO_STILL_HIDDEN, {"shown": shown, "more": more})


def context_truncated() -> Message:
    """Return what an answer says when the model's working memory cut it off."""
    return Message(MessageKey.CONTEXT_TRUNCATED)


# ── What a run says about a stored review and its own output ───────────────


def review_does_not_fit() -> Message:
    """Return why a run dropped the explanations of a stored proofreading."""
    return Message(MessageKey.REVIEW_DOES_NOT_FIT)


def output_not_saved(reason: Message) -> Message:
    """Return what a run says about the files it refused to write, and why."""
    return Message(MessageKey.OUTPUT_NOT_SAVED, {"reason": reason})


def docx_failed(reason: Message) -> Message:
    """Return what a run says about a Word document it could not create, and why."""
    return Message(MessageKey.DOCX_FAILED, {"reason": reason})


def text_files_failed(reason: Message, saved: str) -> Message:
    """Return what a run says about the text files it could not write, and what was saved."""
    return Message(MessageKey.TEXT_FILES_FAILED, {"reason": reason, "saved": saved})


# ── A server and the answers it gives ──────────────────────────────────────


def empty_answer() -> Message:
    """What a request says about a model that answered with nothing at all."""
    return Message(MessageKey.EMPTY_ANSWER)


def empty_answer_cut_off() -> Message:
    """The same, for a model whose reasoning used up its output limit before any text."""
    return Message(MessageKey.EMPTY_ANSWER_CUT_OFF)


def answer_abandoned(seconds: float) -> Message:
    """Return what a request says about an answer still being written after *seconds*."""
    return Message(MessageKey.ANSWER_ABANDONED, {"seconds": seconds})


def cannot_connect(url: str) -> Message:
    """Return what the app says about a server it cannot open a connection to."""
    return Message(MessageKey.CANNOT_CONNECT, {"url": url})


def cannot_reach(url: str, reason: Message) -> Message:
    """Return what the app says about a server whose answer could not be read."""
    return Message(MessageKey.CANNOT_REACH, {"url": url, "reason": reason})


def connection_timed_out(url: str) -> Message:
    """Return what the app says about a server that answered too late."""
    return Message(MessageKey.CONNECTION_TIMED_OUT, {"url": url})


def contact_failed(url: str, reason: Message) -> Message:
    """Return what the app says about a server that failed in a way it cannot name."""
    return Message(MessageKey.CONTACT_FAILED, {"url": url, "reason": reason})


def http_error(reason: Message) -> Message:
    """Return what a request says about an answer the server refused with an HTTP error."""
    return Message(MessageKey.HTTP_ERROR, {"reason": reason})


def model_not_found(model: str, available: str) -> Message:
    """Return what the app says about a model the server does not hold, naming *available*."""
    return Message(MessageKey.MODEL_NOT_FOUND, {"model": model, "available": available})


def no_first_token(seconds: float) -> Message:
    """Return what a request says about a model that sent nothing within *seconds*."""
    return Message(MessageKey.NO_FIRST_TOKEN, {"seconds": seconds})


def no_models_installed(url: str) -> Message:
    """Return what the app says about a server that answered but holds no model."""
    return Message(MessageKey.NO_MODELS_INSTALLED, {"url": url})


def unreachable(url: str, reason: Message) -> Message:
    """Return what a proofreading request says about the server it cannot reach."""
    return Message(MessageKey.UNREACHABLE, {"url": url, "reason": reason})


def check_cannot_connect(url: str) -> Message:
    """Return what a check says about a server it cannot open a connection to."""
    return Message(MessageKey.CHECK_CANNOT_CONNECT, {"url": url})


def check_timed_out(url: str) -> Message:
    """Return what a check says about a server that answered too late."""
    return Message(MessageKey.CHECK_TIMED_OUT, {"url": url})


def check_unexpected(reason: Message) -> Message:
    """Return what a check says about a server that failed in a way it cannot name."""
    return Message(MessageKey.CHECK_UNEXPECTED, {"reason": reason})


def vision_not_supported(model: str) -> Message:
    """Return what a run warns about a model that cannot read images."""
    return Message(MessageKey.VISION_NOT_SUPPORTED, {"model": model})


def model_not_loaded(model: str) -> Message:
    """Return what a run notes about a model that is not in memory yet."""
    return Message(MessageKey.MODEL_NOT_LOADED, {"model": model})


# ── Comparing writing models on one text ────────────────────────────────────


def model_not_compared(model: str, reason: Message) -> Message:
    """Return why a model took no part in a comparison: it could not answer this text."""
    return Message(MessageKey.MODEL_NOT_COMPARED, {"model": model, "reason": reason})


def proofreading_not_compared() -> Message:
    """Return why no model can answer: the settings have proofreading switched off."""
    return Message(MessageKey.PROOFREADING_NOT_COMPARED)


def marks_not_replaced(*, locked: bool) -> Message:
    """Return why the teacher's verdicts on a text are left as they are: they cannot be read.

    *locked* says the file cannot be read now; otherwise a newer version of the app wrote it.
    """
    return Message(MessageKey.MARKS_NOT_REPLACED, {"locked": locked})


# ── The speed test ─────────────────────────────────────────────────────────


def speed_no_token_counts_page() -> Message:
    """Return why a reading step found no figure: the answer reported no token counts."""
    return Message(MessageKey.SPEED_NO_TOKEN_COUNTS_PAGE)


def speed_no_token_counts_paragraph() -> Message:
    """Return why a writing step found no figure: the answer reported no token counts."""
    return Message(MessageKey.SPEED_NO_TOKEN_COUNTS_PARAGRAPH)


# ── The settings file and the command line ─────────────────────────────────


def config_file_missing(path: Path) -> Message:
    """Return what ``--config`` says about a file that is not there."""
    return Message(MessageKey.CONFIG_FILE_MISSING, {"path": str(path)})


def config_file_unreadable(path: Path, reason: Message) -> Message:
    """Return what the app says about a settings file it cannot read, *reason* saying why."""
    return Message(MessageKey.CONFIG_FILE_UNREADABLE, {"path": str(path), "reason": reason})


def config_file_not_utf8(path: Path, position: int) -> Message:
    """Return what the app says about a settings file that stops being UTF-8 at byte *position*."""
    return Message(MessageKey.CONFIG_FILE_NOT_UTF8, {"path": str(path), "position": position})


# ── The files of the config root and the keychain ──────────────────────────


def config_file_not_written(file: str) -> Message:
    """Return why a file of the app's own in the config root was not changed (``keys.json``)."""
    return Message(MessageKey.CONFIG_FILE_NOT_WRITTEN, {"file": file})


def keychain_refused() -> Message:
    """Return why a key stayed in the key file: the system's keychain did not accept it."""
    return Message(MessageKey.KEYCHAIN_REFUSED)
