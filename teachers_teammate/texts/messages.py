"""The English wording of every key in :mod:`teachers_teammate.messages`.

One renderer per key, so :func:`render` is the only place a message becomes a sentence.  The
renderers are the functions and constants of the other modules of this package: a key's name
is the name of the sentence it stands for, and a test holds the two lists together.

:func:`install` hands the renderer to the package root, which then answers ``str(message)`` with
the sentence.  Nothing below the adapters imports this module.
"""

from __future__ import annotations

from collections.abc import Callable

from ..messages import Message, MessageKey, plain_text, render_all, set_renderer
from . import addons, compare, credentials, dialogs, models, run, servers, speed, warnings


def _constant(sentence: str) -> Callable[[], str]:
    """Return the renderer of a sentence that has no variable part."""

    def phrase() -> str:
        return sentence

    return phrase


def _detail(text: str) -> str:
    """Return *text* as it stands: the own words of an error the app did not write."""
    return text


#: One renderer per key, in the order of ``MessageKey``.
_RENDERERS: dict[MessageKey, Callable[..., str]] = {
    MessageKey.DETAIL: _detail,
    # ── The reading engines, their downloads and the Add-ons page ─────────────
    MessageKey.PROVIDER_NOT_LOADED: addons.provider_not_loaded,
    MessageKey.UNKNOWN_PROVIDER_ERROR: addons.unknown_provider_error,
    MessageKey.DOWNLOAD_CANCELLED: _constant(addons.DOWNLOAD_CANCELLED),
    MessageKey.DOWNLOAD_DAMAGED: addons.download_damaged,
    MessageKey.DOWNLOAD_TOO_LARGE: addons.download_too_large,
    MessageKey.MODEL_HOST_UNREACHABLE: addons.model_host_unreachable,
    MessageKey.MODEL_FOLDER_NOT_WRITABLE: addons.model_folder_not_writable,
    MessageKey.MODEL_ARCHIVE_DAMAGED: addons.model_archive_damaged,
    MessageKey.MODELS_NOT_DOWNLOADED: addons.models_not_downloaded,
    MessageKey.READER_MODEL_MISMATCH: addons.reader_model_mismatch,
    MessageKey.MODEL_PULL_FAILED: addons.model_pull_failed,
    MessageKey.READER_PAGE_FAILED: _constant(run.READER_PAGE_FAILED),
    MessageKey.READER_NOT_DOWNLOADED: run.reader_not_downloaded,
    MessageKey.ADDONS_UPDATE_NEEDS_INSTALL: _constant(addons.ADDONS_UPDATE_NEEDS_INSTALL),
    MessageKey.ADDON_DISK_FULL: _constant(addons.ADDONS_DISK_FULL),
    MessageKey.ADDON_FILE_IN_USE: _constant(addons.ADDONS_FILE_IN_USE),
    MessageKey.ADDON_OFFLINE: _constant(addons.ADDONS_OFFLINE),
    MessageKey.ADDON_NO_VERSION: _constant(addons.ADDONS_NO_VERSION),
    MessageKey.ADDON_MERGE_FAILED: _constant(addons.ADDONS_MERGE_FAILED),
    MessageKey.ADDON_INSTALL_FAILED: _constant(addons.ADDONS_INSTALL_FAILED),
    MessageKey.ADDON_DOWNLOAD_FAILED: _constant(addons.ADDONS_DOWNLOAD_FAILED),
    MessageKey.SPACY_REQUIRED: _constant(addons.SPACY_REQUIRED),
    MessageKey.SPACY_NOT_LOADABLE: addons.spacy_not_loadable,
    MessageKey.PACKAGE_NOT_INSTALLED: addons.package_not_installed,
    MessageKey.APP_FILES_MISSING: addons.app_files_missing,
    MessageKey.NAME_MODEL_MISSING: addons.name_model_missing,
    # ── A service's model list ────────────────────────────────────────────────
    MessageKey.MODEL_LIST_NO_KEY: models.model_list_no_key,
    MessageKey.MODEL_LIST_KEY_REFUSED: models.model_list_key_refused,
    MessageKey.MODEL_LIST_NO_CONNECTION: models.model_list_no_connection,
    MessageKey.MODEL_LIST_UNEXPECTED: models.model_list_unexpected,
    MessageKey.MODEL_LIST_EMPTY: models.model_list_empty,
    MessageKey.MODEL_LIST_UNREADABLE: _constant(models.MODEL_LIST_UNREADABLE),
    MessageKey.MODEL_LIST_ERROR: models.model_list_error,
    # ── The saved work ────────────────────────────────────────────────────────
    MessageKey.WORK_SAVED_BY_NEWER_VERSION: run.work_saved_by_newer_version,
    # ── A run that broke off as a whole, or did not start ─────────────────────
    MessageKey.RUN_BROKE_OFF: _constant(run.RUN_BROKE_OFF),
    MessageKey.RUN_NOT_READY: run.not_ready,
    # ── A run that does not start, and a file it cannot use ───────────────────
    MessageKey.TEXT_IN_INPUT_FOLDER: _constant(dialogs.TEXT_IN_INPUT_FOLDER),
    MessageKey.OUTPUT_FOLDER_NOT_CREATED: run.output_folder_not_created,
    MessageKey.FILE_GONE: _constant(run.FILE_GONE),
    MessageKey.RECOGNITION_OFF: run.needs_recognition,
    MessageKey.UNEXPECTED_ERROR: _constant(run.UNEXPECTED_ERROR),
    # ── What a run says about a file and what it writes ───────────────────────
    MessageKey.IMAGE_NOT_ENCODED: run.image_not_encoded,
    MessageKey.IMAGE_NOT_WRITTEN: run.image_not_written,
    MessageKey.UNSUPPORTED_INPUT_SUFFIX: run.unsupported_input_suffix,
    MessageKey.PREVIEW_NEEDS_IMAGES: run.preview_needs_images,
    MessageKey.IMAGE_UNREADABLE: run.image_unreadable,
    MessageKey.EMPTY_OCR_ANSWER: _constant(run.EMPTY_OCR_ANSWER),
    MessageKey.CACHE_SAVE_FAILED: run.cache_save_failed,
    MessageKey.INPUT_READ_FAILED: run.input_read_failed,
    MessageKey.OUTPUT_OVERWRITES_INPUT: run.output_overwrites_input,
    MessageKey.OUTPUT_READ_BACK_AS_INPUT: run.output_read_back_as_input,
    MessageKey.OUTPUT_REPLACES_ANOTHER: run.output_replaces_another,
    MessageKey.PERSONAL_INFO_PATTERN_INVALID: run.personal_info_pattern_invalid,
    MessageKey.PERSONAL_INFO_REMOVAL_FAILED: run.personal_info_removal_failed,
    MessageKey.PERSONAL_INFO_RESTORE_FAILED: run.personal_info_restore_failed,
    MessageKey.PREPROCESSING_FAILED: run.preprocessing_failed,
    MessageKey.PREVIEW_SAVE_FAILED: run.preview_save_failed,
    MessageKey.PERSONAL_INFO_SETUP_FAILED: run.personal_info_setup_failed,
    MessageKey.STORAGE_ROOT_UNRESOLVED: run.storage_root_unresolved,
    MessageKey.OCR_FAILED: run.ocr_failed,
    MessageKey.INPUT_WITHOUT_CONTENT: run.input_without_content,
    MessageKey.INPUT_WITHOUT_UNITS: run.input_without_units,
    MessageKey.PDF_NO_PAGES: _constant(run.PDF_NO_PAGES),
    MessageKey.PDF_TEXT_LAYER_IGNORED: _constant(run.PDF_TEXT_LAYER_IGNORED),
    MessageKey.PDF_TEXT_LAYER_PAGE: run.text_layer_page_note,
    # ── What a proofreading and a content review say about their answers ──────
    MessageKey.FRAMING_WARNING: _constant(warnings.FRAMING_WARNING),
    MessageKey.LOST_TEXT_WARNING: _constant(warnings.LOST_TEXT_WARNING),
    MessageKey.ADDED_TEXT_WARNING: _constant(warnings.ADDED_TEXT_WARNING),
    MessageKey.UNSTYLED_WARNING: _constant(warnings.UNSTYLED_WARNING),
    MessageKey.EXPLANATIONS_MISSING: _constant(warnings.EXPLANATIONS_MISSING),
    MessageKey.CORRECT_FAILED: _constant(warnings.CORRECT_FAILED),
    MessageKey.UNCLEAR_FAILED: _constant(warnings.UNCLEAR_FAILED),
    MessageKey.PROOFREADING_FAILED: _constant(warnings.PROOFREADING_FAILED),
    MessageKey.PROOFREADING_NO_ANSWER: _constant(warnings.PROOFREADING_NO_ANSWER),
    MessageKey.CHUNK_FAILURE: _constant(warnings.CHUNK_FAILURE),
    MessageKey.CORRECTION_FAILED: warnings.correction_failed,
    MessageKey.LEFT_OUT: warnings.left_out_warning,
    MessageKey.LEFT_OUT_ONE: warnings.left_out_warning_one,
    MessageKey.TOO_LONG_FOR_REVIEW: _constant(warnings.TOO_LONG_FOR_REVIEW_WARNING),
    MessageKey.EVALUATION_FAILED: warnings.evaluation_failed,
    MessageKey.REVIEW_UNMATCHED: _constant(warnings.REVIEW_UNMATCHED),
    MessageKey.PERSONAL_INFO_STILL_HIDDEN: warnings.personal_info_still_hidden,
    MessageKey.CONTEXT_TRUNCATED: _constant(run.CONTEXT_TRUNCATED),
    # ── What a run says while it works ────────────────────────────────────────
    MessageKey.EVALUATION_NEEDS_CORRECTION: _constant(run.EVALUATION_NEEDS_CORRECTION),
    MessageKey.PERSONAL_INFO_NOT_REMOVED: run.personal_info_not_removed,
    MessageKey.ANONYMIZER_EXTRA_MODEL_MISSING: addons.extra_model_missing,
    MessageKey.ANONYMIZER_FALLBACK_MODEL: addons.fallback_model_missing,
    MessageKey.ANONYMIZER_EXTRA_MODEL_UNKNOWN: addons.extra_model_language_unknown,
    # ── What a run says about a stored review and its own output ──────────────
    MessageKey.REVIEW_DOES_NOT_FIT: _constant(warnings.REVIEW_DOES_NOT_FIT),
    MessageKey.OUTPUT_NOT_SAVED: run.output_not_saved,
    MessageKey.DOCX_FAILED: run.docx_failed,
    MessageKey.TEXT_FILES_FAILED: run.text_files_failed,
    # ── A server and the answers it gives ─────────────────────────────────────
    MessageKey.EMPTY_ANSWER: _constant(servers.EMPTY_ANSWER),
    MessageKey.EMPTY_ANSWER_CUT_OFF: _constant(servers.EMPTY_ANSWER_CUT_OFF),
    MessageKey.ANSWER_ABANDONED: servers.answer_abandoned,
    MessageKey.CANNOT_CONNECT: servers.cannot_connect,
    MessageKey.CANNOT_REACH: servers.cannot_reach,
    MessageKey.CONNECTION_TIMED_OUT: servers.connection_timed_out,
    MessageKey.CONTACT_FAILED: servers.contact_failed,
    MessageKey.HTTP_ERROR: servers.http_error,
    MessageKey.MODEL_NOT_FOUND: servers.model_not_found,
    MessageKey.NO_FIRST_TOKEN: servers.no_first_token,
    MessageKey.NO_MODELS_INSTALLED: servers.no_models_installed,
    MessageKey.UNREACHABLE: servers.unreachable,
    MessageKey.CHECK_CANNOT_CONNECT: servers.check_cannot_connect,
    MessageKey.CHECK_TIMED_OUT: servers.check_timed_out,
    MessageKey.CHECK_UNEXPECTED: servers.check_unexpected,
    MessageKey.VISION_NOT_SUPPORTED: servers.vision_not_supported,
    MessageKey.MODEL_NOT_LOADED: servers.model_not_loaded,
    # ── Comparing writing models on one text ─────────────────────────────────
    MessageKey.MODEL_NOT_COMPARED: compare.model_not_compared,
    MessageKey.PROOFREADING_NOT_COMPARED: _constant(compare.PROOFREADING_NOT_COMPARED),
    MessageKey.MARKS_NOT_REPLACED: compare.marks_not_replaced,
    # ── The speed test ───────────────────────────────────────────────────────
    MessageKey.SPEED_NO_TOKEN_COUNTS_PAGE: _constant(speed.SPEED_NO_TOKEN_COUNTS_PAGE),
    MessageKey.SPEED_NO_TOKEN_COUNTS_PARAGRAPH: _constant(speed.SPEED_NO_TOKEN_COUNTS_PARAGRAPH),
    # ── The settings file and the command line ───────────────────────────────
    MessageKey.CONFIG_FILE_MISSING: run.config_file_missing,
    MessageKey.CONFIG_FILE_UNREADABLE: run.config_file_unreadable,
    MessageKey.CONFIG_FILE_NOT_UTF8: run.config_file_not_utf8,
    # ── The files of the config root and the keychain ────────────────────────
    MessageKey.CONFIG_FILE_NOT_WRITTEN: credentials.config_file_not_written,
    MessageKey.KEYCHAIN_REFUSED: _constant(credentials.KEYCHAIN_REFUSED),
}


def render(message: Message) -> str:
    """Return the sentence of *message*, wording the messages it carries first."""
    phrase = _RENDERERS.get(message.key)
    if phrase is None:
        return plain_text(message)
    return phrase(**{name: _value(value) for name, value in message.args.items()})


def _value(value: object) -> object:
    """Return *value* as the renderer of a sentence takes it: a message becomes its words."""
    if isinstance(value, Message):
        return str(value)
    if isinstance(value, tuple):
        return render_all(value)
    return value


def install() -> None:
    """Make ``str(message)`` answer with the sentence; the app's own wording is English."""
    set_renderer(render)
