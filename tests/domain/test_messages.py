"""The catalogue: every message key has one factory and one renderer, of the same shape.

``messages.py`` says *which* sentence a failure is and carries the data it needs;
``texts/messages.py`` words it.  This test holds the two lists together: one factory per key,
one renderer per key, the same parameter names on both sides, and a value for every key.  A
key's value names its sentence for good, so the golden list below may only grow.
"""

from __future__ import annotations

import ast
from collections.abc import Callable
import inspect
import logging
from pathlib import Path
import json
from typing import Any

import pytest
from hypothesis import given, settings

from teachers_teammate import messages
from teachers_teammate.domain.pdf_text_layer import TextLayerFault
from teachers_teammate.domain.proofreading.review import ReviewCounts
from teachers_teammate.domain.run_events import RemarkKind, ServerCheck
from teachers_teammate.domain.stages import Stage
from teachers_teammate.messages import Message, MessageKey, detail
from teachers_teammate.texts import messages as wording
from teachers_teammate.texts.report import lines, review_line
from tests._properties import MESSAGES
from tests._repo import repo_root

#: The public functions of ``messages.py`` that are not a factory for one key.
_NOT_FACTORIES = frozenset(
    {
        "kind_of",
        "log_failure",
        "log_once",
        "message_from_record",
        "message_of",
        "message_record",
        "plain_text",
        "reported_message",
        "reported_run_message",
        "render_all",
        "set_renderer",
    }
)

#: Factories ``messages.py`` itself calls, so no other module needs to.
_BASE_CASES = frozenset({"detail", "run_broke_off"})

#: Factories of keys a result stored by an earlier version holds: nothing reports them now.
_RETIRED = frozenset({"models_not_downloaded", "reader_not_downloaded", "addon_download_failed"})

#: A sample argument per parameter annotation, to call every factory and renderer with.
_SAMPLES: dict[str, object] = {
    "str": "sample",
    "int": 3,
    "float": 1.5,
    "int | None": 3,
    "float | None": 1.5,
    "Message": None,  # filled below: a message needs a key of its own
    "Message | None": None,
    "Path": Path("/tmp/page.png"),
    "bool": True,
}


def _samples(function: Callable[..., object]) -> dict[str, object]:
    """Return a sample value for each parameter of *function*, by its annotation."""
    detail = Message(MessageKey.DETAIL, {"text": "the cause"})
    values = dict(_SAMPLES) | {"Message": detail, "Message | None": detail}
    return {
        name: values[str(parameter.annotation)]
        for name, parameter in inspect.signature(function).parameters.items()
    }


def _factories() -> dict[str, Message]:
    """Return the message each factory of ``messages.py`` builds, by factory name."""
    return {
        name: function(**_samples(function))
        for name, function in inspect.getmembers(messages, inspect.isfunction)
        if function.__module__ == messages.__name__
        and not name.startswith("_")
        and name not in _NOT_FACTORIES
    }


def _factory_of(key: MessageKey) -> str:
    """Return the name of the one factory that builds *key*."""
    names = [name for name, message in _factories().items() if message.key is key]
    assert len(names) == 1, f"{key} has {len(names)} factories: {names}"
    return names[0]


def test_every_key_has_one_factory() -> None:
    """
    Given  the keys of ``messages`` and its factories
    When   each factory is called with sample arguments
    Then   every key is built by exactly one factory, and no factory builds a second key
    """
    covered = {message.key for message in _factories().values()}
    assert covered == set(MessageKey)


def test_every_key_has_one_renderer() -> None:
    """
    Given  the keys of ``messages`` and the registry of ``texts/messages.py``
    When   both are collected
    Then   each key has a renderer there, and the registry holds no other key
    """
    assert set(wording._RENDERERS) == set(MessageKey)


def test_a_factory_and_its_renderer_take_the_same_parameters() -> None:
    """
    Given  a key, its factory and its renderer
    When   both signatures are read
    Then   they name the same parameters in the same order, so a call site only changes its
           import
    """
    for key in MessageKey:
        factory = getattr(messages, _factory_of(key))
        renderer = wording._RENDERERS[key]
        assert list(inspect.signature(factory).parameters) == list(
            inspect.signature(renderer).parameters
        ), key


def test_every_key_renders_from_sample_arguments() -> None:
    """
    Given  a key, its factory and sample arguments for every parameter
    When   the message is shown
    Then   it gives a sentence, not its key
    """
    for key in MessageKey:
        factory = getattr(messages, _factory_of(key))
        rendered = str(factory(**_samples(factory)))
        assert rendered and rendered != str(key), key


def test_the_value_of_a_key_only_grows() -> None:
    """
    Given  the released keys of ``messages``
    When   their values are listed
    Then   each one is unchanged, because a message that is kept names its sentence by it
    """
    assert {key.name: key.value for key in MessageKey} == {
        "DETAIL": "detail",
        "ADDONS_UPDATE_NEEDS_INSTALL": "addons_update_needs_install",
        "ADDON_DISK_FULL": "addon_disk_full",
        "ADDON_FILE_IN_USE": "addon_file_in_use",
        "ADDON_OFFLINE": "addon_offline",
        "ADDON_NO_VERSION": "addon_no_version",
        "ADDON_MERGE_FAILED": "addon_merge_failed",
        "ADDON_INSTALL_FAILED": "addon_install_failed",
        "ADDON_DOWNLOAD_FAILED": "addon_download_failed",
        "SPACY_REQUIRED": "spacy_required",
        "SPACY_NOT_LOADABLE": "spacy_not_loadable",
        "PROVIDER_NOT_LOADED": "provider_not_loaded",
        "UNKNOWN_PROVIDER_ERROR": "unknown_provider_error",
        "DOWNLOAD_CANCELLED": "download_cancelled",
        "DOWNLOAD_DAMAGED": "download_damaged",
        "DOWNLOAD_TOO_LARGE": "download_too_large",
        "MODEL_HOST_UNREACHABLE": "model_host_unreachable",
        "MODEL_FOLDER_NOT_WRITABLE": "model_folder_not_writable",
        "MODEL_ARCHIVE_DAMAGED": "model_archive_damaged",
        "PDF_NO_PAGES": "pdf_no_pages",
        "PDF_TEXT_LAYER_IGNORED": "pdf_text_layer_ignored",
        "PDF_TEXT_LAYER_PAGE": "pdf_text_layer_page",
        "MODELS_NOT_DOWNLOADED": "models_not_downloaded",
        "READER_MODEL_MISMATCH": "reader_model_mismatch",
        "PACKAGE_NOT_INSTALLED": "package_not_installed",
        "MODEL_PULL_FAILED": "model_pull_failed",
        "READER_PAGE_FAILED": "reader_page_failed",
        "READER_NOT_DOWNLOADED": "reader_not_downloaded",
        "APP_FILES_MISSING": "app_files_missing",
        "NAME_MODEL_MISSING": "name_model_missing",
        "MODEL_LIST_NO_KEY": "model_list_no_key",
        "MODEL_LIST_KEY_REFUSED": "model_list_key_refused",
        "MODEL_LIST_NO_CONNECTION": "model_list_no_connection",
        "MODEL_LIST_UNEXPECTED": "model_list_unexpected",
        "MODEL_LIST_EMPTY": "model_list_empty",
        "MODEL_LIST_UNREADABLE": "model_list_unreadable",
        "MODEL_LIST_ERROR": "model_list_error",
        "WORK_SAVED_BY_NEWER_VERSION": "work_saved_by_newer_version",
        "IMAGE_NOT_ENCODED": "image_not_encoded",
        "IMAGE_NOT_WRITTEN": "image_not_written",
        "UNSUPPORTED_INPUT_SUFFIX": "unsupported_input_suffix",
        "PREVIEW_NEEDS_IMAGES": "preview_needs_images",
        "IMAGE_UNREADABLE": "image_unreadable",
        "EMPTY_OCR_ANSWER": "empty_ocr_answer",
        "CACHE_SAVE_FAILED": "cache_save_failed",
        "INPUT_READ_FAILED": "input_read_failed",
        "OUTPUT_OVERWRITES_INPUT": "output_overwrites_input",
        "OUTPUT_READ_BACK_AS_INPUT": "output_read_back_as_input",
        "OUTPUT_REPLACES_ANOTHER": "output_replaces_another",
        "PERSONAL_INFO_PATTERN_INVALID": "personal_info_pattern_invalid",
        "PERSONAL_INFO_REMOVAL_FAILED": "personal_info_removal_failed",
        "PERSONAL_INFO_RESTORE_FAILED": "personal_info_restore_failed",
        "PREPROCESSING_FAILED": "preprocessing_failed",
        "PREVIEW_SAVE_FAILED": "preview_save_failed",
        "PERSONAL_INFO_SETUP_FAILED": "personal_info_setup_failed",
        "STORAGE_ROOT_UNRESOLVED": "storage_root_unresolved",
        "OCR_FAILED": "ocr_failed",
        "INPUT_WITHOUT_CONTENT": "input_without_content",
        "INPUT_WITHOUT_UNITS": "input_without_units",
        "FRAMING_WARNING": "framing_warning",
        "LOST_TEXT_WARNING": "lost_text_warning",
        "ADDED_TEXT_WARNING": "added_text_warning",
        "UNSTYLED_WARNING": "unstyled_warning",
        "EXPLANATIONS_MISSING": "explanations_missing",
        "CORRECT_FAILED": "correct_failed",
        "UNCLEAR_FAILED": "unclear_failed",
        "PROOFREADING_FAILED": "proofreading_failed",
        "PROOFREADING_NO_ANSWER": "proofreading_no_answer",
        "CHUNK_FAILURE": "chunk_failure",
        "CORRECTION_FAILED": "correction_failed",
        "LEFT_OUT": "left_out",
        "LEFT_OUT_ONE": "left_out_one",
        "TOO_LONG_FOR_REVIEW": "too_long_for_review",
        "EVALUATION_FAILED": "evaluation_failed",
        "REVIEW_UNMATCHED": "review_unmatched",
        "PERSONAL_INFO_STILL_HIDDEN": "personal_info_still_hidden",
        "CONTEXT_TRUNCATED": "context_truncated",
        "REVIEW_DOES_NOT_FIT": "review_does_not_fit",
        "OUTPUT_NOT_SAVED": "output_not_saved",
        "DOCX_FAILED": "docx_failed",
        "TEXT_FILES_FAILED": "text_files_failed",
        "EMPTY_ANSWER": "empty_answer",
        "EMPTY_ANSWER_CUT_OFF": "empty_answer_cut_off",
        "ANSWER_ABANDONED": "answer_abandoned",
        "CANNOT_CONNECT": "cannot_connect",
        "CANNOT_REACH": "cannot_reach",
        "CONNECTION_TIMED_OUT": "connection_timed_out",
        "CONTACT_FAILED": "contact_failed",
        "HTTP_ERROR": "http_error",
        "MODEL_NOT_FOUND": "model_not_found",
        "NO_FIRST_TOKEN": "no_first_token",
        "NO_MODELS_INSTALLED": "no_models_installed",
        "UNREACHABLE": "unreachable",
        "CHECK_CANNOT_CONNECT": "check_cannot_connect",
        "CHECK_TIMED_OUT": "check_timed_out",
        "CHECK_UNEXPECTED": "check_unexpected",
        "VISION_NOT_SUPPORTED": "vision_not_supported",
        "MODEL_NOT_LOADED": "model_not_loaded",
        "MODEL_NOT_COMPARED": "model_not_compared",
        "PROOFREADING_NOT_COMPARED": "proofreading_not_compared",
        "MARKS_NOT_REPLACED": "marks_not_replaced",
        "CONFIG_FILE_MISSING": "config_file_missing",
        "CONFIG_FILE_NOT_WRITTEN": "config_file_not_written",
        "KEYCHAIN_REFUSED": "keychain_refused",
        "SPEED_NO_TOKEN_COUNTS_PAGE": "speed_no_token_counts_page",
        "SPEED_NO_TOKEN_COUNTS_PARAGRAPH": "speed_no_token_counts_paragraph",
        "CONFIG_FILE_UNREADABLE": "config_file_unreadable",
        "TEXT_IN_INPUT_FOLDER": "text_in_input_folder",
        "OUTPUT_FOLDER_NOT_CREATED": "output_folder_not_created",
        "FILE_GONE": "file_gone",
        "RECOGNITION_OFF": "recognition_off",
        "RUN_BROKE_OFF": "run_broke_off",
        "RUN_NOT_READY": "run_not_ready",
        "UNEXPECTED_ERROR": "unexpected_error",
        "CONFIG_FILE_NOT_UTF8": "config_file_not_utf8",
        "EVALUATION_NEEDS_CORRECTION": "evaluation_needs_correction",
        "PERSONAL_INFO_NOT_REMOVED": "personal_info_not_removed",
        "ANONYMIZER_EXTRA_MODEL_MISSING": "anonymizer_extra_model_missing",
        "ANONYMIZER_EXTRA_MODEL_UNKNOWN": "anonymizer_extra_model_unknown",
        "ANONYMIZER_FALLBACK_MODEL": "anonymizer_fallback_model",
    }


def test_the_speed_test_says_why_a_step_has_no_figure() -> None:
    """
    Given  a step of the speed test whose request reported no token counts
    When   the sentence of the page and the one of the paragraph are shown
    Then   each reads as it was released, because a stored record keeps it
    """
    assert str(messages.speed_no_token_counts_page()) == (
        "the server reported no token counts for the page"
    )
    assert str(messages.speed_no_token_counts_paragraph()) == (
        "the server reported no token counts for the paragraph"
    )


def test_a_file_the_run_leaves_out_says_why() -> None:
    """
    Given  a file that is gone, one that needs text recognition and an error no step expected
    When   the message of each is shown
    Then   the row reads as it was released, because a stored result keeps it
    """
    assert str(messages.file_gone()) == "The file is no longer there."
    assert str(messages.recognition_off("scan.png")) == (
        "scan.png: Needs text recognition, which is switched off."
    )
    assert str(messages.unexpected_error()) == (
        "An unexpected error occurred; the file was not processed. The details are in the log "
        "file in the app's data folder, under logs."
    )


def test_a_run_that_may_not_write_there_names_the_problem() -> None:
    """
    Given  the refusal of a run whose text files would land where it reads its inputs
    When   the message of that refusal is shown
    Then   it says why, so the window and the command line word the same refusal
    """
    shown = str(messages.text_in_input_folder())
    assert shown == (
        "Text files cannot be saved in the input folder: the next run would read them as new "
        "documents. Choose a different output folder."
    )


def test_a_proofreading_says_what_it_made_of_its_answer() -> None:
    """
    Given  the remarks a proofreading makes about an answer it could not use, or kept only in part
    When   each is shown
    Then   it reads as it was released, because a stored result keeps it
    """
    assert str(messages.framing_warning()) == (
        "The model answered with a remark around the text; keeping original text."
    )
    assert str(messages.lost_text_warning()) == (
        "The model dropped part of the text; keeping original text."
    )
    assert str(messages.added_text_warning()) == (
        "The model added text of its own; keeping original text."
    )
    assert str(messages.correct_failed()) == "Proofreading failed; keeping original text."
    assert str(messages.proofreading_failed()) == (
        "Proofreading failed; keeping the original text."
    )
    assert str(messages.proofreading_no_answer()) == (
        "Proofreading failed; the model did not answer."
    )
    assert str(messages.chunk_failure()) == (
        "Proofreading part of the text failed; keeping the original text."
    )
    assert str(messages.unstyled_warning()) == "Part of the text lost its formatting."
    assert str(messages.explanations_missing()) == (
        "Explanations are missing for part of the text."
    )
    assert str(messages.unclear_failed()) == ("Unclear wording could not be checked for this text.")


def test_a_request_that_failed_says_which_step_it_was() -> None:
    """
    Given  a request of step ① and one of a content review that failed in transport
    When   each warning is shown
    Then   it names the step and the cause the transport gave it
    """
    assert str(messages.correction_failed(detail("connection timed out"))) == (
        "Correction failed (connection timed out)."
    )
    assert str(messages.evaluation_failed(detail("cannot connect"))) == (
        "Evaluation failed (cannot connect)."
    )


def test_a_review_says_what_it_left_out_of_the_text() -> None:
    """
    Given  a review that passed over passages, kept a stand-in, or could not be placed
    When   each remark is shown
    Then   it counts what it left and reads as it was released
    """
    assert str(messages.left_out(2, 5)) == (
        "The AI did not proofread 2 passages (5 words); they stand as the student wrote them."
    )
    assert str(messages.left_out_one(5)) == (
        "The AI did not proofread a passage (5 words); it stands as the student wrote it."
    )
    assert str(messages.personal_info_still_hidden("Mara", 2)) == (
        "Personal info is still hidden in the text (Mara and 2 more). The AI changed those "
        "stand-ins; check them before you use the text."
    )
    assert str(messages.review_unmatched()) == (
        "The explanations could not be matched to the names in the text and were left out."
    )
    assert str(messages.too_long_for_review()) == (
        "The text is too long for a content review with a local model."
    )
    assert str(messages.context_truncated()) == (
        "The text was too long for the model's working memory."
    )


def test_a_run_says_what_it_could_not_store_or_write() -> None:
    """
    Given  a stored review that no longer fits the text, and output files that could not be written
    When   each message is shown
    Then   it names what failed and why, as it was released
    """
    assert str(messages.review_does_not_fit()) == (
        "The stored proofreading no longer matches the text; its explanations were left out."
    )
    reason = detail("disk full")
    assert str(messages.output_not_saved(reason)) == "Output files not saved: disk full"
    assert str(messages.docx_failed(reason)) == "DOCX creation failed: disk full"
    assert str(messages.text_files_failed(reason, "a.md")) == (
        "Text file creation failed: disk full (already saved: a.md)"
    )


def test_the_built_in_reader_and_the_personal_info_list_say_what_they_ran_into() -> None:
    """
    Given  a page the built-in reader could not read, its missing model files and a pattern that
           does not compile
    When   each message is shown
    Then   it says what to do, or names the pattern and the reason
    """
    assert str(messages.reader_page_failed()) == (
        "The built-in reader could not process this page."
    )
    assert str(messages.reader_not_downloaded()) == (
        "The built-in reader's model files were not downloaded when this was read."
    )
    assert str(messages.models_not_downloaded("PaddlePaddle/PP-OCRv6_small_det_onnx")) == (
        "The model files of PaddlePaddle/PP-OCRv6_small_det_onnx were not downloaded when this "
        "was read."
    )
    assert str(messages.app_files_missing("PaddlePaddle/PP-OCRv6_small_det_onnx")) == (
        "The app's own model files (PaddlePaddle/PP-OCRv6_small_det_onnx) are missing. "
        "Install the app again."
    )
    assert str(messages.name_model_missing("fr_core_news_sm")) == (
        "The name-detection model fr_core_news_sm is not on this computer. Download it under "
        "Settings → Add-ons → Name detection (command line: --download-name-model "
        "fr_core_news_sm), or choose another model."
    )
    assert str(messages.personal_info_pattern_invalid("NAME", detail("bad group"))) == (
        "Personal info pattern 'NAME' is not valid: bad group"
    )


def test_a_check_says_why_a_server_could_not_be_asked() -> None:
    """
    Given  a server that refused the connection, one that answered too late, and one that
           failed in a way it cannot name
    When   each message is shown
    Then   it says what to do about a server, and quotes the reason it was given
    """
    assert str(messages.check_cannot_connect("http://host:11434")) == (
        "Cannot connect to Ollama at http://host:11434 — is it running? "
        "Use “Start Ollama” to start it."
    )
    assert str(messages.check_timed_out("http://host:11434")) == (
        "Connection timed out at http://host:11434 — check URL and network"
    )
    assert str(messages.check_unexpected(detail("boom"))) == (
        "Unexpected error contacting Ollama: boom"
    )


def test_a_run_says_what_it_made_of_the_model_that_reads_pages() -> None:
    """
    Given  a model that cannot read images, and one that is not in memory yet
    When   each message is shown
    Then   it warns about scans that may come out poor, or says the first page will be slow
    """
    assert str(messages.vision_not_supported("llama3")) == (
        "Model 'llama3' may not support vision — it cannot read scans. OCR results may be poor."
    )
    assert str(messages.model_not_loaded("llava")) == (
        "NOTE: 'llava' is not currently loaded in Ollama — "
        "the first OCR request will be slow while the model loads."
    )


def test_an_add_on_install_says_why_it_failed() -> None:
    """
    Given  an install that failed for each reason the app can name
    When   each message is shown
    Then   it says what happened and what to do about it
    """
    assert str(messages.addon_disk_full()) == "There is not enough space on the disk."
    assert str(messages.addon_file_in_use()) == (
        "A file in the add-on folder is in use. Close the app and try again."
    )
    assert str(messages.addon_offline()) == "There is no internet connection."
    assert str(messages.addon_no_version()) == (
        "No version of this add-on fits this version of the app. Look for an app update."
    )
    assert str(messages.addon_merge_failed()) == (
        "The add-on could not be put in the add-on folder. Check the free space and try again."
    )
    assert str(messages.addon_install_failed()) == "The installation failed."
    assert str(messages.addon_download_failed()) == "The model could not be downloaded."


def test_a_failed_model_download_says_what_to_do_about_it() -> None:
    """
    Given  a model download that met a blocked host, a folder it cannot write to, and an
    archive that holds no model
    When   each message is shown
    Then   it names the host the network must allow, the folder, or the file, and what follows
    """
    assert str(messages.model_host_unreachable("github.com", "ProxyError")) == (
        "Could not reach github.com. Check the internet connection, or ask whoever looks after "
        "the network to allow github.com. (ProxyError)"
    )
    assert (
        str(
            messages.model_folder_not_writable(
                Path("/data/models"), Message(MessageKey.DETAIL, {"text": "no space"})
            )
        )
        == "The model files cannot be saved in /data/models: no space"
    )
    assert str(messages.model_archive_damaged("fr_core_news_sm")) == (
        "The download of fr_core_news_sm holds no model the app can read, so it was not "
        "unpacked. Please try again."
    )


def test_the_fallback_notice_names_the_language_and_the_model_that_would_find_more() -> None:
    """
    Given  a French text whose own model is not downloaded
    When   the notice is shown
    Then   it says which model hid the names, and that the French model finds more
    """
    assert str(
        messages.anonymizer_fallback_model(
            model="fr_core_news_sm", document_language="French", fallback="xx_ent_wiki_sm"
        )
    ) == (
        "The name detection model 'fr_core_news_sm' for French is not downloaded, so names are "
        "hidden with 'xx_ent_wiki_sm'. Download it under Settings → Add-ons → Name detection: "
        "the French model finds more."
    )


def test_a_message_without_a_language_prints_its_key_and_data() -> None:
    """
    Given  no language installed, as in a test of ``domain`` or ``infrastructure`` alone
    When   a message is shown
    Then   it gives its key and its data, so a traceback or a log line stays readable
    """
    messages.set_renderer(None)
    try:
        shown = str(Message(MessageKey.DOWNLOAD_DAMAGED, {"name": "reader.onnx"}))
    finally:
        wording.install()
    assert shown == "download_damaged: name=reader.onnx"


def test_a_message_refuses_a_value_it_could_not_store() -> None:
    """
    Given  a message and a value that is neither text, a number, nothing, nor a message
    When   the message is built
    Then   it is refused, so a stored result can always be written as JSON
    """
    bad: Any = object()
    with pytest.raises(TypeError):
        Message(MessageKey.DETAIL, {"text": bad})


def test_a_message_refuses_a_tuple_of_anything_but_messages() -> None:
    """
    Given  a tuple of plain text, which the wording could not render
    When   a message is built with it
    Then   it is refused, so a value is never dropped silently when the sentence is worded
    """
    bad: Any = ("a", "b")
    with pytest.raises(TypeError):
        Message(MessageKey.DETAIL, {"text": bad})


def test_a_message_keeps_its_own_copy_of_its_data() -> None:
    """
    Given  a message built from a dict that the caller changes afterwards
    When   the message is read and compared
    Then   it still holds the values it was built with, equals a twin and hashes like it
    """
    data: dict[str, Any] = {"url": "http://host"}
    message = messages.cannot_connect("http://host")
    built = Message(MessageKey.CANNOT_CONNECT, data)
    data["url"] = object()

    assert built == message
    assert hash(built) == hash(message)
    assert built.args["url"] == "http://host"
    assert len({built, message}) == 1


@settings(max_examples=25, deadline=None)
@given(MESSAGES)
def test_a_stored_message_reads_back_as_itself(message: Message) -> None:
    """
    Given  a message of any key, with data of every kind one carries
    When   a store writes it as a record and reads that record back
    Then   it is the message that went in, nested messages included
    """
    assert messages.message_from_record(messages.message_record(message)) == message


@settings(max_examples=25, deadline=None)
@given(MESSAGES)
def test_a_stored_message_survives_the_json_it_is_written_as(message: Message) -> None:
    """
    Given  a message of any key
    When   the record is written as JSON text and read back
    Then   it is the message that went in: a message holds only what JSON holds
    """
    written = json.dumps(messages.message_record(message))

    assert messages.message_from_record(json.loads(written)) == message


def test_a_record_of_a_key_this_version_does_not_know_reads_as_none(caplog) -> None:
    """
    Given  a record naming a key that no version of the app has
    When   a store reads it
    Then   it is no message, and a line says so without naming the key it could not word
    """
    with caplog.at_level(logging.WARNING, logger="teachers_teammate.messages"):
        read = messages.message_from_record({"key": "a_sentence_of_a_later_version", "args": {}})

    assert read is None
    assert [line.getMessage() for line in caplog.records] == [
        "A stored remark names a sentence this version cannot word"
    ]
    assert "a_sentence_of_a_later_version" not in caplog.text


def test_the_message_an_error_carries_comes_back() -> None:
    """
    Given  an error raised with a message and a foreign error that has only its own words
    When   each is asked for its message
    Then   the first gives the message it was raised with, the second its text as detail
    """
    own = Message(MessageKey.EMPTY_ANSWER)
    assert messages.message_of(ValueError(own)) is own
    assert messages.message_of(ValueError("plain words")) == Message(
        MessageKey.DETAIL, {"text": "plain words"}
    )


def test_an_expected_error_is_a_warning_with_its_message(caplog) -> None:
    """
    Given  an error that carries a message, as infrastructure raises them
    When   log_failure writes it
    Then   the line is a WARNING holding that message and no traceback
    """
    logger = logging.getLogger("tests.messages")
    with caplog.at_level(logging.WARNING, logger="tests.messages"):
        messages.log_failure(logger, "Reading page 3", ValueError(messages.no_first_token(2.5)))

    written = caplog.records[-1]
    assert written.levelno == logging.WARNING
    assert written.getMessage() == "Reading page 3: no_first_token: seconds=2.5"


def test_a_bug_is_an_error_with_its_type_and_frames_but_not_its_message(caplog) -> None:
    """
    Given  an error that carries no message and quotes the text it choked on
    When   log_failure writes it
    Then   the line is an ERROR naming the type and the frames, and not the message
    """

    quoted = "the student wrote forty-two apples"

    def read() -> None:
        raise ValueError(quoted)

    logger = logging.getLogger("tests.messages")
    try:
        read()
    except ValueError as error:
        with caplog.at_level(logging.ERROR, logger="tests.messages"):
            messages.log_failure(logger, "Reading page 1", error)

    written = caplog.records[-1].getMessage()
    assert written.startswith("Reading page 1: ValueError")
    assert "in read" in written
    assert "forty-two apples" not in written


def test_a_failed_operating_system_call_adds_its_code_and_reason(caplog) -> None:
    """
    Given  the error of a file that is not there
    When   log_failure writes it
    Then   the line holds the type, the errno and the system's reason
    """
    logger = logging.getLogger("tests.messages")
    try:
        Path("/nowhere/page.png").read_bytes()
    except OSError as error:
        reason = error.strerror or ""
        with caplog.at_level(logging.ERROR, logger="tests.messages"):
            messages.log_failure(logger, "Reading page 1", error)

    written = caplog.records[-1].getMessage()
    assert written.startswith("Reading page 1: FileNotFoundError (errno 2: ")
    assert reason in written


def test_an_expected_error_wrapping_a_foreign_one_logs_the_bare_key(caplog) -> None:
    """
    Given  an expected error whose message wraps a foreign error's own words, which quote a text
    When   log_failure writes it
    Then   the line holds the key of those words, not the words, and names the foreign kind
    """
    quoted = "Anna Mueller wrote this"
    try:
        try:
            raise KeyError(quoted)
        except KeyError as foreign:
            raise ValueError(
                messages.personal_info_restore_failed(messages.message_of(foreign))
            ) from foreign
    except ValueError as error:
        logger = logging.getLogger("tests.messages")
        with caplog.at_level(logging.WARNING, logger="tests.messages"):
            messages.log_failure(logger, "Restoring", error)

    written = caplog.records[-1]
    assert written.levelno == logging.WARNING
    assert written.getMessage() == (
        "Restoring: personal_info_restore_failed: reason=detail (caused by KeyError)"
    )
    assert "Anna" not in written.getMessage()


def test_the_plain_form_keeps_the_own_words_of_a_detail_unless_asked_not_to() -> None:
    """
    Given  a message wrapping a foreign error's own words, nested in another message
    When   it is written plain, once as it is and once for the log
    Then   the first holds the words, the second only their key
    """
    nested = messages.model_pull_failed(messages.detail("disk full"))

    assert messages.plain_text(nested) == "model_pull_failed: reason=detail: text=disk full"
    assert messages.plain_text(nested, own_words=False) == "model_pull_failed: reason=detail"


def test_a_bug_names_the_errors_it_was_raised_from(caplog) -> None:
    """
    Given  a bug raised from another error, which was raised while handling a third
    When   log_failure writes it
    Then   the line names the kinds and the frames of each, and none of their words
    """

    quoted = "the student wrote forty-two apples"

    def parse() -> None:
        raise ValueError(quoted)

    def read() -> None:
        try:
            parse()
        except ValueError as cause:
            raise RuntimeError(quoted) from cause

    logger = logging.getLogger("tests.messages")
    try:
        read()
    except RuntimeError as error:
        with caplog.at_level(logging.ERROR, logger="tests.messages"):
            messages.log_failure(logger, "Reading page 1", error)

    written = caplog.records[-1].getMessage()
    assert written.startswith("Reading page 1: RuntimeError")
    assert "caused by ValueError" in written
    assert "in parse" in written
    assert "forty-two apples" not in written


def test_a_chain_that_loops_back_ends_at_its_start(caplog) -> None:
    """
    Given  two errors that are each other's cause
    When   log_failure writes one of them
    Then   it returns, naming the other once
    """
    first, second = ValueError("a"), KeyError("b")
    first.__cause__ = second
    second.__cause__ = first

    logger = logging.getLogger("tests.messages")
    with caplog.at_level(logging.ERROR, logger="tests.messages"):
        messages.log_failure(logger, "Looping", first)

    assert caplog.records[-1].getMessage().count("caused by KeyError") == 1


def test_a_failure_the_catch_point_wrote_is_not_written_a_second_time(caplog) -> None:
    """
    Given  a failure that the task which raised it wrote, and the one that shows it to the teacher
    When   log_once is asked for a line about it
    Then   nothing more is written: the file keeps one line per failure
    """
    error = ValueError(messages.no_first_token(2.5))
    logger = logging.getLogger("tests.messages")
    with caplog.at_level(logging.WARNING, logger="tests.messages"):
        messages.log_failure(logger, "Reading page 3", error)
        messages.log_once(logger, "Reading page 3", error)

    assert len(caplog.records) == 1


def test_a_failure_nobody_wrote_is_written_by_log_once_once(caplog) -> None:
    """
    Given  a failure that no catch point wrote
    When   log_once is asked for a line about it twice
    Then   the first gets its line and the second none, so showing it writes it once
    """
    error = ValueError(messages.no_first_token(2.5))
    logger = logging.getLogger("tests.messages")
    with caplog.at_level(logging.WARNING, logger="tests.messages"):
        messages.log_once(logger, "Reading page 3", error)
        messages.log_once(logger, "Reading page 3", error)

    assert [r.getMessage() for r in caplog.records] == [
        "Reading page 3: no_first_token: seconds=2.5"
    ]


def _imported_names() -> set[str]:
    """Return every name the sources outside ``texts`` import from ``messages``.

    A name that only looks the same (a local variable, a function of ``texts``) is not a use.
    A value of ``domain`` builds its own message, so ``domain`` counts.
    """
    imported: set[str] = set()
    package = repo_root() / "teachers_teammate"
    for path in package.rglob("*.py"):
        relative = path.relative_to(package).as_posix()
        if relative.startswith("texts/"):
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if (
                isinstance(node, ast.ImportFrom)
                and (node.module or "").split(".")[-1] == "messages"
            ):
                imported.update(alias.name for alias in node.names)
    return imported


def _called_name(node: ast.AST) -> str:
    """Return the name a call goes by, without its module."""
    if isinstance(node, ast.Name):
        return node.id
    return getattr(node, "attr", "")


def _uses_the_caught_error(node: ast.AST, name: str) -> bool:
    """Say whether *node* turns the error bound to *name* into text or passes it on."""
    if isinstance(node, ast.Call) and _called_name(node.func) == "message_of":
        return False
    if isinstance(node, ast.Name):
        return node.id == name
    return any(_uses_the_caught_error(child, name) for child in ast.iter_child_nodes(node))


def _factory_calls_with_the_caught_error(path: Path) -> list[str]:
    """Return one line per message factory in *path* that is given the caught error itself."""
    factories = set(_factories())
    found: list[str] = []
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for handler in ast.walk(tree):
        if not isinstance(handler, ast.ExceptHandler) or handler.name is None:
            continue
        for node in ast.walk(handler):
            if not isinstance(node, ast.Call) or _called_name(node.func) not in factories:
                continue
            given = [*node.args, *(keyword.value for keyword in node.keywords)]
            if any(_uses_the_caught_error(argument, handler.name) for argument in given):
                found.append(
                    f"{path}:{node.lineno}: {_called_name(node.func)}(…) is given {handler.name}"
                )
    return found


def test_no_factory_is_given_a_caught_error() -> None:
    """
    Given  every module of ``infrastructure`` and ``application``
    When   the message-factory calls inside an ``except … as name`` are read
    Then   none is given ``str(name)``, an f-string holding it or the error itself: a caught
           error arrives as ``message_of(name)``, so its words are not glued into a sentence
    """
    package = repo_root() / "teachers_teammate"
    offenders = sorted(
        line
        for folder in ("infrastructure", "application")
        for path in (package / folder).rglob("*.py")
        for line in _factory_calls_with_the_caught_error(path)
    )
    assert not offenders, "\n".join(offenders)


def test_every_factory_is_used() -> None:
    """
    Given  the factories of ``messages.py``
    When   the names the rest of the package imports from ``messages`` are collected
    Then   no factory is left over, so a key nothing reports does not linger
    """
    unused = sorted(set(_factories()) - _imported_names() - _NOT_FACTORIES - _BASE_CASES - _RETIRED)
    assert not unused, f"no call site reports these messages: {unused}"


def test_a_message_carried_by_another_is_worded_first() -> None:
    """
    Given  a message whose reason is another message
    When   it is shown
    Then   the sentence carries the words of the inner one, not its key
    """
    shown = messages.preprocessing_failed(reason=Message(MessageKey.DETAIL, {"text": "no space"}))
    assert str(shown) == "Preprocessing failed: no space"


def test_a_run_that_did_not_start_names_the_step_and_what_the_check_found() -> None:
    """
    Given  a requirement that stopped a run, in a step or in the run itself
    When   the run reports why it did not start
    Then   the sentence names the step where one owns the issue, and carries the check's words
    """
    assert str(messages.run_not_ready("Ollama is not running.", stage=Stage.OCR)) == (
        "The run did not start. Text recognition: Ollama is not running."
    )
    assert str(messages.run_not_ready("Ollama is not running.")) == (
        "The run did not start. Ollama is not running."
    )


def test_a_run_that_broke_off_words_a_foreign_error_as_the_run_sentence() -> None:
    """
    Given  an error the app worded, and a foreign one whose own words may quote a document
    When   a run reports each as the reason it broke off
    Then   the app's message stands as written, and the foreign error becomes the run's sentence
    """
    worded = messages.file_gone()

    assert messages.reported_run_message(RuntimeError(worded)) == worded
    foreign = messages.reported_run_message(RuntimeError("Anna wrote this"))
    assert foreign == messages.run_broke_off()


@pytest.mark.parametrize(
    ("counts", "line"),
    [
        (ReviewCounts(), ""),
        (ReviewCounts(minor=1), "1 minor correction"),
        (ReviewCounts(minor=3), "3 minor corrections"),
        (ReviewCounts(listed=1, minor=2), "1 change"),
        (ReviewCounts(listed=7, unclear=2), "7 changes, 2 unclear"),
        (ReviewCounts(unclear=1), "0 changes, 1 unclear"),
    ],
)
def test_a_files_review_is_summed_up_in_one_line(counts: ReviewCounts, line: str) -> None:
    """
    Given  the counts of a file's review
    When   they are worded
    Then   minor corrections are named only when nothing else is, and no counts say nothing
    """
    assert review_line(counts) == line


def test_every_reason_against_a_text_layer_has_its_words() -> None:
    """
    Given  every reason a page can rule out a PDF's text layer
    When   the notes are shown
    Then   each names the page, and no two read the same
    """
    said = [str(messages.pdf_text_layer_page(2, fault)) for fault in TextLayerFault]

    assert all(note.startswith("page 2: ") for note in said)
    assert len(set(said)) == len(TextLayerFault)


def test_the_server_check_words_a_warning_once_and_a_note_as_progress() -> None:
    """
    Given  a model that cannot read images and is not in memory yet
    When   the run's server check is worded
    Then   one warning carries one prefix, and the note is a line of progress
    """
    findings = (messages.vision_not_supported("m"), messages.model_not_loaded("m"))

    said = lines(ServerCheck(findings=findings))

    assert [line.level for line in said] == [
        RemarkKind.WARNING,
        RemarkKind.STATUS,
        RemarkKind.STATUS,
    ]
    assert said[0].text.startswith("WARNING: Model 'm'")
    assert said[1].text.startswith("NOTE: 'm'")
