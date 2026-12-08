"""Exporting: the buttons, the menu entries, the questions and the files written."""

from __future__ import annotations

import dataclasses
from pathlib import Path
import threading

import pytest

from teachers_teammate.application.documents import (
    NothingToExport,
    QueueEntry,
    StageState,
    WouldOverwriteInput,
)
from teachers_teammate.domain.hardware_profile import (
    DetectionReason,
    HardwareDetection,
    HardwareProfile,
)
from teachers_teammate.gui import _dialogs, _handles, _theme
from teachers_teammate.gui import _export_controller as export_controller_module
from teachers_teammate.gui import _main_window as main_window_module
from teachers_teammate.gui._export_menu import ExportKind
from tests.conftest import make_config

from ._gui_harness import (
    DummyWorker,
    app_services,
    drain,
    driver,
    fake_pull_threads,
    install_scripted_settings_window,
    main_window,
    no_network_in_gui_tests,
    no_privacy_prompt,
    no_update_check,
    pretend_a_run_is_going,
    queue_entry,
    real_service,
    record_notices,
    record_update_checks,
    store_document,
    stored,
    wait_until,
    workers,
)

from tests.gui._main_window_helpers import (
    _answer_questions,
    _capture_warnings,
    _detection,
    _menu,
    _pick_file,
    _pick_folder,
    _queue_with_text,
)


@pytest.mark.gui
def test_file_menu_opens_documents_and_exports(main_window, driver, monkeypatch) -> None:
    """
    Given  the File menu
    When   "Open Folder…" and "Open Files…" are triggered
    Then   the panel's folder and file selection are started, and Export ▸ lists the export kinds
    """
    calls: list[str] = []
    selection = driver.config_panel().selection
    monkeypatch.setattr(selection, "choose_folder", lambda: calls.append("folder"))
    monkeypatch.setattr(selection, "choose_files", lambda: calls.append("files"))
    menu = _menu(main_window, "File")
    by_text = {a.text(): a for a in menu.actions()}

    by_text["Open Folder\u2026"].trigger()
    by_text["Open Files\u2026"].trigger()

    assert calls == ["folder", "files"]
    export = by_text["Export"].menu()
    assert [a.text() for a in export.actions()] == [
        a.text() for a in driver.button(_handles.EXPORT_BUTTON).menu().actions()
    ]
    assert "Quit" in by_text


@pytest.mark.gui
def test_file_export_entries_follow_the_export_button(main_window, driver) -> None:
    """
    Given  a window with nothing to export
    When   a result arrives
    Then   the Export button and the File → Export entries are enabled together
    """
    entries = _menu(main_window, "File")
    export = next(a for a in entries.actions() if a.text() == "Export").menu()
    assert not driver.button(_handles.EXPORT_BUTTON).isEnabled()
    assert not any(a.isEnabled() for a in export.actions())

    main_window._export_controller.set_enabled(True)

    assert driver.button(_handles.EXPORT_BUTTON).isEnabled()
    assert all(a.isEnabled() for a in export.actions())


@pytest.mark.gui
def test_export_button_offers_word_text_and_anonymized_text(main_window, driver) -> None:
    """
    Given  the main window
    When   the Export button's menu is inspected
    Then   the button is called Export and offers Word, text and anonymized text
    """
    menu = driver.button(_handles.EXPORT_BUTTON).menu()

    assert driver.button(_handles.EXPORT_BUTTON).text() == "Export"
    assert [a.text() for a in menu.actions()] == [
        "Word Document…",
        "Text File…",
        "Anonymized Text File…",
    ]


@pytest.mark.gui
@pytest.mark.criterion("Text_File_Export_Export_Writes_The_Current_Text")
def test_export_text_writes_one_file_per_row_and_skips_rows_without_text(
    main_window, monkeypatch, tmp_path: Path
) -> None:
    """
    Given  two rows with extracted text and one without
    When   the text export runs into a chosen folder
    Then   a .txt file per row with text is written and the empty row is reported
    """
    out = tmp_path / "out"
    ids = _queue_with_text(
        main_window, tmp_path / "scans", {"a.png": "alpha", "b.png": "beta", "c.png": ""}
    )
    _pick_folder(monkeypatch, out)
    warnings = record_notices(monkeypatch)

    main_window._export_controller.on_requested(ids, ExportKind.TEXT)
    wait_until(lambda: not main_window._export_controller.running and bool(warnings))

    assert (out / "a.txt").read_text(encoding="utf-8") == "alpha"
    assert (out / "b.txt").read_text(encoding="utf-8") == "beta"
    assert not (out / "c.txt").exists()
    assert "c.png" in warnings[0].body


@pytest.mark.gui
def test_a_text_export_says_where_it_saved_in_the_status_bar(
    main_window, monkeypatch, tmp_path: Path
) -> None:
    """
    Given  two rows with extracted text
    When   the text export writes its files
    Then   the status bar names the file that was written last
    """
    out = tmp_path / "out"
    ids = _queue_with_text(main_window, tmp_path / "scans", {"a.png": "alpha", "b.png": "beta"})
    _pick_folder(monkeypatch, out)
    record_notices(monkeypatch)

    main_window._export_controller.on_requested(ids, ExportKind.TEXT)
    wait_until(lambda: not main_window._export_controller.running and (out / "b.txt").exists())

    assert str(out / "b.txt") in main_window.statusBar().currentMessage()


@pytest.mark.gui
def test_export_to_a_folder_opens_the_picker_in_the_output_folder(
    main_window, driver, monkeypatch, tmp_path: Path
) -> None:
    """
    Given  two rows and a results folder from the last run
    When   the text export asks for a folder
    Then   the folder picker starts in the results folder, as the Save As dialog does
    """
    results = tmp_path / "results"
    monkeypatch.setattr(driver.table(), "get_output_dir", lambda: results)
    ids = _queue_with_text(main_window, tmp_path / "scans", {"a.png": "alpha", "b.png": "beta"})
    prompts = []
    monkeypatch.setattr(_dialogs, "pick_folder", lambda _parent, prompt: prompts.append(prompt))

    main_window._export_controller.on_requested(ids, ExportKind.TEXT)

    assert [prompt.start for prompt in prompts] == [str(results)]


@pytest.mark.gui
def test_export_of_one_file_proposes_a_name_in_the_output_folder(
    main_window, driver, monkeypatch, tmp_path: Path
) -> None:
    """
    Given  one row and a results folder from the last run
    When   the text export asks where to save
    Then   the Save As dialog proposes <name>.txt in the results folder
    """
    results = tmp_path / "results"
    monkeypatch.setattr(driver.table(), "get_output_dir", lambda: results)
    ids = _queue_with_text(main_window, tmp_path / "scans", {"a.png": "alpha"})
    prompts = []
    monkeypatch.setattr(_dialogs, "save_file", lambda _parent, prompt: prompts.append(prompt))

    main_window._export_controller.on_requested(ids, ExportKind.TEXT)

    assert [prompt.start for prompt in prompts] == [str(results / "a.txt")]


@pytest.mark.gui
def test_export_anonymized_text_writes_the_anonymized_file(
    main_window, monkeypatch, tmp_path: Path
) -> None:
    """
    Given  a row with extracted text and an anonymizer that hides "Anna"
    When   the anonymized text export runs
    Then   <stem>_anonymized.txt holds the anonymized text
    """
    from unittest.mock import MagicMock, patch  # noqa: PLC0415

    out = tmp_path / "out"
    ids = _queue_with_text(main_window, tmp_path / "scans", {"a.png": "Dear Anna"})
    _pick_file(monkeypatch, out / "a_anonymized.txt")
    anonymizer = MagicMock()
    anonymizer.anonymize.return_value = ("Dear [PERSON_1]", {"[PERSON_1]": "Anna"})
    warnings = record_notices(monkeypatch)

    with patch(
        "teachers_teammate.infrastructure.anonymizer.SpacyAnonymizer", return_value=anonymizer
    ):
        main_window._export_controller.on_requested(ids, ExportKind.TEXT_ANONYMIZED)
        wait_until(lambda: not main_window._export_controller.running)

    assert warnings == []
    assert (out / "a_anonymized.txt").read_text(encoding="utf-8") == "Dear [PERSON_1]"


@pytest.mark.gui
def test_export_anonymized_text_explains_a_missing_spacy_once(
    main_window, monkeypatch, tmp_path: Path
) -> None:
    """
    Given  two rows and no spaCy installed
    When   the anonymized text export runs
    Then   one message explains spaCy is missing and no file is written
    """
    from unittest.mock import patch  # noqa: PLC0415

    out = tmp_path / "out"
    ids = _queue_with_text(main_window, tmp_path / "scans", {"a.png": "x", "b.png": "y"})
    _pick_folder(monkeypatch, out)
    warnings = record_notices(monkeypatch)

    with patch(
        "teachers_teammate.infrastructure.anonymizer.SpacyAnonymizer",
        side_effect=ImportError("No module named 'spacy'"),
    ):
        main_window._export_controller.on_requested(ids, ExportKind.TEXT_ANONYMIZED)
        wait_until(lambda: bool(warnings))

    assert len(warnings) == 1
    assert "spaCy" in warnings[0].body
    assert not out.exists()


@pytest.mark.gui
def test_export_text_into_the_input_folder_can_be_declined(
    main_window, driver, monkeypatch, tmp_path: Path
) -> None:
    """
    Given  an input folder, and a text export aimed at that same folder
    When   the user answers "No" to the warning that the files would be read as inputs
    Then   nothing is written
    """
    scans = tmp_path / "scans"
    scans.mkdir()
    ids = _queue_with_text(main_window, scans, {"a.png": "alpha"})
    monkeypatch.setattr(driver.config_panel(), "get_input_dir", lambda: str(scans))
    _pick_file(monkeypatch, scans / "a.txt")
    asked = _answer_questions(monkeypatch, yes=False)

    main_window._export_controller.on_requested(ids, ExportKind.TEXT)

    assert [question.title for question in asked] == ["Save into the input folder?"]
    assert not (scans / "a.txt").exists()
    assert not main_window._export_controller.running


@pytest.mark.gui
def test_export_toolbar_exports_the_selected_rows_else_all_rows(
    main_window, driver, monkeypatch, tmp_path: Path
) -> None:
    """
    Given  two queued rows
    When   an Export menu entry is chosen with nothing selected, then with one row selected
    Then   the first export covers both rows and the second only the selected one
    """
    ids = _queue_with_text(main_window, tmp_path / "scans", {"a.png": "x", "b.png": "y"})
    calls: list[tuple[list[str], ExportKind]] = []
    monkeypatch.setattr(
        main_window._export_controller,
        "on_requested",
        lambda source_ids, kind: calls.append((source_ids, kind)),
    )

    main_window._export_controller.on_toolbar_action(ExportKind.TEXT)
    driver.table().selectRow(1)
    main_window._export_controller.on_toolbar_action(ExportKind.DOCX)

    assert calls == [(ids, ExportKind.TEXT), ([ids[1]], ExportKind.DOCX)]


@pytest.mark.gui
def test_export_toolbar_menu_entry_starts_that_export(
    main_window, driver, monkeypatch, tmp_path: Path
) -> None:
    """
    Given  a queued row
    When   the "Anonymized Text File…" entry of the Export button's menu is triggered
    Then   an anonymized text export is requested for that row
    """
    ids = _queue_with_text(main_window, tmp_path / "scans", {"a.png": "x"})
    calls: list[tuple[list[str], ExportKind]] = []
    monkeypatch.setattr(
        main_window._export_controller,
        "on_requested",
        lambda source_ids, kind: calls.append((source_ids, kind)),
    )

    driver.button(_handles.EXPORT_BUTTON).menu().actions()[2].trigger()

    assert calls == [(ids, ExportKind.TEXT_ANONYMIZED)]


@pytest.mark.gui
@pytest.mark.parametrize("kind", [ExportKind.DOCX, ExportKind.TEXT])
def test_export_skips_documents_that_would_share_an_output_file(
    main_window, monkeypatch, tmp_path: Path, kind: ExportKind
) -> None:
    """
    Given  x.png and x.pdf, which both map to the same output name in one folder
    When   they are exported together
    Then   only the first is exported and the second is reported instead of overwriting it
    """
    scans, out = tmp_path / "scans", tmp_path / "out"
    ids = _queue_with_text(main_window, scans, {"x.png": "alpha", "x.pdf": "beta"})
    _pick_folder(monkeypatch, out)
    warnings = _capture_warnings(monkeypatch)
    written: list[Path] = []
    service = main_window._services
    monkeypatch.setattr(
        service.export,
        "export_docx",
        lambda _config, _source, path, **_k: written.append(path),
    )
    monkeypatch.setattr(
        service.export,
        "export_text",
        lambda _config, _source, path, **_k: written.append(path),
    )

    main_window._export_controller.on_requested(ids, kind)
    wait_until(lambda: bool(warnings))

    assert written == [out / ("x" + kind.file_suffix)]
    assert "x.pdf" in warnings[0].body
    assert "x.png" not in warnings[0].body


@pytest.mark.gui
@pytest.mark.parametrize(("answer", "expected"), [(False, "old"), (True, "alpha")])
@pytest.mark.criterion("DOCX_Report_Export_Sub_Folders_And_Asking_Before_Replacing")
def test_export_into_a_folder_asks_before_replacing_existing_files(
    main_window, monkeypatch, tmp_path: Path, answer: bool, expected: str
) -> None:
    """
    Given  a.txt already exists in the chosen folder and two rows are exported there
    When   the user is asked whether to replace it
    Then   "No" keeps the old file and exports nothing, "Yes" replaces it
    """
    out = tmp_path / "out"
    out.mkdir()
    (out / "a.txt").write_text("old", encoding="utf-8")
    ids = _queue_with_text(main_window, tmp_path / "scans", {"a.png": "alpha", "b.png": "beta"})
    _pick_folder(monkeypatch, out)
    asked = _answer_questions(monkeypatch, yes=answer)

    main_window._export_controller.on_requested(ids, ExportKind.TEXT)
    wait_until(lambda: not main_window._export_controller.running)

    assert [question.title for question in asked] == ["Replace existing files?"]
    assert (out / "a.txt").read_text(encoding="utf-8") == expected
    assert (out / "b.txt").exists() is (expected == "alpha")


@pytest.mark.gui
def test_replace_question_names_files_by_their_subfolder(
    main_window, monkeypatch, tmp_path: Path
) -> None:
    """
    Given  two same-named exports in different subfolders of the chosen folder already exist
    When   the user is asked whether to replace them
    Then   the question tells them apart by subfolder instead of listing "a.txt" twice
    """
    out = tmp_path / "out"
    for name in ("class1", "class2"):
        (out / name).mkdir(parents=True)
        (out / name / "a.txt").write_text("old", encoding="utf-8")
    targets = [("s1", out / "class1" / "a.txt"), ("s2", out / "class2" / "a.txt")]
    asked = _answer_questions(monkeypatch, yes=False)

    assert main_window._export_controller._confirm_replace_existing(targets) is False

    assert "class1/a.txt" in asked[0].body
    assert "class2/a.txt" in asked[0].body


@pytest.mark.gui
def test_export_text_never_replaces_another_input_document(
    main_window, monkeypatch, tmp_path: Path
) -> None:
    """
    Given  a.png and a.txt are both inputs, and a.txt holds the teacher's original text
    When   a.png is exported as a text file named a.txt
    Then   a.txt keeps its content and the export reports it as an input document
    """
    scans = tmp_path / "scans"
    scans.mkdir()
    (scans / "a.txt").write_text("original", encoding="utf-8")
    ids = _queue_with_text(main_window, scans, {"a.png": "ocr result", "a.txt": "original"})
    _pick_file(monkeypatch, scans / "a.txt")
    warnings = _capture_warnings(monkeypatch)

    main_window._export_controller.on_requested([ids[0]], ExportKind.TEXT)
    wait_until(lambda: bool(warnings))

    assert (scans / "a.txt").read_text(encoding="utf-8") == "original"
    assert "a.png" in warnings[0].body
    assert "input document" in warnings[0].body


@pytest.mark.gui
def test_export_text_into_the_input_folder_writes_after_confirming(
    main_window, driver, monkeypatch, tmp_path: Path
) -> None:
    """
    Given  an input folder, and a text export aimed at a subfolder of it
    When   the user answers "Yes" to the warning that the files would be read as inputs
    Then   the file is written
    """
    scans = tmp_path / "scans"
    ids = _queue_with_text(main_window, scans, {"a.png": "alpha"})
    monkeypatch.setattr(driver.config_panel(), "get_input_dir", lambda: str(scans))
    _pick_file(monkeypatch, scans / "sub" / "a.txt")
    asked = _answer_questions(monkeypatch, yes=True)

    main_window._export_controller.on_requested(ids, ExportKind.TEXT)
    wait_until(lambda: not main_window._export_controller.running)

    assert [question.title for question in asked] == ["Save into the input folder?"]
    assert (scans / "sub" / "a.txt").read_text(encoding="utf-8") == "alpha"


@pytest.mark.gui
@pytest.mark.parametrize("folder_mode", [False, True])
def test_input_folder_warning_only_applies_to_folder_and_text_exports(
    main_window, driver, app_services, monkeypatch, tmp_path: Path, folder_mode: bool
) -> None:
    """
    Given  an export into the input folder, either as an explicit file selection or a Word export
    When   it is started
    Then   no input-folder warning is shown, since a run would not read the new file
    """
    scans = tmp_path / "scans"
    scans.mkdir()
    ids = _queue_with_text(main_window, scans, {"a.png": "alpha"})
    panel = driver.config_panel()
    monkeypatch.setattr(panel, "get_input_dir", lambda: str(scans))
    monkeypatch.setattr(
        panel, "get_selected_files", lambda: None if folder_mode else [scans / "a.png"]
    )
    monkeypatch.setattr(app_services.export, "export_docx", lambda *_a, **_k: None)
    asked = _answer_questions(monkeypatch, yes=False)
    kind = ExportKind.DOCX if folder_mode else ExportKind.TEXT
    _pick_file(monkeypatch, scans / ("a" + kind.file_suffix))

    main_window._export_controller.on_requested(ids, kind)
    wait_until(lambda: not main_window._export_controller.running)

    assert asked == []


@pytest.mark.gui
def test_export_anonymized_text_with_missing_spacy_also_lists_skipped_rows(
    main_window, monkeypatch, tmp_path: Path
) -> None:
    """
    Given  one row with text, one without, and no spaCy installed
    When   the anonymized text export runs
    Then   the single message explains the missing spaCy and also lists the skipped row
    """
    from unittest.mock import patch  # noqa: PLC0415

    ids = _queue_with_text(main_window, tmp_path / "scans", {"a.png": "x", "c.png": ""})
    _pick_folder(monkeypatch, tmp_path / "out")
    warnings = _capture_warnings(monkeypatch)

    with patch(
        "teachers_teammate.infrastructure.anonymizer.SpacyAnonymizer",
        side_effect=ImportError("No module named 'spacy'"),
    ):
        main_window._export_controller.on_requested(ids, ExportKind.TEXT_ANONYMIZED)
        wait_until(lambda: bool(warnings))

    assert len(warnings) == 1
    assert "spaCy" in warnings[0].body
    assert "c.png" in warnings[0].body


@pytest.mark.gui
@pytest.mark.parametrize(
    ("explanation_language", "text_language", "expected"),
    [("", "German", "German"), ("French", "German", "French")],
)
def test_exported_docx_labels_follow_the_explanation_language(
    main_window,
    driver,
    app_services,
    monkeypatch,
    tmp_path: Path,
    explanation_language: str,
    text_language: str,
    expected: str,
) -> None:
    """
    Given  a German text and an explanation language that is empty ("Same as the text") or French
    When   the document is exported as a DOCX
    Then   the headings language is the text's language respectively the explanation language
    """
    sid = _queue_with_text(main_window, tmp_path / "scans", {"a.png": "text"})[0]
    driver.language_box().setCurrentText(text_language)
    driver.config_panel().update_settings({"explanation_language": explanation_language})
    _pick_file(monkeypatch, tmp_path / "out" / "a.docx")
    seen: list[str] = []
    monkeypatch.setattr(
        app_services.export,
        "export_docx",
        lambda _config, _source, _path, options=None, **_k: seen.append(options.labels_language),
    )

    main_window._export_controller.on_requested([sid], ExportKind.DOCX)
    wait_until(lambda: bool(seen))

    assert seen == [expected]


@pytest.mark.gui
def test_a_pull_requested_while_one_runs_is_queued_not_dropped(qtbot, monkeypatch) -> None:
    """
    Given  a pull that is still running (for example one that outlived the Settings window)
    When   more models are requested, one of them twice and one being the running model
    Then   they wait in the queue once each and are pulled after the running one, instead of
           the request being ignored
    """
    threads = fake_pull_threads(monkeypatch)
    manager = main_window_module.PullManager(ollama=real_service().ollama)
    manager.start("http://host:11434", "a:1b")

    manager.start("http://host:11434", "a:1b", ["b:1b"])
    manager.start("http://host:11434", "b:1b", ["c:1b"])

    assert [t.model for t in threads] == ["a:1b"]
    assert manager.queued == ["b:1b", "c:1b"]
    threads[0].finished_ok.emit("a:1b")
    assert [t.model for t in threads] == ["a:1b", "b:1b"]


@pytest.mark.gui
def test_main_window_probes_this_computer_in_the_background_for_the_cache_keys(
    qtbot, main_window, driver, monkeypatch, tmp_path: Path
) -> None:
    """
    Given  a main window whose hardware has not been probed yet
    When   the queue is refreshed
    Then   the probe runs on a background thread, never the GUI thread, and the queue is
           shown again with the keys of the detected computer once it has finished
    """
    cfg = make_config(tmp_path)
    monkeypatch.setattr(driver.config_panel().values, "to_config", lambda: cfg)
    service = main_window._services
    loads: list[int] = []
    monkeypatch.setattr(service.documents, "queue_entries", lambda *_a, **_k: loads.append(1) or [])
    probed = False
    detect_threads: list[threading.Thread] = []

    def cached(*_args: object, **_kwargs: object) -> HardwareDetection | None:
        return _detection() if probed else None

    def detect(*_args: object, **_kwargs: object) -> HardwareDetection:
        nonlocal probed
        detect_threads.append(threading.current_thread())
        probed = True
        return _detection()

    monkeypatch.setattr(service.ai.recommendations, "cached_hardware_profile", cached)
    monkeypatch.setattr(service.ai.recommendations, "detect_hardware", detect)
    before = len(loads)

    main_window._refresh_queue_from_inputs()

    qtbot.waitUntil(lambda: len(loads) >= before + 2, timeout=3000)
    assert len(detect_threads) == 1
    assert detect_threads[0] is not threading.main_thread()


@pytest.mark.gui
def test_main_window_does_not_probe_again_and_again_when_the_probe_fails(
    qtbot, main_window, driver, monkeypatch, stored
) -> None:
    """
    Given  a computer whose probe fails every time
    When   the queue is refreshed and a document with text is opened
    Then   a failed probe is not retried by itself, so the calls stop instead of looping
    """
    [source_id] = stored("page.png", raw="raw text")
    service = main_window._services
    calls: list[int] = []

    def failing(*_args: object, **_kwargs: object) -> HardwareDetection:
        calls.append(1)
        raise RuntimeError("nvidia-smi crashed")

    monkeypatch.setattr(
        service.ai.recommendations, "cached_hardware_profile", lambda *_a, **_k: None
    )
    monkeypatch.setattr(service.ai.recommendations, "detect_hardware", failing)

    main_window._refresh_queue_from_inputs()
    main_window.queue.set_queue(
        [queue_entry(source_id, "page.png", ocr=StageState.DONE, has_text=True)]
    )
    driver.table().selectRow(0)
    main_window._check_controller.load(source_id)
    drain(qtbot)  # the probe ran and failed
    settled = len(calls)
    drain(qtbot)  # and nothing of it is left to ask again

    assert settled == 1
    assert len(calls) == settled


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (NothingToExport("note.png"), "note.png: No OCR text"),
        (WouldOverwriteInput(Path("/in/essay.txt")), "note.png: essay.txt is an input document"),
        (OSError("disk full"), "note.png: disk full"),
    ],
)
def test_an_export_error_is_told_in_the_teachers_words(error: Exception, expected: str) -> None:
    """
    Given  an export that failed for a document, for each kind of failure
    When   the window words the failure
    Then   the two refusals use the sentences of texts/ and any other error its own message
    """
    assert export_controller_module._export_failure("note.png", error).startswith(expected)


@pytest.mark.criterion("Mark_Document_Checked_Select_Checked_Then_Export")
@pytest.mark.gui
def test_selecting_the_checked_documents_exports_only_those(
    main_window, driver, monkeypatch, tmp_path: Path
) -> None:
    """
    Given  three read documents, two of them marked as checked
    When   Select checked is chosen and the selection is exported as text files
    Then   the files of the two checked documents are written, and no other
    """
    ids = _queue_with_text(
        main_window, tmp_path / "docs", {"a.txt": "one", "b.txt": "two", "c.txt": "three"}
    )
    for source_id, label in zip(ids, ("checked", "", "text"), strict=True):
        row = main_window.queue.row_for(source_id)
        assert row is not None
        main_window.queue.update_row(dataclasses.replace(row, checked=label))
    target = tmp_path / "export"
    target.mkdir()
    _pick_folder(monkeypatch, target)

    driver.table().select_checked()
    driver.action(_handles.EXPORT_ENTRY_PREFIX + ExportKind.TEXT.value).trigger()

    wait_until(lambda: len(list(target.iterdir())) == 2)
    assert sorted(path.name for path in target.iterdir()) == ["a.txt", "c.txt"]


@pytest.mark.gui
@pytest.mark.criterion("DOCX_Report_Export_Held_Open_File_Is_Named")
def test_a_word_file_held_open_is_named_and_the_others_are_written(
    main_window, driver, app_services, monkeypatch, tmp_path: Path
) -> None:
    """
    Given  two documents to export, and a Word file of one that another program holds open
    When   both are exported as Word files
    Then   one notice names that document, and the other file is written
    """
    out = tmp_path / "out"
    out.mkdir()
    _queue_with_text(main_window, tmp_path / "scans", {"a.png": "alpha", "b.png": "beta"})
    _pick_folder(monkeypatch, out)
    shown = record_notices(monkeypatch)
    export_docx = app_services.export.export_docx

    def held_open(config, source, out_path, **kwargs):
        if source.name == "a.png":
            raise PermissionError(13, "Permission denied", str(out_path))
        return export_docx(config, source, out_path, **kwargs)

    monkeypatch.setattr(app_services.export, "export_docx", held_open)

    driver.table().selectAll()
    driver.button(_handles.EXPORT_BUTTON).menu().actions()[0].trigger()
    wait_until(lambda: bool(shown) and (out / "b.docx").is_file())

    assert len(shown) == 1
    assert "a.png" in shown[0].body and "b.png" not in shown[0].body
    assert (out / "b.docx").is_file()
