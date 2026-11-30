"""The Check tab: what opening a document shows, and the handles a script looks up."""

from __future__ import annotations

from pathlib import Path
from teachers_teammate.domain.stages import Stage

import pytest
from PySide6.QtGui import QAction, QShortcut
from PySide6.QtWidgets import QAbstractButton, QApplication, QLabel, QWidget

from teachers_teammate.application.queue import QueueRow, StageState
from teachers_teammate.application.documents import WorkedOn
from teachers_teammate.gui import _dialogs, _handles, _theme
from teachers_teammate.gui._types import FileDoneEvent
from teachers_teammate.domain.run_summary import (
    FileOutcome,
    FileStatus,
    KeepAwakeState,
    RunSummary,
)
from tests.conftest import make_config

from ._gui_harness import (
    DummyWorker,
    drain,
    fake_pull_threads,
    install_scripted_settings_window,
    main_window,
    no_network_in_gui_tests,
    no_privacy_prompt,
    no_update_check,
    pretend_a_run_is_going,
    queue_row,
    real_service,
    record_notices,
    record_update_checks,
    store_document,
    stored,
    wait_until,
)

from tests.e2e._drivers import MainWindowDriver
from tests.gui._main_window_helpers import (
    _WALKTHROUGH_ACTIONS,
    _WALKTHROUGH_WIDGETS,
    _top_level,
)


@pytest.mark.gui
def test_main_window_file_done_records_txt_artifacts(main_window) -> None:
    """
    Given  a MainWindow receiving a file_done event for a text input
    When   _on_file_done is called with raw text output paths
    Then   the result row is recorded and selected paths expose the txt artifact
    """
    main_window._results_table.set_queue([queue_row("/tmp/note.txt", "note.txt")])

    main_window._run_controller._on_file_done(
        FileDoneEvent(
            outcome=FileOutcome(
                source_id="/tmp/note.txt",
                name="note.txt",
                status=FileStatus.SAVED,
                warnings=("saved",),
            ),
            ocr_s=0.3,
            correction_s=0.0,
        )
    )

    main_window._results_table.selectRow(0)
    assert main_window._results_table.rowCount() == 1
    assert main_window._results_table.queued_file_names() == ["note.txt"]


@pytest.mark.gui
def test_main_window_file_done_reloads_the_open_document(main_window, monkeypatch) -> None:
    """
    Given  the document that is open in the Check tab
    When   _on_file_done reports it
    Then   it is loaded again, so the tab shows the new result
    """
    seen: list[str] = []
    main_window._results_table.set_queue([queue_row("/tmp/page.png", "page.png")])
    main_window._results_table.selectRow(0)
    main_window._check_controller._open = "/tmp/page.png"

    monkeypatch.setattr(main_window._check_controller, "load", seen.append)

    main_window._run_controller._on_file_done(
        FileDoneEvent(
            outcome=FileOutcome(
                source_id="/tmp/page.png",
                name="page.png",
                status=FileStatus.SAVED,
                warnings=("saved",),
            ),
            ocr_s=0.3,
            correction_s=0.2,
        )
    )

    assert seen == ["/tmp/page.png"]


@pytest.mark.gui
def test_main_window_file_done_shows_how_the_finished_results_were_sent(
    main_window, monkeypatch, tmp_path: Path
) -> None:
    """
    Given  a file whose proofreading was just started (its cell was reset) and whose finished
           state records that it went to an online service with two names hidden
    When   _on_file_done reports it
    Then   the proofreading cell says how the result was sent, not only after a reload
    """
    from teachers_teammate.domain.data_location import (  # noqa: PLC0415
        SentRecord,
        SentStatus,
    )
    from teachers_teammate.application.document_view import DocumentStateView  # noqa: PLC0415

    source = tmp_path / "page.png"
    source.write_bytes(b"x")
    source_id = str(source)
    main_window._results_table.set_queue([queue_row(source_id, "page.png")])
    main_window._results_table.mark_stage_running(source_id, "correction")
    view = DocumentStateView(
        source_id=source_id,
        name="page.png",
        preview_img="",
        transcription="",
        corrected="",
        evaluation_text="",
        ocr_done=True,
        text_format="plain",
        correction_done=True,
        evaluation_done=False,
        sent={
            Stage.CORRECTION: SentStatus(
                SentRecord(provider="mistral_eu", model="m", names_hidden=2, privacy="p")
            )
        },
    )
    cfg = make_config(tmp_path)
    monkeypatch.setattr(main_window._config_panel, "to_config", lambda: cfg)
    monkeypatch.setattr(
        main_window._app_service.documents,
        "queue_rows",
        lambda *_a, **_k: [
            queue_row(
                source_id,
                "page.png",
                ocr=StageState.DONE,
                correction=StageState.DONE,
                has_text=True,
                sent=view.sent,
            )
        ],
    )

    main_window._run_controller._on_file_done(
        FileDoneEvent(
            outcome=FileOutcome(
                source_id=source_id,
                name="page.png",
                status=FileStatus.SAVED,
                warnings=("saved",),
            ),
            ocr_s=0.1,
            correction_s=0.1,
        )
    )

    item = main_window._results_table.item(0, main_window._results_table._COL_CORRECTION)
    assert item is not None
    assert "Mistral (EU), 2 names hidden" in item.toolTip()


@pytest.mark.gui
def test_main_window_file_done_leaves_another_open_document_alone(main_window, monkeypatch) -> None:
    """
    Given  a document open in the Check tab and a run that finishes a different file
    When   _on_file_done reports that file
    Then   the open document is not reloaded and no tab is switched
    """
    seen: list[str] = []
    main_window._results_table.set_queue(
        [queue_row("/tmp/a.png", "a.png"), queue_row("/tmp/b.png", "b.png")]
    )
    main_window._check_controller._open = "/tmp/a.png"
    monkeypatch.setattr(main_window._check_controller, "load", seen.append)

    main_window._run_controller._on_file_done(
        FileDoneEvent(
            outcome=FileOutcome(
                source_id="/tmp/b.png",
                name="b.png",
                status=FileStatus.SAVED,
                warnings=("saved",),
            ),
            ocr_s=0.3,
            correction_s=0.2,
        )
    )

    assert seen == []
    assert main_window._check_controller.current == "/tmp/a.png"


@pytest.mark.gui
def test_a_typed_edit_is_stored_before_a_stage_run_clears_the_cache(
    main_window, monkeypatch, stored, qtbot
) -> None:
    """
    Given  an open document with text typed but not yet stored
    When   "Proofread again" invalidates the cache and starts the run
    Then   the typed edit is stored first, then the cache is cleared, then the worker starts
    """
    [a] = stored("a.png")
    main_window._check_controller.open_document(a)
    order: list[str] = []
    monkeypatch.setattr(
        main_window._check_controller.page, "flush_pending_edit", lambda: order.append("flush")
    )
    monkeypatch.setattr(
        main_window._app_service.documents, "worked_on_documents", lambda *_a, **_k: WorkedOn()
    )

    def _invalidate(*_a, **_k):
        order.append("invalidate")
        return ()

    monkeypatch.setattr(main_window._app_service.commands, "invalidate_from_stage", _invalidate)
    monkeypatch.setattr(
        main_window._run_controller, "start", lambda *_a, **_k: order.append("start")
    )

    main_window._run_start._run_stage(make_config(Path("/tmp")), [a], "correction")
    qtbot.waitUntil(lambda: order == ["flush", "invalidate", "start"], timeout=2000)

    assert order == ["flush", "invalidate", "start"]


@pytest.mark.gui
def test_the_walkthrough_finds_every_handle_exactly_once(qtbot, main_window, stored) -> None:
    """
    Given  the main window with one queued document, and the System Monitor it built
    When   the walkthrough looks up each handle of ``gui/_handles.py`` by object name
    Then   each is found exactly once: the buttons, the fields, the tabs, the table, the row's
           Open button, the menu entries, and the window the main window does not own
    """
    [a] = stored("a.png")

    for name in _WALKTHROUGH_WIDGETS:
        assert len(main_window.findChildren(QWidget, name)) == 1, name
    for name in _WALKTHROUGH_ACTIONS:
        assert len(main_window.findChildren(QAction, name)) == 1, name

    opened = main_window.findChildren(QAbstractButton, _handles.OPEN_DOCUMENT)
    assert [button.property(_handles.SOURCE_ID_PROPERTY) for button in opened] == [a]

    # And through the driver the walkthrough and the GUI tests share, which knows no attribute.
    driver = MainWindowDriver(main_window)
    assert driver.source("a.png") == a
    assert driver.check_tab() >= 0

    # Among the top-level widgets, because the main window does not own it; this test process
    # keeps the monitors of the tests before it, so the walkthrough's own window is checked for.
    assert main_window._monitor in _top_level(_handles.MONITOR_WINDOW)
