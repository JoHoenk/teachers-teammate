"""The update check: the switch, the settings file behind it and the banner it shows."""

from __future__ import annotations

from pathlib import Path
from teachers_teammate.domain.stages import Stage

import pytest
from PySide6.QtWidgets import QAbstractButton, QApplication, QLabel, QWidget

from teachers_teammate.application.documents import QueueEntry, StageState, WorkedOn
from teachers_teammate.gui import _dialogs, _handles, _theme
from teachers_teammate.gui._main_window import MainWindow
from teachers_teammate.gui._readiness_controller import ReadinessController
from teachers_teammate.gui.composition import build_main_window
from teachers_teammate.texts import dialogs as dlg
from teachers_teammate.texts._types import Answer, Notice, Question, StandardButton
from tests.conftest import make_config
from tests.fakes.scripted_worker import ScriptedWorker

from ._gui_harness import (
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
    _answer_with,
    _window_with_update_setting,
)


@pytest.mark.gui
@pytest.mark.criterion("Check_For_Updates_At_Start_Once_Per_Start")
def test_the_update_check_runs_when_the_switch_is_on(qtbot, monkeypatch) -> None:
    """
    Given  settings with check_for_updates on
    When   the main window is built
    Then   the window asks for a newer release once, with the banner as its callback
    """
    win, asked = _window_with_update_setting(qtbot, monkeypatch, True)

    assert asked == [win._show_update_banner]


@pytest.mark.gui
@pytest.mark.criterion("Check_For_Updates_At_Start_Can_Be_Switched_Off")
def test_no_update_check_runs_when_the_switch_is_off(qtbot, monkeypatch) -> None:
    """
    Given  settings with check_for_updates off
    When   the main window is built
    Then   the window does not ask for a newer release
    """
    _win, asked = _window_with_update_setting(qtbot, monkeypatch, False)

    assert asked == []


@pytest.mark.gui
@pytest.mark.parametrize(("line", "asks"), [("check_for_updates = false", False), ("", True)])
def test_the_update_switch_in_the_settings_file_decides_the_check(
    qtbot, monkeypatch, tmp_path, line: str, asks: bool
) -> None:
    """
    Given  a saved settings file that switches the update check off, or leaves it at its default
    When   the main window is built and reads that file
    Then   the check is asked for only when the file leaves it on, because the switch is read
           after the file is loaded
    """
    config_path = tmp_path / "ocr.toml"
    config_path.write_text(f'language = "German"\n{line}\n', encoding="utf-8")
    asked = record_update_checks(monkeypatch)
    monkeypatch.setattr(ReadinessController, "start_check", lambda self, **_kw: None)
    monkeypatch.setattr(
        "teachers_teammate.application.settings.SettingsService.resolve_config_path",
        lambda self, _: config_path,
    )

    win = build_main_window(app_service=real_service(), worker_factory=ScriptedWorker)
    qtbot.addWidget(win)

    assert asked == ([win._show_update_banner] if asks else [])


@pytest.mark.gui
def test_the_update_banner_escapes_what_the_release_feed_sent(qtbot, monkeypatch) -> None:
    """
    Given  a release whose version and address carry markup and a quote
    When   the banner is shown
    Then   the markup is text, so the link cannot be broken open or extended
    """
    win, _asked = _window_with_update_setting(qtbot, monkeypatch, True)

    win._show_update_banner("1.0<i>", 'https://x.test/"><b>pwn</b>')

    text = win._update_banner.findChild(QLabel, "UpdateBannerLabel").text()
    assert "<i>" not in text and "<b>pwn</b>" not in text
    assert "&lt;i&gt;" in text and "&quot;" in text


@pytest.mark.gui
def test_an_old_config_without_the_key_still_checks(qtbot, monkeypatch) -> None:
    """
    Given  settings written before the switch existed (no check_for_updates key)
    When   the main window is built
    Then   the check runs, because the default is on
    """
    win, asked = _window_with_update_setting(qtbot, monkeypatch, None)

    assert asked == [win._show_update_banner]


@pytest.mark.gui
@pytest.mark.criterion("Keep_Worked_On_Corrections_Each_Answer_Does_What_It_Says")
@pytest.mark.criterion("Keep_Worked_On_Corrections_Run_Asks_Once")
def test_the_run_start_question_keeps_the_changes_by_default(
    main_window, app_services, monkeypatch, tmp_path: Path
) -> None:
    """
    Given  a run whose proofreading settings changed and two documents the teacher worked on
    When   the run-start question is answered with *Keep my changes*
    Then   the answer is recorded for those documents and the run goes ahead
    """
    cfg = make_config(tmp_path)
    asked = _answer_with(monkeypatch)
    kept: list[list[str]] = []
    started: list[bool] = []
    monkeypatch.setattr(
        app_services.commands,
        "keep_teacher_work",
        lambda _cfg, *, files: kept.append([str(path) for path in files]),
    )
    worked_on = WorkedOn(
        kept_stale=(Path("/in/a.png"), Path("/in/b.png")),
        unanswered=(Path("/in/a.png"), Path("/in/b.png")),
    )

    main_window._run_start._confirm_teacher_work_then(cfg, worked_on, lambda: started.append(True))

    assert asked[0].title == "You worked on some of these corrections"
    assert "a.png" in asked[0].body and "b.png" in asked[0].body
    assert asked[0].choices[0].id == dlg.KEEP_MY_CHANGES
    assert asked[0].choices[0].default is True
    assert kept == [["/in/a.png", "/in/b.png"]]
    assert started == [True]


@pytest.mark.gui
@pytest.mark.criterion("Keep_Worked_On_Corrections_Each_Answer_Does_What_It_Says")
def test_the_run_start_question_proofreads_again_when_asked(
    main_window, app_services, monkeypatch, tmp_path: Path
) -> None:
    """
    Given  a run whose proofreading settings changed and a document the teacher worked on
    When   the run-start question is answered with *Proofread again*
    Then   that document's proofreading is dropped and the run goes ahead
    """
    cfg = make_config(tmp_path)
    _answer_with(monkeypatch, index=1)
    dropped: list[tuple[list[str], str]] = []
    started: list[bool] = []
    monkeypatch.setattr(
        app_services.commands,
        "invalidate_from_stage",
        lambda _cfg, *, files, stage: (
            dropped.append(([str(file.resolve()) for file in files], stage)) or ()
        ),
    )
    worked_on = WorkedOn(kept_stale=(Path("/in/a.png"),), unanswered=(Path("/in/a.png"),))

    main_window._run_start._confirm_teacher_work_then(cfg, worked_on, lambda: started.append(True))

    assert dropped == [(["/in/a.png"], "correction")]
    assert started == [True]


@pytest.mark.gui
@pytest.mark.criterion("Keep_Worked_On_Corrections_Each_Answer_Does_What_It_Says")
def test_the_run_start_question_cancels_the_run(main_window, monkeypatch, tmp_path: Path) -> None:
    """
    Given  a run whose proofreading settings changed and a document the teacher worked on
    When   the run-start question is cancelled
    Then   nothing is written and the run does not start
    """
    cfg = make_config(tmp_path)
    _answer_with(monkeypatch, cancel=True)
    started: list[bool] = []

    main_window._run_start._confirm_teacher_work_then(
        cfg,
        WorkedOn(kept_stale=(Path("/in/a.png"),), unanswered=(Path("/in/a.png"),)),
        lambda: started.append(True),
    )

    assert started == []


@pytest.mark.gui
def test_the_run_start_question_only_continues_when_nothing_is_stored(
    main_window, monkeypatch, tmp_path: Path
) -> None:
    """
    Given  a run that proofreads and a document whose corrections belong to no stored answer
    When   the run-start question is shown
    Then   it only says so and offers Continue, and the run goes ahead
    """
    cfg = make_config(tmp_path)
    asked = _answer_with(monkeypatch)
    started: list[bool] = []

    main_window._run_start._confirm_teacher_work_then(
        cfg, WorkedOn(unbound=(Path("/in/a.png"),)), lambda: started.append(True)
    )

    assert [choice.id for choice in asked[0].choices] == [dlg.CONTINUE, "cancel"]
    assert "not stored here" in asked[0].body
    assert started == [True]


@pytest.mark.gui
@pytest.mark.criterion("Keep_Worked_On_Corrections_Run_Asks_Once")
def test_no_question_when_the_teacher_worked_on_nothing(main_window, monkeypatch, tmp_path) -> None:
    """
    Given  a run over documents the teacher did nothing to
    When   the run-start step is reached
    Then   nothing is asked and the run goes ahead
    """
    cfg = make_config(tmp_path)
    asked = _answer_with(monkeypatch)
    started: list[bool] = []

    main_window._run_start._confirm_teacher_work_then(cfg, WorkedOn(), lambda: started.append(True))

    assert asked == []
    assert started == [True]


@pytest.mark.gui
@pytest.mark.criterion("Stage_Specific_Rerun_Asks_Before_Replacing_My_Work")
def test_rerunning_the_proofreading_asks_before_it_drops_the_changes(
    main_window, monkeypatch, tmp_path: Path
) -> None:
    """
    Given  two documents whose corrections the teacher worked on
    When   *Re-run Proofreading* is asked for and the question is cancelled
    Then   one dialog names both and the cache is not touched
    """
    cfg = make_config(tmp_path)
    asked: list[Question] = []
    ran: list[str] = []
    monkeypatch.setattr(_dialogs, "ask", lambda _parent, question: asked.append(question) or False)
    monkeypatch.setattr(
        main_window._run_start, "_invalidate_and_run", lambda *_a: ran.append("run")
    )

    main_window._run_start._confirm_rerun_then(
        cfg,
        ["/in/a.png", "/in/b.png"],
        "correction",
        WorkedOn(worked_on=(Path("/in/a.png"), Path("/in/b.png"))),
        None,
    )

    assert asked[0].title == "Proofread again?"
    assert "a.png" in asked[0].body and "b.png" in asked[0].body
    assert asked[0].choices[0].id == dlg.PROOFREAD_AGAIN
    assert asked[0].choices[1].declines is True
    assert ran == []


@pytest.mark.gui
def test_rerunning_the_proofreading_goes_ahead_when_confirmed(
    main_window, monkeypatch, tmp_path: Path
) -> None:
    """
    Given  a document whose corrections the teacher worked on
    When   *Re-run Proofreading* is confirmed
    Then   the cache is invalidated and the run starts
    """
    cfg = make_config(tmp_path)
    ran: list[str] = []
    monkeypatch.setattr(_dialogs, "ask", lambda *_a, **_k: True)
    monkeypatch.setattr(
        main_window._run_start, "_invalidate_and_run", lambda *_a: ran.append("run")
    )

    main_window._run_start._confirm_rerun_then(
        cfg, ["/in/a.png"], "correction", WorkedOn(worked_on=(Path("/in/a.png"),)), None
    )

    assert ran == ["run"]


@pytest.mark.gui
@pytest.mark.criterion("Stage_Specific_Rerun_Asks_Before_Replacing_My_Work")
def test_rerunning_the_recognition_asks_before_it_replaces_the_transcription(
    main_window, monkeypatch, tmp_path: Path
) -> None:
    """
    Given  a document whose transcription the teacher fixed
    When   *Re-run Text Recognition* is asked for and the question is cancelled
    Then   the question says what is replaced and the cache is not touched
    """
    cfg = make_config(tmp_path)
    asked: list[Question] = []
    ran: list[str] = []
    monkeypatch.setattr(_dialogs, "ask", lambda _parent, question: asked.append(question) or False)
    monkeypatch.setattr(
        main_window._run_start, "_invalidate_and_run", lambda *_a: ran.append("run")
    )

    main_window._run_start._confirm_rerun_then(
        cfg, ["/in/a.png"], "ocr", WorkedOn(transcribed=(Path("/in/a.png"),)), None
    )

    assert asked[0].title == "Read again?"
    assert "a.png" in asked[0].body
    assert asked[0].choices[0].id == dlg.READ_AGAIN
    assert ran == []


@pytest.mark.gui
def test_rerunning_a_stage_the_teacher_did_not_touch_asks_nothing(
    main_window, monkeypatch, tmp_path: Path
) -> None:
    """
    Given  a document the teacher did nothing to
    When   a stage is re-run
    Then   nothing is asked and the run starts
    """
    cfg = make_config(tmp_path)
    asked: list[Question] = []
    ran: list[str] = []
    monkeypatch.setattr(_dialogs, "ask", lambda _parent, question: asked.append(question) or True)
    monkeypatch.setattr(
        main_window._run_start, "_invalidate_and_run", lambda *_a: ran.append("run")
    )

    main_window._run_start._confirm_rerun_then(cfg, ["/in/a.png"], "correction", WorkedOn(), None)

    assert asked == []
    assert ran == ["run"]


@pytest.mark.gui
def test_reading_again_clears_the_rows_before_the_run_starts(main_window, driver, stored) -> None:
    """
    Given  two queued documents with a stored reading
    When   *Read again* is confirmed for both
    Then   neither row shows a reading any more, so a run that stops early leaves none behind
    """
    source_ids = stored("a.png", "b.png")
    cfg = driver.config_panel().values.to_config()

    main_window._run_start._invalidate_and_run(cfg, source_ids, Stage.OCR)

    assert [main_window.queue.row_for(sid).ocr for sid in source_ids] == [
        StageState.NONE,
        StageState.NONE,
    ]


@pytest.mark.gui
def test_a_queue_refresh_between_run_and_start_does_not_lose_the_selection(
    main_window, driver, stored, monkeypatch
) -> None:
    """
    Given  two queued documents, both selected, and Run pressed while the requirements are
           still being checked
    When   the queue is refreshed (the background probe of this computer finished) and the
           check then lets the run through
    Then   the run starts on both documents instead of saying that no file is selected
    """
    source_ids = stored("a.png", "b.png")
    driver.config_panel().set_input_dir(str(Path(source_ids[0]).parent))
    driver.table().selectAll()
    started: list[list[str]] = []
    monkeypatch.setattr(
        main_window._run_controller, "start", lambda _cfg, ids, *_a, **_k: started.append(ids)
    )
    shown = record_notices(monkeypatch)

    main_window._refresh_queue_from_inputs()
    assert main_window.queue.queued_source_ids() == source_ids
    main_window._run_start._continue_run(driver.config_panel().values.to_config())

    assert started == [source_ids]
    assert shown == []
