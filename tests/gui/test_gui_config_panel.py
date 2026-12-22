"""GUI tests for ConfigPanel using pytest-qt."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest
from teachers_teammate.domain.install_item import InstallItem, InstallKind
from teachers_teammate.domain.stages import Stage
from teachers_teammate.gui import _theme
from teachers_teammate.gui.settings import SettingsPage
from teachers_teammate.texts import prompts as prompts_text
from teachers_teammate.texts import privacy as privacy_text
from teachers_teammate.texts import run as run_text
from teachers_teammate.domain.data_location import PrivacyLevel
from teachers_teammate.texts import main_window as win_text

from ._gui_harness import drain
from ._service_stubs import LocalDataFlowStub, make_config_panel


@pytest.mark.gui
def test_config_panel_to_config_maps_values(qtbot, tmp_path: Path) -> None:
    """
    Given  a ConfigPanel with valid input/output folders and user selections
    When   to_config() is called
    Then   the returned Config reflects the current GUI field values
    """
    input_dir = tmp_path / "input"
    output_dir = tmp_path / "output"
    input_dir.mkdir()
    output_dir.mkdir()

    panel = make_config_panel()
    qtbot.addWidget(panel)

    panel.set_input_dir(str(input_dir))
    panel.values["output"] = str(output_dir)
    panel._language.setCurrentText("German")

    cfg = panel.values.to_config()

    assert cfg.input_dir == input_dir
    assert cfg.output_dir == output_dir
    assert cfg.recursive is True
    assert cfg.language == "German"


@pytest.mark.gui
def test_config_panel_to_config_rejects_missing_input(qtbot, tmp_path: Path) -> None:
    """
    Given  a ConfigPanel without an input folder set
    When   to_config() is called
    Then   a ValueError is raised indicating the missing input folder
    """
    output_dir = tmp_path / "output"
    output_dir.mkdir()

    panel = make_config_panel()
    qtbot.addWidget(panel)
    panel.values["output"] = str(output_dir)

    with pytest.raises(ValueError, match="Input folder is required"):
        panel.values.to_config()


@pytest.mark.gui
def test_config_panel_to_config_allows_missing_output_when_docx_disabled(
    qtbot, tmp_path: Path
) -> None:
    """
    Given  a ConfigPanel with input folder set, output empty, and docx_enabled=False
    When   to_config() is called
    Then   no ValueError is raised and output_dir falls back to input_dir
    """
    input_dir = tmp_path / "input"
    input_dir.mkdir()

    panel = make_config_panel()
    qtbot.addWidget(panel)

    panel.set_input_dir(str(input_dir))
    panel.values["output"] = ""
    panel.values["docx_enabled"] = False

    cfg = panel.values.to_config()

    assert cfg.output.docx_enabled is False
    assert cfg.output_dir == input_dir


@pytest.mark.gui
def test_config_panel_configure_prompt_buttons_always_enabled(qtbot) -> None:
    """
    Given  a ConfigPanel with correction and evaluation initially disabled
    When   the enable checkboxes are toggled on and off
    Then   the Configure Prompt buttons remain enabled throughout
    """
    panel = make_config_panel()
    qtbot.addWidget(panel)

    assert panel._correction_prompt_btn.isEnabled() is True
    assert panel._evaluation_prompt_btn.isEnabled() is True

    panel._evaluation_enabled.setChecked(True)
    panel._correction_enabled.setChecked(True)
    assert panel._correction_prompt_btn.isEnabled() is True
    assert panel._evaluation_prompt_btn.isEnabled() is True

    panel._evaluation_enabled.setChecked(False)
    panel._correction_enabled.setChecked(False)
    assert panel._correction_prompt_btn.isEnabled() is True
    assert panel._evaluation_prompt_btn.isEnabled() is True


@pytest.mark.gui
def test_content_review_is_disabled_while_proofreading_is_off(qtbot) -> None:
    """
    Given  a panel with "Review content" ticked
    When   "Proofread" is unticked
    Then   the review box is disabled with a tooltip and keeps its tick, and the settings
           still say it is ticked (so it is saved)
    """
    panel = make_config_panel()
    qtbot.addWidget(panel)
    panel._evaluation_enabled.setChecked(True)

    panel._correction_enabled.setChecked(False)
    drain(qtbot)  # the review's requirement check ran and found nothing to untick

    assert panel._evaluation_enabled.isEnabled() is False
    assert panel._evaluation_enabled.isChecked() is True
    assert panel._evaluation_enabled.toolTip() == win_text.REVIEW_NEEDS_PROOFREADING
    assert panel.values.to_dict()["evaluation_enabled"] is True
    panel._correction_enabled.setChecked(True)
    assert panel._evaluation_enabled.isEnabled() is True
    assert panel._evaluation_enabled.toolTip() == ""
    drain(qtbot)  # the check it started on ticking proofreading again has ended


@pytest.mark.gui
def test_a_review_without_proofreading_does_not_run_in_any_config(qtbot, tmp_path) -> None:
    """
    Given  "Review content" ticked and "Proofread" unticked
    When   the panel builds its run config and its lookup config
    Then   both say the review does not run, so no check counts a review the run would drop and
           a run reports none, and the tick itself is kept in the panel's values
    """
    input_dir = tmp_path / "in"
    input_dir.mkdir()
    panel = make_config_panel()
    qtbot.addWidget(panel)
    panel.set_input_dir(str(input_dir))
    panel._evaluation_enabled.setChecked(True)
    panel._correction_enabled.setChecked(True)
    assert panel.values.to_config().review_runs is True
    assert panel.values.lookup_config().review_runs is True

    panel._correction_enabled.setChecked(False)

    assert panel.values.to_config().proofreading.enabled is False
    assert panel.values.to_config().review_runs is False
    assert panel.values.lookup_config().review_runs is False
    assert panel.values.to_config().review.enabled is False
    assert panel.values.lookup_config().review.enabled is False
    assert panel.values.to_dict()["evaluation_enabled"] is True


@pytest.mark.gui
def test_the_guard_unticking_proofreading_disables_the_review(qtbot, monkeypatch) -> None:
    """
    Given  proofreading and review ticked, and an unmet proofreading requirement
    When   the background guard unticks "Proofread"
    Then   "Review content" is disabled too (the guard unticks with signals blocked)
    """
    from teachers_teammate.gui._dependency_guard_dialog import DependencyGuardDialog  # noqa: PLC0415

    monkeypatch.setattr(DependencyGuardDialog, "exec", lambda self: 0)
    panel = make_config_panel(_GuardService())
    qtbot.addWidget(panel)
    panel._evaluation_enabled.setChecked(True)
    panel._correction_enabled.setChecked(False)

    panel._correction_enabled.setChecked(True)
    qtbot.waitUntil(lambda: not panel._correction_enabled.isChecked(), timeout=3000)

    assert panel._evaluation_enabled.isEnabled() is False


@pytest.mark.gui
def test_ticking_proofreading_again_guards_the_ticked_review_too(qtbot, monkeypatch) -> None:
    """
    Given  "Review content" ticked and "Proofread" unticked
    When   "Proofread" is ticked
    Then   the requirements of both stages are checked, because the review is back
    """
    checked: list[str] = []

    class _Service(_GuardService):
        def check_stage_requirements(self, config, stage: str):
            checked.append(stage)
            return []

    panel = make_config_panel(_Service())
    qtbot.addWidget(panel)
    panel._evaluation_enabled.setChecked(True)
    qtbot.waitUntil(lambda: checked == ["evaluation"], timeout=3000)  # ticking the review
    panel._correction_enabled.setChecked(False)
    checked.clear()

    panel._correction_enabled.setChecked(True)
    qtbot.waitUntil(lambda: sorted(checked) == ["correction", "evaluation"], timeout=3000)


@pytest.mark.gui
def test_a_problem_shared_by_proofreading_and_review_is_explained_once(qtbot, monkeypatch) -> None:
    """
    Given  "Review content" ticked, "Proofread" unticked, and a missing model both need
    When   "Proofread" is ticked
    Then   one dialog explains it: proofreading is unticked and the review keeps its tick
    """
    from teachers_teammate.gui._dependency_guard_dialog import DependencyGuardDialog  # noqa: PLC0415

    dialogs: list[object] = []
    monkeypatch.setattr(DependencyGuardDialog, "exec", lambda self: dialogs.append(self))
    panel = make_config_panel(_GuardService())
    qtbot.addWidget(panel)
    # Restored as ticked, not ticked now: its own check would report the same missing model.
    panel.load_from_dict({"evaluation_enabled": True})
    panel._correction_enabled.setChecked(False)

    panel._correction_enabled.setChecked(True)
    qtbot.waitUntil(lambda: not panel._correction_enabled.isChecked(), timeout=3000)
    drain(qtbot)  # the review's own check ran too: a second dialog would have opened

    assert len(dialogs) == 1
    assert panel._evaluation_enabled.isChecked() is True
    assert panel.values.to_dict()["evaluation_enabled"] is True


@pytest.mark.gui
def test_a_late_review_answer_is_ignored_once_proofreading_is_off(qtbot, monkeypatch) -> None:
    """
    Given  a requirement check of the review that is still running, and proofreading unticked
    When   the check answers that the review's model is missing
    Then   no dialog opens and the review keeps its tick (it cannot run without proofreading)
    """
    import threading  # noqa: PLC0415

    from teachers_teammate.gui._dependency_guard_dialog import DependencyGuardDialog  # noqa: PLC0415

    release = threading.Event()
    dialogs: list[object] = []

    class _SlowService(_GuardService):
        def check_stage_requirements(self, config, stage: str):
            assert release.wait(timeout=5), "test never released the check"
            return super().check_stage_requirements(config, stage)

    monkeypatch.setattr(DependencyGuardDialog, "exec", lambda self: dialogs.append(self))
    panel = make_config_panel(_SlowService())
    qtbot.addWidget(panel)
    panel._correction_enabled.setChecked(False)
    panel._evaluation_enabled.setChecked(True)  # starts the review's check, which waits

    release.set()
    drain(qtbot)  # the answer arrived and was ignored

    assert dialogs == []
    assert panel._evaluation_enabled.isChecked() is True


@pytest.mark.gui
def test_the_level_sits_in_step_two_and_reaches_the_config(qtbot, tmp_path) -> None:
    """
    Given  the panel
    When   the level is chosen in step 2 next to the language
    Then   the level combo shares a row with the language combo and lands in correction_level
    """
    input_dir = tmp_path / "in"
    input_dir.mkdir()
    panel = make_config_panel()
    qtbot.addWidget(panel)
    panel.set_input_dir(str(input_dir))

    panel._correction_level.setCurrentText("B1")

    assert panel._correction_level.parentWidget() is panel._language.parentWidget()
    assert panel.values.to_config().proofreading.level == "B1"


@pytest.mark.gui
def test_the_lookup_config_is_recursive_like_the_run_config(qtbot, tmp_path) -> None:
    """
    Given  a panel with an input folder and no results folder
    When   the lookup config and the run config are built
    Then   both are recursive, so "text files would land in the documents folder" gets the
           same answer for the readiness line as for Run
    """
    input_dir = tmp_path / "in"
    input_dir.mkdir()
    panel = make_config_panel()
    qtbot.addWidget(panel)
    panel.set_input_dir(str(input_dir))

    assert panel.values.lookup_config().recursive is True
    assert panel.values.to_config().recursive is True


@pytest.mark.gui
def test_the_lookup_config_is_the_run_config(qtbot, tmp_path) -> None:
    """
    Given  a panel with an input folder, a results folder and every stage set
    When   the lookup config and the run config are built
    Then   they agree field by field, so a requirement check and a run never disagree
    """
    input_dir = tmp_path / "in"
    output_dir = tmp_path / "out"
    input_dir.mkdir()
    output_dir.mkdir()
    panel = make_config_panel()
    qtbot.addWidget(panel)
    panel.set_input_dir(str(input_dir))
    panel.values["output"] = str(output_dir)
    panel.update_settings({"hardware_profile": "16gb", "proofreading_context": "16384"})

    assert panel.values.lookup_config() == panel.values.to_config()


@pytest.mark.gui
def test_without_a_results_folder_both_configs_name_the_same_state_folder(qtbot, tmp_path) -> None:
    """
    Given  a panel with an input folder and no results folder
    When   the lookup config and the run config are built
    Then   both name the input folder as the state folder, so "What is sent" finds the results
    """
    input_dir = tmp_path / "in"
    input_dir.mkdir()
    panel = make_config_panel()
    qtbot.addWidget(panel)
    panel.set_input_dir(str(input_dir))

    assert panel.values.lookup_config().output_dir == input_dir
    assert panel.values.to_config().output_dir == input_dir


@pytest.mark.gui
def test_the_lookup_config_carries_the_results_step(qtbot) -> None:
    """
    Given  a panel with only "Text file, anonymized" ticked, a profile and a context chosen
    When   the lookup config for the requirement checks is built
    Then   it carries those, so the preflight checks name detection for that file alone
    """
    panel = make_config_panel()
    qtbot.addWidget(panel)
    panel.update_settings({"hardware_profile": "16gb", "proofreading_context": "16384"})
    panel.results._docx_enabled.setChecked(False)
    panel.results._text_enabled.setChecked(True)
    panel.results._text_mode.setCurrentText("anonymized")

    config = panel.values.lookup_config()

    assert config.output.text_anonymized_enabled is True
    assert config.output.docx_enabled is False
    assert config.output.text_enabled is False
    assert config.hardware_profile == "16gb"
    assert config.proofreading.context == "16384"


@pytest.mark.gui
def test_the_results_problem_is_a_file_output_without_a_folder(qtbot) -> None:
    """
    Given  the Results step
    When   a file output is ticked without a folder, and then a folder is chosen
    Then   results_problem() is true only in between
    """
    panel = make_config_panel()
    qtbot.addWidget(panel)
    panel.results._docx_enabled.setChecked(False)
    assert panel.results.problem() is False

    panel.results._text_enabled.setChecked(True)
    assert panel.results.problem() is True

    panel.results._output_dir.setText("/tmp/results")
    assert panel.results.problem() is False


@pytest.mark.gui
def test_the_results_step_shows_what_it_stores(qtbot) -> None:
    """
    Given  a Results step
    When   the anonymized text file is stored as one answer and shown again
    Then   the row shows it, and the folder comes back unchanged
    """
    from PySide6.QtWidgets import QWidget  # noqa: PLC0415

    from teachers_teammate.gui._results_step import (  # noqa: PLC0415
        ResultsHooks,
        ResultsStep,
        ResultsValues,
    )

    holder = QWidget()
    qtbot.addWidget(holder)
    step = ResultsStep(
        ResultsHooks(
            changed=lambda: None,
            folder_changed=lambda: None,
            start_dir=lambda: "",
            dialog_parent=holder,
        )
    )
    qtbot.addWidget(step.root)
    stored = ResultsValues(
        output="/tmp/results",
        docx_enabled=True,
        docx_format="comments",
        text_enabled=False,
        text_anonymized_enabled=True,
    )

    step.apply(stored)

    assert step.values() == stored
    assert step._text_mode.currentText() == "anonymized"
    assert step._docx_format.currentText() == "comments"


@pytest.mark.gui
def test_the_options_buttons_open_dialogs_with_the_new_titles(qtbot, monkeypatch) -> None:
    """
    Given  the panel
    When   both "Options…" buttons are clicked
    Then   the dialogs are titled "Proofreading options" and "Content review options"
    """
    from PySide6.QtWidgets import QDialog  # noqa: PLC0415

    from teachers_teammate.gui._config_panel import (  # noqa: PLC0415
        _ProofreadingDialog,
        _PromptDialog,
    )

    titles: list[str] = []

    def reject(dlg: QDialog) -> QDialog.DialogCode:
        titles.append(dlg.windowTitle())
        return QDialog.DialogCode.Rejected

    monkeypatch.setattr(_ProofreadingDialog, "exec", reject)
    monkeypatch.setattr(_PromptDialog, "exec", reject)
    panel = make_config_panel()
    qtbot.addWidget(panel)

    panel._correction_prompt_btn.click()
    panel._evaluation_prompt_btn.click()

    assert titles == ["Proofreading options", prompts_text.EVALUATION_PROMPT_DIALOG_TITLE]
    assert panel._correction_prompt_btn.text() == "Options…"
    assert panel._anon_configure_btn.text() == "Rules…"


@pytest.mark.gui
def test_config_panel_enabling_evaluation_sets_flag(qtbot) -> None:
    """
    Given  a ConfigPanel with evaluation initially disabled
    When   the evaluation checkbox is enabled
    Then   evaluation_enabled is recorded in the settings dict
    """
    panel = make_config_panel()
    qtbot.addWidget(panel)

    panel._evaluation_enabled.setChecked(True)

    assert panel.values["evaluation_enabled"] is True


@pytest.mark.gui
def test_config_panel_set_selected_files_overrides_folder(qtbot, tmp_path: Path) -> None:
    """
    Given  a ConfigPanel with a folder set
    When   set_selected_files() is called with individual files
    Then   get_selected_files() returns those files and get_input_dir() returns their parent
    """
    folder = tmp_path / "docs"
    folder.mkdir()
    f1 = folder / "a.pdf"
    f2 = folder / "b.pdf"
    f1.touch()
    f2.touch()

    panel = make_config_panel()
    qtbot.addWidget(panel)

    panel.set_input_dir(str(folder))
    assert panel.get_selected_files() is None

    panel.set_selected_files([f1, f2])
    files = panel.get_selected_files()
    assert files == [f1, f2]
    assert panel.get_input_dir() == str(folder)


class _GuardService(LocalDataFlowStub):
    """Service stub reporting one missing Ollama model for the requirement check."""

    def check_stage_requirements(self, config, stage: str):
        from teachers_teammate.domain.requirements import (  # noqa: PLC0415
            IssueKind,
            RequirementIssue,
        )

        _ = config, stage
        return [RequirementIssue(IssueKind.MODEL_MISSING, models=("qwen3.5:9b",))]


@pytest.mark.gui
def test_guard_dialog_opens_addons_on_local_models_with_missing_model_ticked(
    qtbot, monkeypatch
) -> None:
    """
    Given  proofreading with an Ollama model that is not downloaded
    When   the user answers the dependency guard with its "Download…" button
    Then   Add-ons is requested on its local-models tab with that model preselected
    """
    from teachers_teammate.gui._dependency_guard_dialog import DependencyGuardDialog  # noqa: PLC0415
    from teachers_teammate.gui.settings._page import FOCUS_LOCAL_MODELS  # noqa: PLC0415

    monkeypatch.setattr(
        DependencyGuardDialog, "exec", lambda self: self.action_chosen.emit(self.fix_actions[0])
    )
    panel = make_config_panel(_GuardService())
    qtbot.addWidget(panel)
    panel.update_settings({"correction_provider": "ollama", "correction_model": "qwen3.5:9b"})
    requests: list[tuple[object, str, list[InstallItem]]] = []
    panel.open_settings_requested.connect(
        lambda page, focus, tags: requests.append((page, focus, tags))
    )

    panel._correction_enabled.setChecked(False)
    panel._correction_enabled.setChecked(True)
    qtbot.waitUntil(lambda: bool(requests), timeout=3000)

    assert requests == [
        (
            SettingsPage.ADDONS,
            FOCUS_LOCAL_MODELS,
            [InstallItem(InstallKind.OLLAMA, "qwen3.5:9b")],
        )
    ]
    assert panel._correction_enabled.isChecked() is False  # unticked: requirement unmet


@pytest.mark.gui
def test_loading_saved_settings_does_not_run_the_requirement_guard(qtbot, monkeypatch) -> None:
    """
    Given  proofreading enabled in the saved settings and Ollama not reachable
    When   the settings are loaded into the panel (as at application start)
    Then   no requirement check runs and no dialog opens, the box stays ticked
    """
    from teachers_teammate.gui._dependency_guard_dialog import DependencyGuardDialog  # noqa: PLC0415

    calls: list[str] = []
    dialogs: list[object] = []

    class _Service(_GuardService):
        def check_stage_requirements(self, config, stage: str):
            calls.append(stage)
            return super().check_stage_requirements(config, stage)

    monkeypatch.setattr(DependencyGuardDialog, "exec", lambda self: dialogs.append(self))
    panel = make_config_panel(_Service())
    qtbot.addWidget(panel)

    panel.load_from_dict({"correction_enabled": True, "evaluation_enabled": True})
    drain(qtbot)  # a (wrongly) scheduled background check would have run by now

    assert calls == []
    assert dialogs == []
    assert panel._correction_enabled.isChecked() is True
    assert panel._evaluation_enabled.isChecked() is True


@pytest.mark.gui
def test_ticking_a_stage_checks_requirements_off_the_gui_thread(qtbot, monkeypatch) -> None:
    """
    Given  a requirement check that blocks until released
    When   the user ticks "Proofread"
    Then   the call returns at once (box ticked) and the dialog only appears after
           the check finished and found an unmet requirement
    """
    import threading  # noqa: PLC0415

    from teachers_teammate.gui._dependency_guard_dialog import DependencyGuardDialog  # noqa: PLC0415

    release = threading.Event()
    dialogs: list[object] = []

    class _SlowService(_GuardService):
        def check_stage_requirements(self, config, stage: str):
            assert release.wait(timeout=5), "test never released the check"
            return super().check_stage_requirements(config, stage)

    monkeypatch.setattr(DependencyGuardDialog, "exec", lambda self: dialogs.append(self))
    panel = make_config_panel(_SlowService())
    qtbot.addWidget(panel)
    panel._correction_enabled.setChecked(False)

    panel._correction_enabled.setChecked(True)

    assert panel._correction_enabled.isChecked() is True  # not blocked, not reverted yet
    assert dialogs == []
    release.set()
    qtbot.waitUntil(lambda: bool(dialogs), timeout=3000)
    assert panel._correction_enabled.isChecked() is False


@pytest.mark.gui
def test_outdated_guard_result_for_a_replaced_model_is_ignored(qtbot, monkeypatch) -> None:
    """
    Given  a requirement check for model X that is still running
    When   the user switches proofreading to model Y before it reports "X is missing"
    Then   the late answer neither unticks the box nor opens the guard dialog
    """
    import threading  # noqa: PLC0415

    from teachers_teammate.gui._dependency_guard_dialog import DependencyGuardDialog  # noqa: PLC0415

    release = threading.Event()
    started = threading.Event()
    dialogs: list[object] = []

    class _SlowService(_GuardService):
        def check_stage_requirements(self, config, stage: str):
            started.set()
            assert release.wait(timeout=5), "test never released the check"
            return super().check_stage_requirements(config, stage)

    monkeypatch.setattr(DependencyGuardDialog, "exec", lambda self: dialogs.append(self))
    panel = make_config_panel(_SlowService())
    qtbot.addWidget(panel)
    panel.update_settings({"correction_provider": "ollama", "correction_model": "model-x"})
    panel._correction_enabled.setChecked(False)
    panel._correction_enabled.setChecked(True)
    assert started.wait(timeout=3)

    panel.update_settings({"correction_model": "model-y"})
    release.set()
    drain(qtbot)  # the outdated result was delivered by now

    assert dialogs == []
    assert panel._correction_enabled.isChecked() is True


@pytest.mark.gui
def test_only_the_latest_guard_check_of_a_stage_counts(qtbot, monkeypatch) -> None:
    """
    Given  proofreading was ticked twice, so two checks are in flight
    When   the first (outdated) one finds a problem and the second one finds none
    Then   no dialog is shown and the box stays ticked
    """
    import threading  # noqa: PLC0415

    from teachers_teammate.domain.requirements import (  # noqa: PLC0415
        IssueKind,
        RequirementIssue,
    )
    from teachers_teammate.gui._dependency_guard_dialog import DependencyGuardDialog  # noqa: PLC0415
    from teachers_teammate.gui._stage_guard import StageGuard  # noqa: PLC0415

    gates = [threading.Event(), threading.Event()]
    answers = [[RequirementIssue(IssueKind.MODEL_MISSING)], []]
    calls = {"n": 0}
    lock = threading.Lock()
    dialogs: list[object] = []
    counted: list[object] = []
    on_result = StageGuard._on_result

    def recording(self, config, stage, result, error) -> None:
        counted.append(result)
        on_result(self, config, stage, result, error)

    class _Service(_GuardService):
        def check_stage_requirements(self, config, stage: str):
            with lock:
                index = calls["n"]
                calls["n"] += 1
            assert gates[index].wait(timeout=5), "test never released the check"
            return answers[index]

    monkeypatch.setattr(DependencyGuardDialog, "exec", lambda self: dialogs.append(self))
    monkeypatch.setattr(StageGuard, "_on_result", recording)
    panel = make_config_panel(_Service())
    qtbot.addWidget(panel)
    panel._correction_enabled.setChecked(False)
    panel._correction_enabled.setChecked(True)
    qtbot.waitUntil(lambda: calls["n"] == 1, timeout=3000)
    panel._correction_enabled.setChecked(False)
    panel._correction_enabled.setChecked(True)
    qtbot.waitUntil(lambda: calls["n"] == 2, timeout=3000)

    gates[1].set()
    qtbot.waitUntil(lambda: any(result is answers[1] for result in counted), timeout=3000)
    gates[0].set()  # the outdated check reports last
    drain(qtbot)

    assert not any(result is answers[0] for result in counted)
    assert dialogs == []
    assert panel._correction_enabled.isChecked() is True


@pytest.mark.gui
def test_config_panel_to_config_applies_preprocess_and_pdf_settings(qtbot, tmp_path: Path) -> None:
    """
    Given  a ConfigPanel whose settings choose "Original page", 150 DPI and the "never" PDF text
           layer
    When   to_config() is called
    Then   the OcrConfig carries those values instead of the defaults
    """
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    panel = make_config_panel()
    qtbot.addWidget(panel)
    panel.set_input_dir(str(input_dir))
    panel.update_settings(
        {
            "preprocess_method": "none",
            "pdf_render_dpi": 150,
            "pdf_text_layer": "never",
        }
    )

    ocr = panel.values.to_config().ocr

    assert ocr.preprocess_method == "none"
    assert ocr.pdf_render_dpi == 150
    assert ocr.pdf_text_layer == "never"


@pytest.mark.gui
def test_a_method_of_the_old_preparation_in_the_settings_reads_as_automatic(
    qtbot, tmp_path: Path
) -> None:
    """
    Given  a settings dict that names a method of the old preparation, and keys of its switches
    When   load_from_dict() and then to_config() are called
    Then   the method is "auto", and the switch keys neither appear in to_dict() nor fail
    """
    panel = make_config_panel()
    qtbot.addWidget(panel)
    panel.set_input_dir(str(tmp_path))

    panel.load_from_dict(
        {"preprocess_method": "clahe", "preprocess_dewarp": False, "preprocess_gamma": True}
    )

    assert panel.values.to_config().ocr.preprocess_method == "auto"
    assert panel.values.to_dict()["preprocess_method"] == "auto"
    assert not any(
        key.startswith("preprocess_") and key != "preprocess_method"
        for key in panel.values.to_dict()
    )


def test_load_from_dict_restores_advanced_ocr_settings(qtbot, tmp_path: Path) -> None:
    """
    Given  a settings dict (as read from ocr.toml) with the PDF text layer, render DPI,
           provider and image preparation set
    When   load_from_dict() and then to_config() are called
    Then   the OcrConfig carries those values instead of falling back to the defaults
    """
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    panel = make_config_panel()
    qtbot.addWidget(panel)
    panel.set_input_dir(str(input_dir))

    panel.load_from_dict(
        {
            "pdf_text_layer": "Never",
            "pdf_render_dpi": 150,
            "preprocess_method": "none",
        }
    )

    ocr = panel.values.to_config().ocr
    assert ocr.pdf_text_layer == "never"
    assert ocr.pdf_render_dpi == 150
    assert ocr.preprocess_method == "none"
    assert panel.values.to_dict()["pdf_text_layer"] == "never"


class _FlowService(_GuardService):
    """Reports online proofreading, with names hidden only when the "Remove personal info" box is ticked.

    The panel asks for every step once (``describe_steps``) and narrows it to the ticked ones.
    """

    def check_stage_requirements(self, config, stage: str):
        _ = config, stage
        return []  # nothing missing, so ticking a box never opens a dialog

    def describe_steps(self, config):
        from teachers_teammate.domain.data_location import (  # noqa: PLC0415
            DataFlow,
            DataFlowStage,
            DataLocation,
            StageLocation,
        )

        here = StageLocation(DataLocation.THIS_COMPUTER, "Ollama")
        cloud = StageLocation(DataLocation.ONLINE, "OpenAI")
        return DataFlow(
            (
                DataFlowStage("ocr", here, "page images"),
                DataFlowStage("correction", cloud, "text", config.anonymizer.enabled),
            )
        )


@pytest.mark.gui
@pytest.mark.criterion("See_Where_Each_Step_Runs_Box_Names_The_Least_Private_Step")
def test_summary_follows_the_step_3_checkbox(qtbot) -> None:
    """
    Given  a panel whose proofreading is online
    When   "Remove personal info" is ticked
    Then   the summary no longer advises hiding names and says only anonymized text leaves
    """
    panel = make_config_panel(_FlowService())
    qtbot.addWidget(panel)
    panel._correction_enabled.setChecked(True)
    assert privacy_text.REMOVE_PERSONAL_INFO in panel._data_flow_summary._body.text()

    panel._anonymization_enabled.setChecked(True)
    drain(qtbot)  # the step check it started has ended

    assert privacy_text.REMOVE_PERSONAL_INFO not in panel._data_flow_summary._body.text()
    assert (
        privacy_text.level_text(PrivacyLevel.ANON_NON_EU) in panel._data_flow_summary._body.text()
    )


class _StepsService(_FlowService):
    """Answers ``describe_steps`` with proofreading and review at an EU service."""

    def describe_steps(self, config):
        from teachers_teammate.domain.data_location import (  # noqa: PLC0415
            DataFlow,
            DataFlowStage,
            DataLocation,
            DataRegion,
            StageLocation,
        )

        here = StageLocation(DataLocation.THIS_COMPUTER, "Ollama")
        eu = StageLocation(DataLocation.ONLINE, "Mistral (EU)", region=DataRegion.EU)
        hidden = config.anonymizer.enabled
        return DataFlow(
            (
                DataFlowStage("ocr", here, "page images"),
                DataFlowStage(
                    "anonymization",
                    here,
                    "text",
                    personal_info_hidden=hidden,
                    detail="On (spaCy de)" if hidden else "Off",
                    languages=("de",) if hidden else (),
                ),
                DataFlowStage("correction", eu, "text"),
                DataFlowStage("evaluation", eu, "text"),
            )
        )


class _TwoLanguageStepsService(_StepsService):
    """Answers ``describe_steps`` with name removal in German and English."""

    def describe_steps(self, config):
        from teachers_teammate.domain.data_location import DataFlow  # noqa: PLC0415

        flow = super().describe_steps(config)
        return DataFlow(
            tuple(
                dataclasses.replace(stage, languages=("de", "en"))
                if stage.stage == "anonymization"
                else stage
                for stage in flow.stages
            )
        )


_MISTRAL = {
    "ocr_model": "qwen2.5vl:7b",
    "correction_provider": "mistral_eu",
    "correction_model": "mistral-small-latest",
    "evaluate_provider": "mistral_eu",
    "evaluate_model": "mistral-small-latest",
}


@pytest.mark.gui
def test_every_step_shows_what_it_uses(qtbot) -> None:
    """
    Given  proofreading and review at Mistral (EU), text recognition with a local model and
           name removal on
    When   the panel shows its data flow
    Then   each step has a line with its model and place, and name removal says what it does
    """
    panel = make_config_panel(_StepsService())
    qtbot.addWidget(panel)

    panel.update_settings(_MISTRAL)
    panel._anonymization_enabled.setChecked(True)
    drain(qtbot)  # the step check it started has ended

    assert "qwen2.5vl:7b" in panel._ocr_uses.text()
    assert "this computer" not in panel._ocr_uses.text()  # the place is not repeated
    assert (
        privacy_text.NAMES_IN_LANGUAGES.format(languages="German")
        in panel._anonymization_uses.text()
    )
    assert "mistral-small-latest · Mistral (EU) · EU" in panel._correction_uses.text()
    assert privacy_text.SAME_MODEL_AS_PROOFREADING in panel._evaluation_uses.text()


@pytest.mark.gui
def test_the_name_removal_line_is_hidden_while_it_is_off(qtbot) -> None:
    """
    Given  the main window with "Remove personal info" unticked
    When   the data flow is shown
    Then   the line under the step is hidden instead of repeating "Off"
    """
    panel = make_config_panel(_StepsService())
    qtbot.addWidget(panel)

    panel.update_settings(_MISTRAL)

    assert panel._anonymization_uses.text() == ""
    assert not panel._anonymization_uses.isVisible()


@pytest.mark.gui
def test_the_name_removal_line_names_the_languages(qtbot) -> None:
    """
    Given  name removal on with a German and an English model
    When   the data flow is shown
    Then   the line names both languages and says neither "spaCy" nor "On"
    """
    panel = make_config_panel(_TwoLanguageStepsService())
    qtbot.addWidget(panel)

    panel.update_settings(_MISTRAL)
    panel._anonymization_enabled.setChecked(True)
    drain(qtbot)  # the step check it started has ended

    line = panel._anonymization_uses.text()
    assert privacy_text.NAMES_IN_LANGUAGES.format(languages="German and English") in line
    assert "spaCy" not in line
    assert "On (" not in line


@pytest.mark.gui
def test_a_program_engine_is_named_by_the_engine_not_by_the_ollama_model(qtbot) -> None:
    """
    Given  the built-in reader chosen as the engine, while the saved model is still an Ollama tag
    When   the panel shows what text recognition uses
    Then   the line does not name the Ollama model, which is not what is used
    """
    panel = make_config_panel(_StepsService())
    qtbot.addWidget(panel)

    panel.update_settings({**_MISTRAL, "ocr_engine": "ppocr"})

    assert "qwen2.5vl:7b" not in panel._ocr_uses.text()
    assert "Ollama" in panel._ocr_uses.text()


@pytest.mark.gui
@pytest.mark.parametrize(
    ("engine", "replacement"),
    [("tesseract", "ppocr"), ("paddleocr", "ppocr"), ("openai", "ollama")],
)
def test_a_replaced_engine_in_a_settings_dict_is_taken_over_quietly(
    qtbot, engine: str, replacement: str
) -> None:
    """
    Given  a settings dict that names a removed local engine or an online one
    When   the panel takes it over
    Then   it holds the local engine that replaces it and says nothing: the loader reports the
           replacement, so the window shows it once (see test_config.py)
    """
    panel = make_config_panel(_StepsService())
    qtbot.addWidget(panel)

    panel.load_from_dict({**_MISTRAL, "ocr_engine": engine})

    assert panel.values["ocr_engine"] == replacement


@pytest.mark.gui
@pytest.mark.criterion("Multi_Provider_Stage_Configuration_Each_Step_Names_Its_Model")
def test_the_review_line_names_its_own_model_when_it_differs(qtbot) -> None:
    """
    Given  a review model that is not the proofreading model
    When   the panel shows its data flow
    Then   the review line names its model instead of "Same model as proofreading"
    """
    panel = make_config_panel(_StepsService())
    qtbot.addWidget(panel)

    panel.update_settings({**_MISTRAL, "evaluate_model": "mistral-large-latest"})

    assert "mistral-large-latest · Mistral (EU) · EU" in panel._evaluation_uses.text()
    assert "Same model" not in panel._evaluation_uses.text()


@pytest.mark.gui
def test_an_unticked_step_keeps_its_line_in_grey(qtbot) -> None:
    """
    Given  proofreading ticked with its line in colour
    When   "Proofread" is unticked
    Then   the line still names the model, now in grey, and the review line follows
    """
    panel = make_config_panel(_StepsService())
    qtbot.addWidget(panel)
    panel.update_settings(_MISTRAL)
    panel._evaluation_enabled.setChecked(True)
    assert _theme.MUTED not in panel._correction_uses.text()

    panel._correction_enabled.setChecked(False)
    drain(qtbot)  # the step check it started has ended

    assert "mistral-small-latest" in panel._correction_uses.text()
    assert _theme.MUTED in panel._correction_uses.text()
    assert (
        _theme.MUTED in panel._evaluation_uses.text()
    )  # the review cannot run without proofreading


@pytest.mark.gui
@pytest.mark.parametrize(
    ("line", "focus"),
    [("_ocr_uses", "ocr"), ("_correction_uses", "proofreading"), ("_evaluation_uses", "review")],
)
def test_change_opens_ai_models_on_that_step(qtbot, line, focus) -> None:
    """
    Given  the lines under the steps
    When   "change…" is clicked on one of them
    Then   the panel asks for the AI models page, focused on that step
    """
    panel = make_config_panel()
    qtbot.addWidget(panel)
    requests: list[tuple[object, str, list[InstallItem]]] = []
    panel.open_settings_requested.connect(lambda *args: requests.append(args))

    getattr(panel, line).change_link.linkActivated.emit("change")

    assert requests == [(SettingsPage.AI_MODELS, focus, [])]


@pytest.mark.gui
def test_name_removal_has_no_change_link(qtbot) -> None:
    """
    Given  the line under "Remove personal info"
    When   the panel is built
    Then   it has no "change…" link: that step has its "Rules…" button instead
    """
    panel = make_config_panel()
    qtbot.addWidget(panel)

    assert panel._anonymization_uses.change_link.isHidden()


@pytest.mark.gui
def test_the_model_name_is_not_part_of_what_the_teacher_confirmed(qtbot) -> None:
    """
    Given  an online step the teacher confirmed once ("don't ask again")
    When   another model of the same service is chosen
    Then   the data flow keeps the same fingerprint, so the answer stays valid
    """
    panel = make_config_panel(_StepsService())
    qtbot.addWidget(panel)
    panel.update_settings(_MISTRAL)
    before = panel.data_flow().fingerprint

    panel.update_settings({"correction_model": "mistral-large-latest"})

    assert panel.data_flow().fingerprint == before


class _FlowServiceMissingPrivacy(_FlowService):
    """Like :class:`_FlowService`, but the privacy add-on is missing."""

    def check_stage_requirements(self, config, stage: str):
        from teachers_teammate.domain.requirements import (  # noqa: PLC0415
            IssueKind,
            RequirementIssue,
        )

        _ = config
        if stage != "anonymizer":
            return []  # only hiding names needs the missing add-on
        return [
            RequirementIssue(
                IssueKind.NAME_DETECTION_MISSING,
                models=("de_core_news_sm",),
            )
        ]


@pytest.mark.gui
def test_summary_follows_a_stage_the_guard_unticked(qtbot, monkeypatch) -> None:
    """
    Given  online proofreading and a missing privacy add-on
    When   "Remove personal info" is ticked and the requirement check unticks it again
    Then   the summary shows the unhidden state again and advises hiding names
    """
    from teachers_teammate.gui._dependency_guard_dialog import DependencyGuardDialog  # noqa: PLC0415

    monkeypatch.setattr(DependencyGuardDialog, "exec", lambda self: 0)
    panel = make_config_panel(_FlowServiceMissingPrivacy())
    qtbot.addWidget(panel)
    panel._correction_enabled.setChecked(True)

    panel._anonymization_enabled.setChecked(True)
    qtbot.waitUntil(lambda: not panel._anonymization_enabled.isChecked(), timeout=3000)

    assert privacy_text.REMOVE_PERSONAL_INFO in panel._data_flow_summary._body.text()


@pytest.mark.gui
def test_summary_refreshes_after_settings_dialog_changes(qtbot) -> None:
    """
    Given  a panel showing its data flow
    When   the settings dialog hands back new values
    Then   the summary is rendered again from the live settings
    """
    calls: list[int] = []

    class _CountingService(_FlowService):
        """Counts how often the panel renders the data flow."""

        def describe_steps(self, config):
            calls.append(1)
            return super().describe_steps(config)

    panel = make_config_panel(_CountingService())
    qtbot.addWidget(panel)
    calls.clear()  # building the panel renders it once

    panel.update_settings({"correction_provider": "openai"})

    assert calls == [1]


@pytest.mark.gui
def test_loading_settings_renders_the_summary_once(qtbot) -> None:
    """
    Given  a panel showing its data flow
    When   saved settings that flip several checkboxes are loaded
    Then   the summary is rendered once, from the final settings, not once per checkbox
    """
    calls: list[int] = []

    class _CountingService(_FlowService):
        """Counts how often the panel renders the data flow."""

        def describe_steps(self, config):
            calls.append(1)
            return super().describe_steps(config)

    panel = make_config_panel(_CountingService())
    qtbot.addWidget(panel)
    calls.clear()  # building the panel renders it once

    panel.load_from_dict(
        {
            "correction_enabled": True,
            "evaluation_enabled": True,
            "anonymization_enabled": True,
        }
    )

    assert calls == [1]


@pytest.mark.gui
def test_saved_online_ocr_engine_falls_back_to_the_local_default(qtbot) -> None:
    """
    Given  saved settings from an older version with an online OCR engine
    When   they are loaded into the panel
    Then   the engine is the local default
    """
    panel = make_config_panel()
    qtbot.addWidget(panel)

    panel.load_from_dict({"ocr_engine": "langchain", "ocr_provider": "openai"})

    assert panel.values["ocr_engine"] == "ollama"
    assert "ocr_provider" not in panel.values.to_dict()


@pytest.mark.gui
def test_config_panel_language_change_keeps_the_notes(qtbot) -> None:
    """
    Given  a ConfigPanel with notes for the AI
    When   the document language is changed
    Then   the notes stay — they are the teacher's own words, not a language preset
    """
    panel = make_config_panel()
    qtbot.addWidget(panel)

    panel.values.set_correction_notes("Year 9, second foreign language.")
    panel._language.setCurrentText("German")

    assert panel.values.get_correction_notes() == "Year 9, second foreign language."


@pytest.mark.gui
def test_config_panel_round_trips_the_notes(qtbot) -> None:
    """
    Given  notes for the AI typed into the panel
    When   they are saved with to_dict() and loaded into a new panel
    Then   the notes reach the Config the pipeline uses
    """
    panel = make_config_panel()
    qtbot.addWidget(panel)
    panel.values.set_correction_notes("Ignore missing capital letters in headings.")

    saved = panel.values.to_dict()
    other = make_config_panel()
    qtbot.addWidget(other)
    other.load_from_dict(saved)

    assert (
        other.values.to_config().proofreading.notes == "Ignore missing capital letters in headings."
    )


@pytest.mark.gui
def test_config_panel_cuts_notes_longer_than_the_limit(qtbot) -> None:
    """
    Given  notes longer than the limit the request may carry
    When   they are set on the panel
    Then   they are cut to the limit
    """
    from teachers_teammate.domain.correction_prompts import NOTES_LIMIT  # noqa: PLC0415

    panel = make_config_panel()
    qtbot.addWidget(panel)

    panel.values.set_correction_notes("x" * (NOTES_LIMIT + 40))

    assert len(panel.values.get_correction_notes()) == NOTES_LIMIT


@pytest.mark.gui
def test_config_panel_ignores_the_removed_proofreading_keys(qtbot) -> None:
    """
    Given  saved settings from a version that still had a prompt and answer formats
    When   load_from_dict() applies them
    Then   the notes stay empty and the removed keys are not written again
    """
    panel = make_config_panel()
    qtbot.addWidget(panel)

    panel.load_from_dict(
        {
            "language": "German",
            "correction_prompt": "Fix my students' homework at {level}.",
            "answer_format_review": "R",
            "answer_format_text": "T",
            "answer_format_version": 2,
        }
    )

    assert panel.values.get_correction_notes() == ""
    saved = panel.values.to_dict()
    assert "correction_prompt" not in saved
    assert "answer_format_review" not in saved


@pytest.mark.gui
@pytest.mark.criterion("Privacy_Preview_Diff_Uses_A_Runs_Settings")
def test_lookup_config_carries_the_anonymizer_rules_and_instructions(qtbot) -> None:
    """
    Given  a panel with an own extra model, no regex patterns and a custom prompt
    When   lookup_config() is read (the "What is sent" dialog and the status box use it)
    Then   the config holds those settings instead of the defaults
    """
    panel = make_config_panel()
    qtbot.addWidget(panel)
    panel.update_settings(
        {
            "anonymizer_primary_model": "de_core_news_sm",
            "anonymizer_secondary_model": None,
            "anonymizer_patterns": [],
            "explanation_language": "German",
        }
    )
    panel.values.set_correction_notes("Mein eigener Auftrag.")

    config = panel.values.lookup_config()

    assert config.anonymizer.primary_model == "de_core_news_sm"
    assert config.anonymizer.secondary_model == "none"
    assert config.anonymizer.patterns == ()
    assert config.proofreading.notes == "Mein eigener Auftrag."
    assert config.proofreading.explanation_language == "German"


@pytest.mark.gui
def test_changing_the_document_language_refreshes_the_data_flow(qtbot) -> None:
    """
    Given  the panel
    When   the document language changes
    Then   the data flow is described again and announced (models and availability depend on it)
    """
    panel = make_config_panel()
    qtbot.addWidget(panel)
    announced: list[object] = []
    panel.data_flow_changed.connect(announced.append)

    panel._language.setCurrentText("German")

    assert announced


# ── Step 6: Results ───────────────────────────────────────────────────────────


@pytest.mark.gui
def test_results_step_shows_and_saves_the_output_choices(qtbot, tmp_path: Path) -> None:
    """
    Given  saved settings with an output folder, Word in "comments" layout and text files
    When   they are loaded into the panel, then the user unticks Word and ticks anonymized text
    Then   the Results step shows them, and to_dict() / load_from_dict() round-trip the change
           with the same keys as the old Output Settings dialog
    """
    panel = make_config_panel()
    qtbot.addWidget(panel)
    panel.load_from_dict(
        {
            "output": str(tmp_path),
            "docx_enabled": True,
            "docx_format": "comments",
            "text_enabled": True,
            "text_anonymized_enabled": False,
        }
    )

    assert panel.results._output_dir.text() == str(tmp_path)
    assert panel.results._docx_enabled.isChecked()
    assert panel.results._docx_format.currentText() == "comments"
    assert panel.results._text_enabled.isChecked()
    assert panel.results._text_mode.currentText() == "as written"

    panel.results._docx_enabled.setChecked(False)
    panel.results._text_mode.setCurrentText("anonymized")
    saved = panel.values.to_dict()

    assert saved["output"] == str(tmp_path)
    assert saved["docx_enabled"] is False
    assert saved["docx_format"] == "comments"
    assert saved["text_enabled"] is False
    assert saved["text_anonymized_enabled"] is True

    reloaded = make_config_panel()
    qtbot.addWidget(reloaded)
    reloaded.load_from_dict(saved)
    assert not reloaded.results._docx_enabled.isChecked()
    assert reloaded.results._text_mode.currentText() == "anonymized"
    assert reloaded.values.get_output_dir() == str(tmp_path)


@pytest.mark.gui
@pytest.mark.parametrize(
    ("as_written", "anonymized", "mode"),
    [
        (False, False, "as written"),
        (True, False, "as written"),
        (False, True, "anonymized"),
        (True, True, "anonymized"),
    ],
)
@pytest.mark.criterion("Text_File_Export_As_Written_Or_Anonymized")
def test_the_text_file_row_round_trips_all_four_key_combinations(
    qtbot, as_written: bool, anonymized: bool, mode: str
) -> None:
    """
    Given  saved settings with each combination of the two text-file keys
    When   they are loaded into the panel and read back
    Then   the checkbox and the choice show them, to_dict() writes the same two keys, and the
           run writes one text file: with both on, the anonymized one
    """
    panel = make_config_panel()
    qtbot.addWidget(panel)
    panel.load_from_dict({"text_enabled": as_written, "text_anonymized_enabled": anonymized})

    assert panel.results._text_enabled.isChecked() is (as_written or anonymized)
    assert panel.results._text_mode.currentText() == mode

    saved = panel.values.to_dict()
    assert saved["text_enabled"] is as_written
    assert saved["text_anonymized_enabled"] is anonymized
    config = panel.values.lookup_config()
    assert config.output.text_enabled is (as_written and not anonymized)
    assert config.output.text_anonymized_enabled is anonymized


@pytest.mark.gui
def test_unticking_the_text_file_keeps_the_choice_for_next_time(qtbot) -> None:
    """
    Given  the text file ticked with "anonymized" chosen
    When   the checkbox is unticked
    Then   both keys are off, the choice stays "anonymized" and the choice is disabled
    """
    panel = make_config_panel()
    qtbot.addWidget(panel)
    panel.results._text_enabled.setChecked(True)
    panel.results._text_mode.setCurrentText("anonymized")

    panel.results._text_enabled.setChecked(False)

    assert panel.results._text_mode.currentText() == "anonymized"
    assert not panel.results._text_mode.isEnabled()
    assert panel.values["text_enabled"] is False
    assert panel.values["text_anonymized_enabled"] is False


@pytest.mark.gui
def test_word_layout_is_only_enabled_while_word_is_ticked(qtbot) -> None:
    """
    Given  the Results step with Word documents ticked
    When   Word is unticked and ticked again
    Then   the layout choice is disabled while Word is off and enabled again with it
    """
    panel = make_config_panel()
    qtbot.addWidget(panel)
    panel.results._docx_enabled.setChecked(True)
    assert panel.results._docx_format.isEnabled()

    panel.results._docx_enabled.setChecked(False)
    assert not panel.results._docx_format.isEnabled()

    panel.results._docx_enabled.setChecked(True)
    assert panel.results._docx_format.isEnabled()


@pytest.mark.gui
def test_changing_the_results_step_tells_the_main_window(
    qtbot, tmp_path: Path, monkeypatch
) -> None:
    """
    Given  the Results step
    When   the user chooses another folder or ticks text files
    Then   results_changed is emitted each time and the settings hold the new values;
           loading saved settings emits nothing
    """
    from teachers_teammate.gui import _dialogs  # noqa: PLC0415

    panel = make_config_panel()
    qtbot.addWidget(panel)
    changes: list[bool] = []
    panel.results_changed.connect(lambda: changes.append(True))

    panel.load_from_dict({"output": str(tmp_path / "loaded"), "text_enabled": False})
    assert changes == []

    monkeypatch.setattr(_dialogs, "pick_folder", lambda *_a, **_k: tmp_path / "chosen")
    panel.results._output_browse.click()
    assert changes == [True]
    assert panel.values.get_output_dir() == str(tmp_path / "chosen")

    panel.results._output_browse.click()  # the same folder again: nothing changed
    assert changes == [True]

    panel.results._text_enabled.setChecked(True)
    assert changes == [True, True]
    assert panel.values["text_enabled"] is True


@pytest.mark.gui
def test_text_files_without_a_folder_turn_the_hint_orange(qtbot) -> None:
    """
    Given  the Results step without an output folder
    When   text files are ticked
    Then   the hint that text files need a folder is shown as a warning
    """
    panel = make_config_panel()
    qtbot.addWidget(panel)
    panel.update_settings({"output": ""})
    assert panel.results._text_hint.property("role") == _theme.Role.NOTE
    assert panel.results._text_hint.property("tone") == _theme.Tone.MUTED

    panel.results._text_enabled.setChecked(True)

    assert panel.results._text_hint.property("tone") == _theme.Tone.WARNING


@pytest.mark.gui
def test_settings_from_the_settings_window_reach_the_results_step(qtbot, tmp_path: Path) -> None:
    """
    Given  the panel
    When   update_settings() brings another output folder and Word layout (e.g. Restore defaults)
    Then   the Results step shows them without reporting a user change
    """
    panel = make_config_panel()
    qtbot.addWidget(panel)
    changes: list[bool] = []
    panel.results_changed.connect(lambda: changes.append(True))

    panel.update_settings({"output": str(tmp_path), "docx_format": "comments"})

    assert panel.results._output_dir.text() == str(tmp_path)
    assert panel.results._docx_format.currentText() == "comments"
    assert changes == []


# ── The proofreading options dialog ───────────────────────────────────────────


@pytest.mark.gui
def test_proofreading_dialog_returns_the_explanation_options(qtbot) -> None:
    """
    Given  the proofreading options opened with German explanations and reviews
    When   the user picks "Same as the text" and ticks "Corrections only"
    Then   option_values() returns explanation_language "" and correction_output "text"
    """
    from teachers_teammate.gui._config_panel import _ProofreadingDialog  # noqa: PLC0415

    dlg = _ProofreadingDialog(
        "Proofreading",
        "",
        lambda corrections_only: (),
        explanations=("German", "review"),
        skip_task_text=False,
    )
    qtbot.addWidget(dlg)
    assert dlg._explanation_language.currentText() == "German"
    assert not dlg._corrections_only.isChecked()
    assert dlg.option_values() == {
        "explanation_language": "German",
        "correction_output": "review",
        "skip_task_text": False,
    }

    dlg._explanation_language.setCurrentIndex(
        dlg._explanation_language.findText(win_text.SAME_AS_TEXT)
    )
    dlg._corrections_only.setChecked(True)

    assert dlg.option_values() == {
        "explanation_language": "",
        "correction_output": "text",
        "skip_task_text": False,
    }


@pytest.mark.gui
def test_review_instructions_have_no_explanation_options(qtbot) -> None:
    """
    Given  the content review instructions dialog (no explanation options)
    When   it is shown
    Then   there is no Explanations group and no notes box
    """
    from teachers_teammate.gui._config_panel import _PromptDialog  # noqa: PLC0415

    dlg = _PromptDialog("Content Review", "")
    qtbot.addWidget(dlg)

    assert not hasattr(dlg, "_explanation_language")
    assert not hasattr(dlg, "option_values")
    assert not hasattr(dlg, "_notes")


@pytest.mark.gui
@pytest.mark.parametrize("button", ["_correction_prompt_btn", "_evaluation_prompt_btn"])
def test_confirming_an_instructions_dialog_tells_the_main_window(
    qtbot, monkeypatch, button
) -> None:
    """
    Given  the panel, so the main window can save what an Options dialog changed
    When   the proofreading or the content review dialog is accepted, or cancelled
    Then   instructions_changed is emitted only for the accepted one
    """
    from PySide6.QtWidgets import QDialog  # noqa: PLC0415

    from teachers_teammate.gui._config_panel import (  # noqa: PLC0415
        _ProofreadingDialog,
        _PromptDialog,
    )

    answers = [QDialog.DialogCode.Rejected, QDialog.DialogCode.Accepted]
    monkeypatch.setattr(_ProofreadingDialog, "exec", lambda self: answers.pop(0))
    monkeypatch.setattr(_PromptDialog, "exec", lambda self: answers.pop(0))
    panel = make_config_panel()
    qtbot.addWidget(panel)
    emitted: list[bool] = []
    panel.instructions_changed.connect(lambda: emitted.append(True))

    getattr(panel, button).click()
    assert emitted == []
    getattr(panel, button).click()

    assert emitted == [True]


@pytest.mark.gui
def test_accepting_the_proofreading_options_saves_the_notes_and_explanations(
    qtbot, monkeypatch
) -> None:
    """
    Given  the panel with explanations in French
    When   the proofreading options are accepted with notes and "Corrections only" ticked
    Then   the panel's settings hold the notes, correction_output "text" and the French language
    """
    from PySide6.QtWidgets import QDialog  # noqa: PLC0415

    from teachers_teammate.gui._config_panel import _ProofreadingDialog  # noqa: PLC0415

    def accept_with_notes(dlg: _ProofreadingDialog) -> QDialog.DialogCode:
        dlg._notes.setPlainText("Year 9, second foreign language.")
        dlg._corrections_only.setChecked(True)
        return QDialog.DialogCode.Accepted

    monkeypatch.setattr(_ProofreadingDialog, "exec", accept_with_notes)
    panel = make_config_panel()
    qtbot.addWidget(panel)
    panel.update_settings({"explanation_language": "French", "correction_output": "review"})

    panel._correction_prompt_btn.click()

    settings = dict(panel.values)
    assert settings["correction_notes"] == "Year 9, second foreign language."
    assert settings["correction_output"] == "text"
    assert settings["explanation_language"] == "French"


@pytest.mark.gui
def test_both_path_rows_are_read_only(qtbot) -> None:
    """
    Given  the Documents step and the Results step
    When   their rows are inspected
    Then   both are PathRows and neither field can be typed into
    """
    from teachers_teammate.gui._path_row import PathRow  # noqa: PLC0415

    panel = make_config_panel()
    qtbot.addWidget(panel)

    assert isinstance(panel._selection.row, PathRow)
    assert isinstance(panel.results._output_row, PathRow)
    assert panel._selection.row.field().isReadOnly()
    assert panel.results._output_row.field().isReadOnly()


@pytest.mark.gui
def test_the_pickers_pass_the_panel_and_the_results_start_next_to_the_documents(
    qtbot, tmp_path: Path, monkeypatch
) -> None:
    """
    Given  a panel with a documents folder chosen
    When   the documents pickers and the results picker are used
    Then   each dialog's parent is the panel, and the results picker starts in the folder
           above the documents
    """
    from teachers_teammate.gui import _dialogs  # noqa: PLC0415

    docs = tmp_path / "Klasse 7b"
    docs.mkdir()
    calls: list[tuple[str, object, str]] = []

    def pick_folder(parent, prompt):
        calls.append(("folder", parent, prompt.start))
        return docs

    def pick_files(parent, prompt):
        calls.append(("files", parent, prompt.start))
        return []

    monkeypatch.setattr(_dialogs, "pick_folder", pick_folder)
    monkeypatch.setattr(_dialogs, "pick_files", pick_files)

    panel = make_config_panel()
    qtbot.addWidget(panel)

    panel._selection.folder_button.click()
    panel._selection.files_button.click()
    panel.results._output_browse.click()

    assert [c[0] for c in calls] == ["folder", "files", "folder"]
    assert all(c[1] is panel for c in calls)
    assert calls[2][2] == str(tmp_path)


@pytest.mark.gui
def test_a_file_selection_shows_how_many_files_were_picked(qtbot, tmp_path: Path) -> None:
    """
    Given  the Documents step
    When   three individual files are chosen
    Then   the field reads "3 files from <folder>" and the tooltip lists the names
    """
    docs = tmp_path / "Klasse 7b"
    docs.mkdir()
    files = [docs / f"{n}.pdf" for n in ("a", "b", "c")]
    for path in files:
        path.touch()

    panel = make_config_panel()
    qtbot.addWidget(panel)
    panel.set_selected_files(files)

    assert panel._selection.row.text() == f"3 files from {docs}"
    assert "a.pdf" in panel._selection.row.field().toolTip()


@pytest.mark.gui
def test_a_long_file_selection_lists_twenty_names_and_counts_the_rest(
    qtbot, tmp_path: Path
) -> None:
    """
    Given  the Documents step
    When   25 individual files are chosen
    Then   the tooltip lists twenty names and ends with how many more there are
    """
    files = [tmp_path / f"{n:02d}.pdf" for n in range(25)]
    for path in files:
        path.touch()

    panel = make_config_panel()
    qtbot.addWidget(panel)
    panel.set_selected_files(files)

    lines = panel._selection.row.field().toolTip().split("\n")
    assert len(lines) == 21
    assert lines[-1] == "… and 5 more"


@pytest.mark.gui
def test_the_output_folder_field_does_not_promise_a_blank_folder_works(qtbot) -> None:
    """
    Given  the Results step (a run with outputs but without a folder is refused)
    When   its folder field is empty
    Then   the placeholder asks for a folder instead of promising "save next to your documents"
    """
    panel = make_config_panel()
    qtbot.addWidget(panel)

    assert panel.results._output_dir.placeholderText() == win_text.RESULTS_PLACEHOLDER
    assert "next to your documents" not in panel.results._output_dir.placeholderText()


# ── "Recognize text" is a real step ──────────────────────────────────────────


@pytest.mark.gui
def test_recognize_text_is_a_ticked_checkbox_that_every_config_reports(qtbot, tmp_path) -> None:
    """
    Given  a fresh panel
    When   "Recognize text" is left ticked and then unticked
    Then   it is a checkbox, on by default, and the run config, the lookup config and the
           saved settings all follow it
    """
    from PySide6.QtWidgets import QCheckBox  # noqa: PLC0415

    input_dir = tmp_path / "in"
    input_dir.mkdir()
    panel = make_config_panel(_GuardService())
    qtbot.addWidget(panel)
    panel.set_input_dir(str(input_dir))
    assert isinstance(panel._recognition_enabled, QCheckBox)
    assert panel._recognition_enabled.isChecked() is True
    assert panel.values.to_config().recognition_enabled is True

    panel._recognition_enabled.setChecked(False)

    assert panel.values.to_config().recognition_enabled is False
    assert panel.values.lookup_config().recognition_enabled is False
    assert panel.values.to_dict()["recognition_enabled"] is False
    assert panel.recognition_enabled() is False


@pytest.mark.gui
def test_recognize_text_is_restored_from_saved_settings_and_reset_by_defaults(qtbot) -> None:
    """
    Given  saved settings that switched text recognition off
    When   they are loaded, and later the defaults are restored
    Then   the box is unticked after loading and ticked again after the reset
    """
    panel = make_config_panel()
    qtbot.addWidget(panel)

    panel.load_from_dict({"recognition_enabled": False})
    assert panel._recognition_enabled.isChecked() is False

    panel.restore_defaults()
    assert panel._recognition_enabled.isChecked() is True


@pytest.mark.gui
def test_switching_recognition_off_takes_it_out_of_the_data_flow_box(qtbot) -> None:
    """
    Given  a panel whose box lists text recognition (every step on this computer)
    When   "Recognize text" is unticked
    Then   the box no longer lists text recognition (no page is read), while the line under
           the step keeps naming what ticking it would use
    """
    panel = make_config_panel(_GuardService())
    qtbot.addWidget(panel)
    assert panel.data_flow() is not None
    assert panel.data_flow().stage(Stage.OCR) is not None

    panel._recognition_enabled.setChecked(False)

    assert panel.data_flow().stage(Stage.OCR) is None
    assert panel._ocr_uses.text() != ""


@pytest.mark.gui
def test_ticking_recognition_checks_the_engine_and_unticks_when_it_is_missing(
    qtbot, monkeypatch
) -> None:
    """
    Given  recognition switched off, and the recognition engine's model not downloaded
    When   "Recognize text" is ticked
    Then   the requirement guard unticks it again and explains why, like any other step
    """
    from teachers_teammate.domain.requirements import (  # noqa: PLC0415
        IssueKind,
        RequirementIssue,
    )
    from teachers_teammate.gui._dependency_guard_dialog import DependencyGuardDialog  # noqa: PLC0415

    dialogs: list[object] = []
    monkeypatch.setattr(DependencyGuardDialog, "exec", lambda self: dialogs.append(self))

    class _Service(_GuardService):
        def check_stage_requirements(self, config, stage: str):
            assert stage == "ocr"
            return [RequirementIssue(IssueKind.MODEL_MISSING, models=("qwen3-vl:8b",))]

    panel = make_config_panel(_Service())
    qtbot.addWidget(panel)
    panel._recognition_enabled.setChecked(False)

    panel._recognition_enabled.setChecked(True)
    qtbot.waitUntil(lambda: not panel._recognition_enabled.isChecked(), timeout=3000)

    assert len(dialogs) == 1
    assert panel.values.to_dict()["recognition_enabled"] is False


@pytest.mark.gui
def test_the_recognition_note_counts_skipped_scans_or_says_nothing_is_needed(qtbot) -> None:
    """
    Given  a panel
    When   the main window reports 3 scans while recognition is off, then a text-only queue
           while it is on, then neither
    Then   the note says "3 scans will be skipped", then "Not needed", then it is hidden
    """
    panel = make_config_panel()
    qtbot.addWidget(panel)
    panel.show()

    panel._recognition_enabled.setChecked(False)
    panel.show_recognition_note(skipped=3)
    assert panel._recognition_note.isVisible()
    assert run_text.scans_skipped_note(3) in panel._recognition_note.text()

    panel._recognition_enabled.setChecked(True)
    panel.show_recognition_note(not_needed=True)
    assert "Not needed" in panel._recognition_note.text()
    assert panel._recognition_note.isVisible()

    panel.show_recognition_note()
    assert not panel._recognition_note.isVisible()
