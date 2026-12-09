"""The privacy journey: a run whose text leaves this computer, and what the teacher is told.

The model the proofreading runs with carries a cloud tag, so ``classify_ollama`` makes that step
*online* while the server it talks to is a stand-in on this computer: the question a teacher sees
before a document leaves the machine is asked here, and nothing leaves the machine.  The two
documents are text files, so the run reads no page and needs no reader model.

The steps are a teacher's: they read where the proofreading runs, answer the question the first
time with *No* and the second time with *Don't ask again*, run again without being asked, open
what is sent for one file and hold it to the requests the stand-in received, take the answer back
in Settings, answer again and let *Restore defaults* forget it, hide the names, and read the log at
the end, after every step that touched a name.

The four steps after *Restore defaults* turn *Remove personal info* on.  The name model they need is the multilingual
one the gate hands in as a wheel (:data:`MODEL_VARIABLE`): it is unpacked into the walk's own
folder and put on the path, so the import system finds it the way it finds a model the Add-ons
page installed.  With it the run sends ``[PERSON_1]`` and ``[EMAIL_1]`` where the names, the
address and the number stand, and the stored text and the Word file hold them again.

The window is built here, not by the app's own entry, so the journey starts the app's log itself —
:func:`~teachers_teammate.infrastructure.logging_setup.start_logging` in the folder the walk runs
in — which is what makes the last step able to read it.
"""

from __future__ import annotations

try:  # Bazel and a checkout hold the walk's guards as a module of this package
    from tests.e2e._walk import (
        RUN_S,
        UI_S,
        Journey,
        ProofreadingSetup,
        Walk,
        _Failed,
        plain_words,
        write_text_settings,
    )
except ModuleNotFoundError:  # a bundle mounts them beside the script, and no folder joins sys.path
    from _walk import (  # ty: ignore[unresolved-import]
        RUN_S,
        UI_S,
        Journey,
        ProofreadingSetup,
        Walk,
        _Failed,
        plain_words,
        write_text_settings,
    )

import hashlib
import importlib
import importlib.util
from io import BytesIO
import os
from pathlib import Path
import sys
from typing import Any
import zipfile

from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QContextMenuEvent, QKeyEvent
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QListWidget,
    QMenu,
    QPushButton,
    QTextEdit,
)
from teachers_teammate.domain.data_location import (
    STAGE_ANONYMIZATION,
    DataFlow,
    DataFlowStage,
)
from teachers_teammate.domain.run_summary import RunStatus
from teachers_teammate.domain.stages import Stage
from teachers_teammate.gui import _handles
from teachers_teammate.gui._data_flow_summary import DataFlowSummary, UsesLine, level_tone
from teachers_teammate.gui._theme import Tone
from teachers_teammate.gui._what_is_sent_dialog import WhatIsSentDialog
from teachers_teammate.gui.settings import SettingsPage
from teachers_teammate.infrastructure.logging_setup import LOG_NAME, log_folder, start_logging
from teachers_teammate.texts import app as app_text
from teachers_teammate.texts import check as check_text
from teachers_teammate.texts import dialogs as dlg
from teachers_teammate.texts import main_window as win
from teachers_teammate.texts import privacy
from teachers_teammate.texts._types import StandardButton


#: The two documents, one text file each.
FIRST_NAME = "Erste Datei.txt"
SECOND_NAME = "Zweite Datei.txt"

#: What both documents hold and no line of the log may: a name, an address and a number.
NAME = "Alice Müller"
ADDRESS = "alice@example.com"
PHONE = "+49 30 123456"
PERSONAL = (NAME, ADDRESS, PHONE)

#: The part of the name a proofreading leaves as it is: the stand-in for the last word of a text
#: is the one the stand-in model changes, so the walk checks the first name separately.
FIRST_NAME_PART = "Alice"

#: The word the teacher hides from now on: one both letters hold and no name detection finds.
HIDE_WORD = "erreichen"

#: The multilingual name model: the environment variable the gate hands its wheel in by, and the
#: name the import system must answer to once it is unpacked.
MODEL_VARIABLE = "SPACY_XX_ENT_WIKI_SM"
MODEL_NAME = "xx_ent_wiki_sm"

#: The digest of that wheel, the one ``MODULE.bazel`` pins.  The walk puts what it unpacks in front
#: of ``sys.path``, so a file the variable names that is not this one would run its code in the
#: process; a bundle takes the variable from whoever starts the walk.
MODEL_SHA256 = "6f3c4b853852ea9e9d2dc76cc950dddb10a7e4c42d813308caefe6c5e8be2f0a"


def _letter(day: str) -> str:
    """Return one document: a greeting, the three details, and a signature that ends the text.

    The last word of the letter is not one the teacher would miss: a proofreading replaces it, and
    the walk checks that the name, the address and the number came back.
    """
    return (
        "Liebe Frau Müller,\n\n"
        f"am {day} erreichen Sie mich unter {ADDRESS} oder {PHONE}.\n"
        f"Mit freundlichen Grüßen\n{NAME}\n"
        "Klassenleitung 7b\n"
    )


def stand_ins(text: str) -> list[str]:
    """Return the placeholders *text* holds, in the order they appear."""
    found: list[str] = []
    start = text.find("[")
    while start != -1:
        end = text.find("]", start)
        if end == -1:
            return found
        head, _, number = text[start + 1 : end].partition("_")
        if head.isalpha() and head.isupper() and number.isdigit():
            found.append(text[start : end + 1])
        start = text.find("[", start + 1)
    return found


def _model_wheel() -> bytes:
    """Return the bytes of the name model's wheel the gate handed in, checked against its digest.

    Read once: the bytes that are checked are the bytes that get unpacked.
    """
    handed = os.environ.get(MODEL_VARIABLE, "")
    runfiles = os.environ.get("TEST_SRCDIR", "")
    path = Path(runfiles) / handed if handed and runfiles else Path(handed)
    if not handed or not path.is_file():
        raise _Failed(f"the walk needs the wheel {MODEL_VARIABLE} names, and {handed!r} is no file")
    wheel = path.read_bytes()
    found = hashlib.sha256(wheel).hexdigest()
    if found != MODEL_SHA256:
        raise _Failed(f"the file {MODEL_VARIABLE} names is not the pinned wheel: {found}")
    return wheel


def write_inputs(folder: Path) -> None:
    """Draw the two text files the journey proves its runs on."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / FIRST_NAME).write_text(_letter("Montag"), encoding="utf-8")
    (folder / SECOND_NAME).write_text(_letter("Dienstag"), encoding="utf-8")


def _settings(root: Path, server: ProofreadingSetup | None) -> None:
    """Write the settings the privacy journey runs with.

    Nothing here hides a name or a number yet; the name models are named, so the run loads the
    one the walk installed and no second pass.
    """
    write_text_settings(
        root,
        server,
        language="English",
        extra=(
            f'anonymizer_primary_model = "{MODEL_NAME}"',
            'anonymizer_secondary_model = "none"',
        ),
    )


STEPS: tuple[tuple[str, str], ...] = (
    ("start", "_step_start"),
    ("choose-folder", "_step_choose_folder"),
    ("where", "_step_where"),
    ("consent-no", "_step_consent_no"),
    ("consent-remember", "_step_consent_remember"),
    ("no-second-question", "_step_no_second_question"),
    ("what-is-sent", "_step_what_is_sent"),
    ("ask-again", "_step_ask_again"),
    ("restore-forgets", "_step_restore_forgets"),
    ("stand-ins", "_step_stand_ins"),
    ("what-is-sent-stand-ins", "_step_what_is_sent_stand_ins"),
    ("hide-this", "_step_hide_this"),
    ("names-on-screen", "_step_names_on_screen"),
    ("log", "_step_log"),
)

#: The criteria of ``docs/requirements`` each step of this journey verifies, by step name.
CRITERIA: dict[str, list[str]] = {
    "where": [
        "See_Where_Each_Step_Runs_Dot_Per_Step",
        "See_Where_Each_Step_Runs_Box_Names_The_Least_Private_Step",
    ],
    "consent-no": [],
    "consent-remember": ["Remember_Sending_Answers_For_Exactly_These_Settings"],
    "no-second-question": ["Remember_Sending_Answers_For_Exactly_These_Settings"],
    "what-is-sent": [
        "Show_What_Is_Sent_Every_Step_That_Leaves",
        "Show_What_Is_Sent_Instructions",
        "Show_What_Is_Sent_Cell_Says_Where_It_Went",
    ],
    "ask-again": ["Remember_Sending_Answers_Listed_And_Asked_Again"],
    "restore-forgets": ["Remember_Sending_Answers_Restore_Defaults_Forgets"],
    "log": [],
    "stand-ins": ["PII_Anonymization_Before_Correction_Real_Values_Come_Back"],
    "what-is-sent-stand-ins": [
        "Show_What_Is_Sent_Personal_Information_Tab",
        "Privacy_Preview_Diff_Compares_With_Marks",
        "Privacy_Preview_Diff_Asks_No_Service",
    ],
    "hide-this": ["PII_Anonymization_Before_Correction_Hide_This_Applies_Next_Time"],
    "names-on-screen": [
        "Hide_Names_On_Screen_Texts_Show_Stand_Ins",
        "Hide_Names_On_Screen_Exports_Keep_The_Names",
    ],
}


#: The privacy journey: text files, a stand-in on a cloud tag, the questions it asks, and the
#: multilingual name model the stand-ins come from.
PRIVACY = Journey(
    name="privacy",
    settings=_settings,
    inputs=write_inputs,
    steps=STEPS,
    criteria=CRITERIA,
    needs=frozenset({"proofreading", "name_model"}),
)


class PrivacyWalk(Walk):
    """The walk of a teacher whose text leaves the computer, and of the answers they give."""

    JOURNEY = PRIVACY

    # ── the steps ─────────────────────────────────────────────────────────

    def _step_start(self) -> None:
        """Install the name model, start the app's log, build the real window and show it."""
        self._install_name_model()
        # No console: the log file is what a teacher has, and this process talks to no one.
        if start_logging(self._root, console=False) is None:
            raise _Failed(f"the app could not write its log under {self._root}")
        self._open_window()

    def _install_name_model(self) -> None:
        """Unpack the wheel on the path, so the import system finds the model as an add-on does."""
        folder = self._root / "name-models"
        folder.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(BytesIO(_model_wheel())) as wheel:
            wheel.extractall(folder)
        sys.path.insert(0, str(folder))
        importlib.invalidate_caches()
        if importlib.util.find_spec(MODEL_NAME) is None:
            raise _Failed(f"nothing answers to {MODEL_NAME} in {folder}")

    def _step_choose_folder(self) -> None:
        """Write the two text files, then choose their folder the way a teacher does."""
        self._choose_inputs((FIRST_NAME, SECOND_NAME))

    def _step_where(self) -> None:
        """The box names what the proofreading does, and its line says where it runs."""
        flow = self._flow()
        stage = self._correction(flow)
        badge = privacy.stage_badge(stage)
        if privacy.NAMES_AS_WRITTEN not in badge:
            raise _Failed(f"the proofreading does not send names as written: {badge}")
        if level_tone(flow.level) is not Tone.ERROR:
            raise _Failed(f"the level {flow.level} is not the one that warns about names")

        box = self._child(DataFlowSummary, _handles.DATA_FLOW_SUMMARY)
        said = plain_words(box.body())
        wanted = [
            privacy.level_text(flow.level),
            *(privacy.advice_text(tip) for tip in flow.advice),
        ]
        missing = [line for line in wanted if line not in said]
        if missing:
            raise _Failed(f"the box does not say {missing}: {said!r}")

        line = plain_words(self._child(UsesLine, _handles.PROOFREADING_USES).text())
        uses = privacy.uses_text(stage, self._config().proofreading.model)
        if uses not in line:
            raise _Failed(f"the line under Proofread says {line!r}, not {uses!r}")
        self._readings["where"] = f"{badge} — {line}"

    def _step_consent_no(self) -> None:
        """Run, answer the question with No, and see that nothing was sent and nothing failed."""
        before = len(self._answers.record)
        self._recorder.begin()
        self._answers.expect("choose", title=self._consent().title, choice=StandardButton.CANCEL)
        self._run_all()
        self._settle(
            lambda: len(self._answers.record) > before, "the question before the run", RUN_S
        )
        self._settle(self._run_idle, "the window to be ready again", UI_S)
        if self._recorder.started or self._recorder.summary is not None:
            raise _Failed("the run went ahead, although the teacher said no")
        if self._received():
            raise _Failed(f"a request was sent, although the teacher said no: {self._received()}")

    def _step_consent_remember(self) -> None:
        """Run, tick Don't ask again, answer Continue; the text reaches the stand-in as written."""
        before = len(self._received())
        self._recorder.begin()
        self._answers.expect(
            "choose", title=self._consent().title, choice=dlg.CONTINUE, checked=True
        )
        self._run_all()
        summary = self._wait_run("the run")
        if summary.status is not RunStatus.DONE:
            raise _Failed(
                f"the run ended {summary.status}: {summary.error or list(summary.failed)}"
            )
        sent = [one["user"] for one in self._received()][before:]
        for name in (FIRST_NAME, SECOND_NAME):
            document = self._stored(self._source(name))
            carried = next((one for one in sent if one.endswith(document.raw_plain)), None)
            if carried is None:
                raise _Failed(f"no request carried the text of {name}: {sent[-1][-160:]!r}")
            missing = [value for value in PERSONAL if value not in carried]
            if missing:
                raise _Failed(f"the text of {name} left without {', '.join(missing)}")
        if not self._ui.remembered_flows():
            raise _Failed("the tick kept no answer, so the next run would ask again")

    def _step_no_second_question(self) -> None:
        """Change one document and run again: the answer is kept, so nothing is asked."""
        (self._inputs() / FIRST_NAME).write_text(_letter("Mittwoch"), encoding="utf-8")
        before = len(self._received())
        self._recorder.begin()
        self._run_all()
        summary = self._wait_run("the second run")
        if summary.status is not RunStatus.DONE:
            raise _Failed(
                f"the run ended {summary.status}: {summary.error or list(summary.failed)}"
            )
        if len(self._received()) <= before:
            raise _Failed("the changed document was not sent, so the run proved nothing")
        asked = [one for one in self._answers.record if one["step"] == "no-second-question"]
        if asked:
            raise _Failed(f"the run asked again: {asked}")

    def _step_what_is_sent(self) -> None:
        """Open what is sent for one file, and hold what is shown to what was received."""
        source = self._source(FIRST_NAME)
        self._in_dialog(
            lambda: self._row_menu([source], win.MENU_WHAT_IS_SENT),
            self._held_to_the_requests,
            kind=WhatIsSentDialog,
            what="the report on what is sent",
        )
        self._held_to_the_cell(source)

    def _step_ask_again(self) -> None:
        """The remembered answer is listed; Ask again in Settings brings the question back."""
        flow = self._flow()
        listed = privacy.describe_fingerprint(flow.fingerprint)

        def forget(modal: Any) -> None:
            items = self._of(modal, QListWidget, _handles.ASK_AGAIN_LIST)
            shown = [items.item(row).text() for row in range(items.count())]
            if shown != [listed]:
                raise _Failed(f"the list of answers holds {shown}, not {listed!r}")
            self._of(modal, QPushButton, _handles.ASK_AGAIN_ALL_BUTTON).click()
            if items.count():
                raise _Failed("Ask again left the answer in the list")

        self._in_settings(SettingsPage.PRIVACY, forget)
        if self._ui.remembered_flows():
            raise _Failed("the window still keeps the answer after Settings said otherwise")
        self._question_comes_back()

    def _step_restore_forgets(self) -> None:
        """Answer again, then Restore defaults on the Privacy page: the question comes back."""
        self._recorder.begin()
        self._answers.expect(
            "choose", title=self._consent().title, choice=dlg.CONTINUE, checked=True
        )
        self._run_all()
        self._wait_run("the run after the second answer")
        if not self._ui.remembered_flows():
            raise _Failed("the tick kept no answer the second time")

        def defaults(modal: Any) -> None:
            question = dlg.restore_settings(applies_immediately=False)
            self._answers.expect("choose", title=question.title, choice=dlg.RESTORE_PAGE)
            self._of(modal, QPushButton, _handles.RESTORE_DEFAULTS_BUTTON).click()

        self._in_settings(SettingsPage.PRIVACY, defaults)
        if self._ui.remembered_flows():
            raise _Failed("Restore defaults kept the answer, so the app would not ask again")
        self._question_comes_back()

    def _step_stand_ins(self) -> None:
        """Choose the name model, remove personal info, and see the stand-ins leave instead."""
        self._choose_name_model()
        # A run sends nothing for a letter it already proofread, whatever the privacy settings
        # now say: the teacher works on both letters again, which is what makes the run send.
        (self._inputs() / FIRST_NAME).write_text(_letter("Donnerstag"), encoding="utf-8")
        (self._inputs() / SECOND_NAME).write_text(_letter("Freitag"), encoding="utf-8")
        box = self._button(_handles.ANONYMIZE_BOX)
        if not box.isChecked():
            box.click()
        line = self._child(UsesLine, _handles.ANONYMIZATION_USES)
        self._settle(
            lambda: bool(plain_words(line.text())), "the line under Remove personal info", RUN_S
        )

        before = len(self._received())
        self._recorder.begin()
        self._answers.expect(
            "choose", title=self._consent().title, choice=dlg.CONTINUE, checked=True
        )
        self._run_all()
        summary = self._wait_run("the run with the names hidden")
        if summary.status is not RunStatus.DONE:
            raise _Failed(
                f"the run ended {summary.status}: {summary.error or list(summary.failed)}"
            )

        stage = self._anonymization(self._flow())
        if not stage.personal_info_hidden:
            raise _Failed("the proofreading still sends the names as written")
        said = plain_words(line.text())
        if said != plain_words(privacy.names_text(stage)):
            raise _Failed(f"the line under Remove personal info says {said!r}")

        sent = [one["user"] for one in self._received()][before:]
        if not sent:
            raise _Failed("the run sent nothing, so the step proved nothing")
        leaked = sorted({value for value in PERSONAL if any(value in one for one in sent)})
        if leaked:
            raise _Failed(f"{', '.join(leaked)} left the computer as written")
        tokens = sorted({token for one in sent for token in stand_ins(one)})
        missing = [
            kind
            for kind in ("PERSON", "EMAIL")
            if not any(token.startswith(f"[{kind}_") for token in tokens)
        ]
        if missing:
            raise _Failed(f"{' and no '.join(missing)} stand-in was sent: {tokens}")

        source = self._source(FIRST_NAME)
        corrected = self._stored(source).corrected
        back = [value for value in (FIRST_NAME_PART, ADDRESS, PHONE) if value in corrected]
        if len(back) != 3:
            raise _Failed(f"the stored text holds only {back} of what the letter says")
        self._assert_docx(self._run_docx(FIRST_NAME), (FIRST_NAME_PART, ADDRESS, PHONE))
        self._readings["stand-ins"] = f"{tokens} — {said}"

    def _step_what_is_sent_stand_ins(self) -> None:
        """The Personal information tab shows the words and their stand-ins, and asks no service."""
        source = self._source(FIRST_NAME)
        before = len(self._received())

        def look(dialog: WhatIsSentDialog) -> None:
            tabs = dialog.tabs()
            if privacy.TAB_PERSONAL not in tabs:
                raise _Failed(f"the report has no {privacy.TAB_PERSONAL!r} tab: {tabs}")
            compared = dialog.personal_info_text()
            missing = [value for value in PERSONAL if value not in compared]
            if missing:
                raise _Failed(f"the comparison leaves out {', '.join(missing)}: {compared[:160]!r}")
            tokens = sorted(set(stand_ins(compared)))
            missing = [
                kind
                for kind in ("PERSON", "EMAIL")
                if not any(token.startswith(f"[{kind}_") for token in tokens)
            ]
            if missing:
                raise _Failed(f"the comparison shows no {' and no '.join(missing)}: {tokens}")
            shown = "\n".join(dialog.shown_texts())
            leaked = [value for value in PERSONAL if value in shown]
            if leaked:
                raise _Failed(f"the report shows {leaked} although the run hid them")
            self._readings["what-is-sent-stand-ins"] = f"{len(tokens)} stand-ins compared"

        self._in_dialog(
            lambda: self._row_menu([source], win.MENU_WHAT_IS_SENT),
            look,
            kind=WhatIsSentDialog,
            what="the report on what is sent",
        )
        if len(self._received()) != before:
            raise _Failed("the comparison asked a service, so it is no preview")

    def _step_hide_this(self) -> None:
        """A word hidden in the Check tab leaves as a stand-in next time, and Settings lists it."""
        source = self._source(FIRST_NAME)
        self._ui.open_document(source)
        self._button(_handles.READ_VIEW_BUTTON).click()
        view = self._child(QTextEdit, _handles.READ_VIEW)
        self._settle(view.isVisible, "what was read to be in front", UI_S)
        self._settle(
            lambda: HIDE_WORD in view.toPlainText(), f"{HIDE_WORD} in what was read", RUN_S
        )
        self._hide_the_word(view)
        # The letters changed in between; this one again, so the next run sends it anew.
        (self._inputs() / FIRST_NAME).write_text(_letter("Samstag"), encoding="utf-8")
        (self._inputs() / SECOND_NAME).write_text(_letter("Sonntag"), encoding="utf-8")

        wanted = check_text.hiding_from_now_on(HIDE_WORD)
        self._settle(
            lambda: wanted in plain_words(self._ui.status()), "the line about the rule", UI_S
        )

        before = len(self._received())
        self._recorder.begin()
        self._run_all()
        summary = self._wait_run("the run after the rule")
        if summary.status is not RunStatus.DONE:
            raise _Failed(
                f"the run ended {summary.status}: {summary.error or list(summary.failed)}"
            )
        sent = [one["user"] for one in self._received()][before:]
        if not sent:
            raise _Failed("the run sent nothing after the rule was written")
        if any(HIDE_WORD in one for one in sent):
            raise _Failed(f"{HIDE_WORD!r} left as written, although it was to be hidden")
        if not any("[NAME_" in one for one in sent):
            raise _Failed(f"no stand-in for the hidden word went out: {sent[-1][:160]!r}")
        if HIDE_WORD not in self._stored(source).corrected:
            raise _Failed(f"the stored text lost {HIDE_WORD!r}")

        def listed(modal: Any) -> None:
            items = self._of(modal, QListWidget, _handles.HIDDEN_TEXTS_LIST)
            shown = [items.item(row).text() for row in range(items.count())]
            if HIDE_WORD not in shown:
                raise _Failed(f"the Privacy page lists {shown}, not {HIDE_WORD!r}")

        self._in_settings(SettingsPage.PRIVACY, listed)
        self._readings["hide-this"] = f"{HIDE_WORD} hidden from now on"

    def _step_names_on_screen(self) -> None:
        """Hide names on: the three texts show stand-ins, and the Word file keeps the names."""
        box = self._button(_handles.HIDE_NAMES_BOX)
        if not box.isEnabled():
            raise _Failed("the names cannot be hidden, so the texts cannot show stand-ins")
        if not box.isChecked():
            box.click()
        source = self._source(FIRST_NAME)
        self._ui.open_document(source)
        read = self._child(QTextEdit, _handles.READ_VIEW)
        self._settle(
            lambda: bool(stand_ins(read.toPlainText())), "the stand-ins in the texts", RUN_S
        )
        for name in (_handles.READ_VIEW, _handles.MARKED_VIEW, _handles.FINAL_VIEW):
            view = self._child(QTextEdit, name)
            shown = view.toPlainText()
            if not stand_ins(shown):
                raise _Failed(f"{name} shows no stand-in: {shown[:120]!r}")
            leaked = [value for value in PERSONAL if value in shown]
            if leaked:
                raise _Failed(f"{name} shows {leaked} although the names are to be hidden")
            if not view.isReadOnly():
                raise _Failed(f"{name} can be typed in although the names are hidden")
        self._assert_docx(self._run_docx(FIRST_NAME), (FIRST_NAME_PART, ADDRESS, PHONE))
        self._readings["names-on-screen"] = "three texts, and the Word file with the names"

    def _step_log(self) -> None:
        """The log holds no line of a document: not a name, an address or a number."""
        path = log_folder(self._root) / LOG_NAME
        if not path.is_file():
            raise _Failed(f"the app wrote no log at {path}")
        written = path.read_text(encoding="utf-8", errors="replace")
        found = [value for value in PERSONAL if value in written]
        lines = [line for line in _letter("Montag").splitlines() if len(line) > 20]
        found += [line for line in lines if line in written]
        if found:
            raise _Failed(f"the log holds {found}")
        self._readings["log"] = f"{len(written.splitlines())} lines, none of the text"

    # ── what the steps read off the app ────────────────────────────────────

    def _consent(self) -> Any:
        """Return the question the app asks before this run's text leaves the computer."""
        flow = self._flow()
        return dlg.documents_leave_computer(
            privacy.level_text(flow.level),
            [
                (app_text.stage_title(stage.stage), privacy.stage_badge(stage))
                for stage in flow.outbound
            ],
            [privacy.advice_text(tip) for tip in flow.advice],
        )

    @staticmethod
    def _correction(flow: DataFlow) -> DataFlowStage:
        """Return the proofreading's stage of *flow*, or fail while it stays here."""
        found = next((one for one in flow.outbound if one.stage is Stage.CORRECTION), None)
        if found is None:
            raise _Failed(
                f"the proofreading sends nothing away: {[str(one.stage) for one in flow.outbound]}"
            )
        return found

    def _choose_name_model(self) -> None:
        """Pick the multilingual model on Settings → Privacy, as a teacher does after a reset."""

        def choose(modal: Any) -> None:
            box = self._of(modal, QComboBox, _handles.PRIMARY_MODEL_BOX)
            self._settle(
                lambda: box.findText(MODEL_NAME) >= 0, "the page to list the name models", RUN_S
            )
            box.setCurrentIndex(box.findText(MODEL_NAME))

        self._in_settings(SettingsPage.PRIVACY, choose)

    def _hide_the_word(self, view: QTextEdit) -> None:
        """Select :data:`HIDE_WORD` in *view* and choose *Hide this* from the menu it offers."""
        found = view.document().find(HIDE_WORD)
        if found.isNull():
            raise _Failed(f"{HIDE_WORD!r} is not in the text")
        view.setTextCursor(found)

        def choose(menu: Any) -> None:
            if not isinstance(menu, QMenu):
                raise _Failed(f"the right-click opened a {type(menu).__name__}, not a menu")
            entries = [one.text() for one in menu.actions()]
            rule = next((one for one in menu.actions() if one.text() == check_text.HIDE_THIS), None)
            if rule is None:
                raise _Failed(f"the text's menu has no {check_text.HIDE_THIS!r}: {entries}")
            menu.setActiveAction(rule)
            QApplication.sendEvent(
                menu,
                QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Return, Qt.KeyboardModifier.NoModifier),
            )

        viewport = view.viewport()
        point = viewport.rect().center()
        event = QContextMenuEvent(
            QContextMenuEvent.Reason.Mouse, point, viewport.mapToGlobal(point)
        )
        self._in_modal(lambda: QApplication.sendEvent(viewport, event), choose, popup=True)

    @staticmethod
    def _anonymization(flow: DataFlow) -> DataFlowStage:
        """Return the personal-info removal's stage of *flow*, or fail saying what the flow holds."""
        found = flow.stage(STAGE_ANONYMIZATION)
        if found is None:
            raise _Failed(
                f"the settings hold no personal-info removal: {[one.stage for one in flow.stages]}"
            )
        return found

    def _question_comes_back(self) -> None:
        """Click Run, answer the question with No, and check that it was asked."""
        before = len(self._answers.record)
        self._answers.expect("choose", title=self._consent().title, choice=StandardButton.CANCEL)
        self._run_all()
        self._settle(lambda: len(self._answers.record) > before, "the question to come back", RUN_S)
        self._settle(self._run_idle, "the window to be ready again", UI_S)

    def _held_to_the_requests(self, dialog: WhatIsSentDialog) -> None:
        """Hold what the report shows to the requests the stand-in answered with it open."""
        sections = dialog.sections()
        section = next(
            (one for one in sections if one.stage.stage is Stage.CORRECTION),
            None,
        )
        if section is None:
            raise _Failed(
                f"the report shows no proofreading: {[str(one.stage.stage) for one in sections]}"
            )
        level = self._flow().level
        if plain_words(dialog.headline()) != privacy.level_text(level):
            raise _Failed(f"the headline says {dialog.headline()!r}")

        received = self._received()
        carried = next((one for one in received if one["user"].endswith(section.text)), None)
        if carried is None:
            raise _Failed(f"no request carried {section.text[:120]!r}")

        widget = dialog.section_widgets()[sections.index(section)]
        shown = widget.text_view().toPlainText().rstrip("\n")
        if shown != section.text.rstrip("\n"):
            raise _Failed(
                f"the report shows {shown[:160]!r}, the request carried {section.text[:160]!r}"
            )
        widget.prompt_button().click()
        if not widget.prompt_view().isVisible():
            raise _Failed("the instructions stay hidden after the button was pressed")
        instructions = widget.prompt_view().toPlainText()
        systems = [one["system"] for one in received]
        for _step, prompt in section.instructions:
            if prompt not in systems:
                raise _Failed(f"the app never sent the instructions {prompt[:80]!r}")
            if prompt not in instructions:
                raise _Failed(f"the report shows other instructions than {prompt[:80]!r}")

        stored = dialog.stored_lines()
        if not stored or section.stage.location.service not in " ".join(stored):
            raise _Failed(f"the stored result does not say where it went: {stored}")
        self._readings["what-is-sent"] = f"{len(sections)} step(s), {len(received)} request(s)"

    def _held_to_the_cell(self, source_id: str) -> None:
        """The Proofreading cell of that row says where the stored result went."""
        stage = self._correction(self._flow())
        table = self._table()
        row = next(
            (
                index
                for index in range(table.rowCount())
                if table.source_id_for_row(index) == source_id
            ),
            None,
        )
        if row is None:
            raise _Failed(f"the queue has no row for {Path(source_id).name}")
        item = table.item(row, self._column(win.PROOFREADING_COLUMN))
        said = "" if item is None else item.toolTip()
        wanted = [stage.location.service, privacy.NAMES_AS_WRITTEN]
        missing = [one for one in wanted if one not in said]
        if missing:
            raise _Failed(f"the Proofreading cell says {said!r}, not {missing}")

    def _column(self, header: str) -> int:
        """Return the queue's column whose heading is *header*."""
        table = self._table()
        for column in range(table.columnCount()):
            item = table.horizontalHeaderItem(column)
            if item is not None and item.text() == header:
                return column
        raise _Failed(f"the queue has no column {header!r}")
