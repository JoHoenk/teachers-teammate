"""The setup journey: the assistant a first start opens, and what it leaves behind.

A first start is the one walk without a settings file: the app reads neither a configuration nor a
version it has seen, so the assistant opens by itself.  It answers "typed texts", so the only model
the setup needs is the writing one and the stand-in serves it — nothing is pip-installed and nothing
reaches the network.  The assistant is modal, so the three steps that watch the first start are one
session: they record what it showed, and hold it to the criteria after it is gone.  Set up and Run
again are a session each, opened from the menu; the computer type, the model list and the output
folder are checked in Settings and in the window.
"""

from __future__ import annotations

try:  # Bazel and a checkout hold the walk's modules as a package of this one
    from tests.e2e._stand_in import ProofreadingSetup
    from tests.e2e._walk import RUN_S, UI_S, Journey, Walk, _Failed, plain_words
except ModuleNotFoundError:  # a bundle mounts them beside the script, and no folder joins sys.path
    from _stand_in import ProofreadingSetup  # ty: ignore[unresolved-import]
    from _walk import (  # ty: ignore[unresolved-import]
        RUN_S,
        UI_S,
        Journey,
        Walk,
        _Failed,
        plain_words,
    )

import json
from pathlib import Path
import tomllib
import urllib.request
from typing import Any
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractButton,
    QCheckBox,
    QComboBox,
    QLabel,
    QLineEdit,
    QPushButton,
    QRadioButton,
    QTreeWidget,
    QTreeWidgetItem,
    QWidget,
    QWizard,
)
from teachers_teammate.application.ai_resources import DownloadKind
from teachers_teammate.domain.hardware_profile import HardwareProfileSetting, profile_setting
from teachers_teammate.domain.model_fit import Suitability
from teachers_teammate.gui import _handles
from teachers_teammate.gui.settings import SettingsPage
from teachers_teammate.gui.setup import SetupAssistant
from teachers_teammate.gui.setup._summary import SummaryRows
from teachers_teammate.texts import dialogs as dlg
from teachers_teammate.texts import models as mdl
from teachers_teammate.texts import setup as words
from teachers_teammate.texts._types import StandardButton

#: The one document the journey writes, for the run that must not start.
DOCUMENT = "Bericht.txt"
DOCUMENT_TEXT = "Bericht über den Ausflug der Klasse. Die Schüler haben viel gelernt.\n"

#: The computer type the journey picks: a graphics budget of its own, so the ratings do not follow
#: the card of the machine the walk runs on.  Whether a model is too large for it still depends on
#: that machine's main memory.
CHOSEN_TYPE = HardwareProfileSetting.CARD_8GB

#: The keys the settings file is read by, and the one the setup writes.
LANGUAGE_KEY = "language"
MODEL_KEY = "correction_model"


def write_inputs(folder: Path) -> None:
    """Write the journey's one document."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / DOCUMENT).write_text(DOCUMENT_TEXT, encoding="utf-8")


STEPS: tuple[tuple[str, str], ...] = (
    ("first-start", "_step_first_start"),
    ("recommendations", "_step_recommendations"),
    ("cancel", "_step_cancel"),
    ("set-up", "_step_set_up"),
    ("run-again", "_step_run_again"),
    ("computer-type", "_step_computer_type"),
    ("model-list", "_step_model_list"),
    ("restart", "_step_restart"),
    ("output-folder", "_step_output_folder"),
)

#: The criteria of ``docs/requirements`` each step of this journey verifies, by step name.
CRITERIA: dict[str, list[str]] = {
    "first-start": ["Recommended_Models_On_First_Start_Assistant_Opens_By_Itself"],
    "recommendations": ["Recommended_Models_On_First_Start_Pre_Selects_And_Lists"],
    "cancel": ["Recommended_Models_On_First_Start_Nothing_Before_Set_Up"],
    "set-up": ["Recommended_Models_On_First_Start_Writes_Only_Own_Settings"],
    "run-again": ["Recommended_Models_On_First_Start_Run_Again_Keeps_My_Answers"],
    "computer-type": [
        "Model_Recommendation_By_Hardware_Computer_Has_A_Type",
        "Model_Recommendation_By_Hardware_Type_Never_Changes_My_Model",
        "Hardware_Profile_Override_I_Can_Change_It",
    ],
    "model-list": [
        "Model_Category_Guidance_Reading_And_Writing_Models",
        "Model_Recommendation_By_Hardware_Marks_What_Does_Not_Fit",
    ],
    "restart": ["Hardware_Profile_Override_Everywhere_The_Same"],
    "output-folder": ["Service_Availability_Check_Output_Folder_Is_Checked_First"],
}


#: The setup journey: a first start, and the assistant a teacher meets there.
SETUP = Journey(
    name="setup",
    # No settings file at all: an existing one is what tells the app it was set up before, and
    # with it the assistant would not open by itself.
    settings=None,
    inputs=write_inputs,
    steps=STEPS,
    criteria=CRITERIA,
    needs=frozenset({"proofreading"}),
)


class SetupWalk(Walk):
    """The walk of a teacher who sets the app up at a first start, then changes the computer type."""

    JOURNEY = SETUP

    #: What the assistant showed while it was open.  It is modal, so the steps that check the
    #: first start read here: the window is gone before they run.
    _seen: dict[str, Any]

    # ── the steps ─────────────────────────────────────────────────────────

    def _step_first_start(self) -> None:
        """The assistant opens by itself; the session that follows walks it to the summary."""
        self._seen = {}
        # A first start that is cancelled still leaves today's setup: the best models for this
        # computer, said in a box of its own.
        self._answers.allow("notify", title=dlg.first_start_models("", "", "").title)
        self._in_dialog(
            self._open_window,
            self._first_session,
            kind=SetupAssistant,
            what="the Setup Assistant",
        )
        if not self._seen.get("opened"):
            raise _Failed("no assistant was shown at the first start")

    def _step_recommendations(self) -> None:
        """The summary pre-selected a model, gave every download a box, and named the space."""
        rows = self._seen.get("rows") or []
        downloads = self._seen.get("downloads") or []
        models = [one for one in downloads if one.kind is DownloadKind.OLLAMA_MODEL]
        if not models:
            raise _Failed(f"the summary pre-selected no model: {rows}")
        missing = [one.name for one in models if not any(one.name in row for row in rows)]
        if missing:
            raise _Failed(f"no summary row names {missing}: {rows}")
        if self._seen.get("boxes") != len(downloads):
            raise _Failed(f"{self._seen.get('boxes')} boxes for {len(downloads)} downloads: {rows}")
        total = self._seen.get("total") or ""
        if "GB" not in total:
            raise _Failed(f"the summary names no space: {total!r}")

    def _step_cancel(self) -> None:
        """Cancel pulled nothing, and a first start kept the language it offered.

        A computer whose system names no language the app knows leaves none to keep, so the step
        then holds only that no other language was written.
        """
        installed = self._installed()
        if installed:
            raise _Failed(f"the stand-in already holds {installed} after a cancel")
        offered = self._seen.get("language")
        stored = self._stored().get(LANGUAGE_KEY)
        if stored and stored != offered:
            raise _Failed(f"the cancel stored {stored!r}, not the {offered!r} it offered")

    def _step_set_up(self) -> None:
        """Set up from the menu: typed texts on this computer, and the writing model is pulled."""
        self._in_modal(self._action(_handles.SETUP_ASSISTANT).trigger, self._set_up_session)
        installed = self._installed()
        if len(installed) != 1:
            raise _Failed(f"the stand-in holds {installed} after the setup, not one model")
        self._seen["model"] = installed[0]
        stored = self._stored()
        if stored.get(MODEL_KEY) != installed[0]:
            raise _Failed(
                f"the app proofreads with {stored.get(MODEL_KEY)!r}, not {installed[0]!r}"
            )

    def _step_run_again(self) -> None:
        """Opened again from the menu, the assistant starts from the answers the setup saved."""
        self._in_modal(self._action(_handles.SETUP_ASSISTANT).trigger, self._again_session)

    def _step_computer_type(self) -> None:
        """This computer shows a type; changing it leaves the chosen model alone."""
        before = self._stored().get(MODEL_KEY)
        chosen: list[str] = []

        def inside(modal: Any) -> None:
            combo = self._of(modal, QComboBox, _handles.PROFILE_CHOICE)
            self._seen["detected_type"] = plain_words(combo.currentText())
            chosen.append(self._choose_type(combo))

        self._in_settings(SettingsPage.AI_SETUP, inside)
        self._seen["chosen_type"] = chosen[0]
        after = self._stored().get(MODEL_KEY)
        if before and after != before:
            raise _Failed(f"the model changed to {after!r} when the computer type did")

    def _step_model_list(self) -> None:
        """Add-ons lists reading and writing models, and a too large one asks before it is pulled."""
        installed = self._installed()

        def inside(modal: Any) -> None:
            tree = self._of(modal, QTreeWidget, _handles.OLLAMA_MODELS_TREE)
            titles = [one.text(0) for one in self._groups(tree)]
            for wanted in (mdl.GROUP_READING, mdl.GROUP_WRITING):
                if wanted not in titles:
                    raise _Failed(f"the tree has no group {wanted!r}: {titles}")
            # The rows are rated once the computer has been detected, which runs beside the page.
            self._settle(lambda: self._rated(tree) > 0, "the model rows to be rated", RUN_S)
            too_large = mdl.compact_suitability_text(Suitability.TOO_LARGE, "general")
            row = self._row_saying(tree, too_large)
            if row is None:
                # No catalogued model is too large for this computer's memory, so there is none to
                # mark: a small machine has them, and there the question is checked.
                self._readings["too-large"] = "skipped: no model is too large for this computer"
                return
            self._readings["too-large"] = f"{row.text(0)}: asked before it was pulled"

            tree.scrollToItem(row)
            row.setCheckState(0, Qt.CheckState.Checked)
            self._answers.expect(
                "choose",
                title=dlg.model_does_not_fit([]).title,
                mention=(row.text(0),),
                choice=StandardButton.CANCEL,
            )
            self._of(modal, QPushButton, _handles.MODELS_INSTALL_BUTTON).click()

        self._in_settings(SettingsPage.ADDONS, inside)
        if self._installed() != installed:
            raise _Failed(f"the stand-in gained {self._installed()}, although the pull was refused")

    def _step_restart(self) -> None:
        """After a restart the chosen type is the one Settings and the assistant show."""
        chosen = self._seen["chosen_type"]
        self._reopen_window()

        def in_settings(modal: Any) -> None:
            combo = self._of(modal, QComboBox, _handles.PROFILE_CHOICE)
            if plain_words(combo.currentText()) != chosen:
                raise _Failed(f"This computer says {combo.currentText()!r}, not {chosen!r}")

        self._in_settings(SettingsPage.AI_SETUP, in_settings)

        def in_assistant(assistant: Any) -> None:
            self._walk_to_local_ai(assistant)
            combo = self._of(assistant, QComboBox, _handles.PROFILE_CHOICE)
            if plain_words(combo.currentText()) != chosen:
                raise _Failed(f"the assistant says {combo.currentText()!r}, not {chosen!r}")
            self._cancel(assistant)

        self._in_modal(self._action(_handles.SETUP_ASSISTANT).trigger, in_assistant)

    def _step_output_folder(self) -> None:
        """The input folder as the output folder is refused before a page is read.

        The app refuses the pair while it builds the run's settings, so the box says the settings
        are wrong rather than naming the output folder.
        """
        self._choose_inputs((DOCUMENT,))
        # Text results are what makes an output folder inside the inputs a problem at all.
        text_box = self._child(QCheckBox, _handles.TEXT_RESULTS_BOX)
        if not text_box.isChecked():
            text_box.click()
        self._field(_handles.OUTPUT_PATH).setText(str(self._inputs()))
        before = len(self._received())
        self._answers.expect("notify", title=dlg.configuration_error("").title)
        self._recorder.begin()
        self._run_all()
        self._settle(lambda: not self._answers.unasked(), "the folder to be refused", UI_S)
        self._settle(self._run_idle, "the window to be ready again", UI_S)
        if self._recorder.summary is not None:
            raise _Failed("the run started although the output folder is the input folder")
        if len(self._received()) != before:
            raise _Failed("a page was read although the output folder is the input folder")

    # ── the assistant's sessions ──────────────────────────────────────────

    def _first_session(self, assistant: SetupAssistant) -> None:
        """Walk the assistant a first start shows: typed texts on this computer, then Cancel."""
        self._seen["opened"] = True
        if plain_words(assistant.windowTitle()) != plain_words(words.ASSISTANT_TITLE):
            raise _Failed(f"the assistant says {assistant.windowTitle()!r}")
        if plain_words(assistant.currentPage().title()) != plain_words(words.WELCOME_TITLE):
            raise _Failed(f"the assistant opened on {assistant.currentPage().title()!r}")
        self._to_page(assistant, words.CLASSES_TITLE)
        self._seen["language"] = self._of(
            assistant, QComboBox, _handles.ASSISTANT_LANGUAGE
        ).currentText()
        self._tick(assistant, _handles.ASSISTANT_TYPED)
        self._to_page(assistant, words.PROOFREADING_TITLE)
        if not self._radio(assistant, _handles.ASSISTANT_PROOFREADING_LOCAL).isChecked():
            raise _Failed("the proofreading was not suggested on this computer")
        self._to_local_ai(assistant)
        self._to_page(assistant, words.PRIVACY_TITLE)
        self._to_page(assistant, words.SUMMARY_TITLE)
        self._settle(lambda: self._ready_button(assistant) is not None, "the setup plan", RUN_S)
        self._seen["rows"] = self._row_texts(assistant)
        self._seen["boxes"] = len(self._summary(assistant).findChildren(QCheckBox))
        self._seen["total"] = self._of(assistant, QLabel, _handles.ASSISTANT_SUMMARY_TOTAL).text()
        self._seen["downloads"] = list(assistant.downloads())
        self._cancel(assistant)

    def _set_up_session(self, assistant: SetupAssistant) -> None:
        """Answer every page as a teacher would, Set up, and wait for the pull it starts."""
        self._to_page(assistant, words.CLASSES_TITLE)
        self._tick(assistant, _handles.ASSISTANT_TYPED)
        self._to_page(assistant, words.PROOFREADING_TITLE)
        self._tick(assistant, _handles.ASSISTANT_PROOFREADING_LOCAL)
        self._to_local_ai(assistant)
        self._to_page(assistant, words.PRIVACY_TITLE)
        self._to_page(assistant, words.SUMMARY_TITLE)
        self._settle(lambda: self._ready_button(assistant) is not None, "the setup plan", RUN_S)
        self._only_the_model(assistant)
        button = self._ready_button(assistant)
        if button is None:  # pragma: no cover - the settle above raises first
            raise _Failed("the summary has no Set up button")
        button.click()
        self._settle(self._installed, "the writing model to arrive", RUN_S)
        finish = self._ready_button(assistant)
        if finish is None:
            raise _Failed(
                f"the last page is {assistant.currentPage().title()!r} and cannot be left"
            )
        finish.click()

    def _again_session(self, assistant: SetupAssistant) -> None:
        """Check the saved answers page by page, then Cancel without changing them."""
        self._to_page(assistant, words.CLASSES_TITLE)
        if not self._radio(assistant, _handles.ASSISTANT_TYPED).isChecked():
            raise _Failed("the assistant forgot that the students hand in typed texts")
        self._to_page(assistant, words.PROOFREADING_TITLE)
        if not self._radio(assistant, _handles.ASSISTANT_PROOFREADING_LOCAL).isChecked():
            raise _Failed("the assistant forgot that the proofreading runs on this computer")
        self._to_local_ai(assistant)
        url = self._of(assistant, QLineEdit, _handles.ASSISTANT_SERVER_URL).text().strip()
        if url != self._stand_in_url():
            raise _Failed(f"the assistant says the server is at {url!r}")
        self._cancel(assistant)

    # ── the assistant's pages ─────────────────────────────────────────────

    def _walk_to_local_ai(self, assistant: SetupAssistant) -> None:
        """Reach the page that shows the computer type, from wherever the assistant opens."""
        if plain_words(assistant.currentPage().title()) == plain_words(words.WELCOME_TITLE):
            self._to_page(assistant, words.CLASSES_TITLE)
        if plain_words(assistant.currentPage().title()) == plain_words(words.CLASSES_TITLE):
            self._to_page(assistant, words.PROOFREADING_TITLE)
        self._to_local_ai(assistant)

    def _to_local_ai(self, assistant: SetupAssistant) -> None:
        """Answer the proofreading question with this computer's server, and fill in its address.

        The wizard stays on the local AI page: what follows it is the caller's to press.
        """
        if plain_words(assistant.currentPage().title()) == plain_words(words.PROOFREADING_TITLE):
            self._tick(assistant, _handles.ASSISTANT_PROOFREADING_LOCAL)
            self._to_page(assistant, words.LOCAL_AI_TITLE)
        if plain_words(assistant.currentPage().title()) == plain_words(words.LOCAL_AI_TITLE):
            self._radio(assistant, _handles.ASSISTANT_SERVER).click()
            self._of(assistant, QLineEdit, _handles.ASSISTANT_SERVER_URL).setText(
                self._stand_in_url()
            )

    def _to_page(self, assistant: SetupAssistant, title: str) -> None:
        """Press the button that goes on, and settle on the page titled *title*."""
        button = self._ready_button(assistant)
        if button is None:
            raise _Failed(f"nothing goes on from {assistant.currentPage().title()!r}")
        button.click()
        self._settle(
            lambda: plain_words(assistant.currentPage().title()) == plain_words(title),
            f"the page {title!r}",
            UI_S,
        )

    def _cancel(self, assistant: SetupAssistant) -> None:
        """Press Cancel, as a teacher who wants to set the app up later does."""
        button = assistant.button(QWizard.WizardButton.CancelButton)
        if button is None:  # pragma: no cover - every page but the last has one
            raise _Failed(f"no Cancel on {assistant.currentPage().title()!r}")
        button.click()

    @staticmethod
    def _ready_button(
        assistant: SetupAssistant, first: QWizard.WizardButton = QWizard.WizardButton.NextButton
    ) -> QAbstractButton | None:
        """Return the button the teacher presses to go on, or ``None`` while it is not there yet."""
        roles = (first, QWizard.WizardButton.FinishButton, QWizard.WizardButton.CommitButton)
        for role in roles:
            button = assistant.button(role)
            if button is not None and button.isVisible() and button.isEnabled():
                return button
        return None

    def _tick(self, assistant: SetupAssistant, name: str) -> None:
        """Click the button called *name* unless it already is the answer."""
        radio = self._radio(assistant, name)
        if not radio.isChecked():
            self._radio(assistant, name).click()
            if not self._radio(assistant, name).isChecked():
                raise _Failed(f"{name!r} did not take the click")

    def _radio(self, assistant: SetupAssistant, name: str) -> QRadioButton:
        """Return the choice called *name* on the page the assistant shows."""
        return self._of(assistant, QRadioButton, name)

    def _summary(self, assistant: SetupAssistant) -> SummaryRows:
        """Return the summary page's rows, which the walk reads and unticks."""
        return self._of(assistant, SummaryRows, _handles.ASSISTANT_SUMMARY_ROWS)

    def _row_texts(self, assistant: SetupAssistant) -> list[str]:
        """Return what the summary's rows say, one line each."""
        return self._summary(assistant).row_texts()

    def _only_the_model(self, assistant: SetupAssistant) -> None:
        """Leave the writing model as the only download: a package would come from the network."""
        rows = self._summary(assistant)
        for download in assistant.downloads():
            if download.kind is not DownloadKind.OLLAMA_MODEL:
                rows.untick(download.name)
        self._settle(
            lambda: [one.kind for one in assistant.downloads()] == [DownloadKind.OLLAMA_MODEL],
            "the writing model as the only download",
            UI_S,
        )

    # ── the store and the stand-in ────────────────────────────────────────

    def _stored(self) -> dict[str, Any]:
        """Return the settings the app has stored, as its file holds them."""
        path = self._root / "ocr.toml"
        if not path.is_file():
            return {}
        try:
            return tomllib.loads(path.read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError as exc:  # pragma: no cover - the app writes the file
            raise _Failed(f"the app's settings file does not read: {exc}") from exc

    def _stand_in_url(self) -> str:
        """Return the address of the proofreading stand-in this walk runs against."""
        setup = self._proofreading
        if setup is None:  # pragma: no cover - the journey always proofreads
            raise _Failed("this walk runs against no stand-in")
        return setup.url

    def _installed(self) -> list[str]:
        """Return the models the stand-in lists, asked over its own HTTP route."""
        url = f"{self._stand_in_url()}/api/tags"
        try:
            with urllib.request.urlopen(url, timeout=UI_S) as answer:
                body = json.load(answer)
        except OSError as exc:  # an unreachable server, or a status the route refuses
            raise _Failed(f"the stand-in at {url} did not list its models: {exc}") from exc
        return [str(one.get("name")) for one in body.get("models") or ()]

    # ── the catalog's tree ────────────────────────────────────────────────

    @staticmethod
    def _groups(tree: QTreeWidget) -> list[QTreeWidgetItem]:
        """Return the tree's group rows, which carry a sentence instead of a model."""
        return [
            item
            for index in range(tree.topLevelItemCount())
            if (item := tree.topLevelItem(index)) is not None
        ]

    @classmethod
    def _rated(cls, tree: QTreeWidget) -> int:
        """Return how many model rows carry a suitability word already."""
        return len(
            [
                row
                for group in cls._groups(tree)
                for index in range(group.childCount())
                if (row := group.child(index)) is not None and row.text(1)
            ]
        )

    @classmethod
    def _row_saying(cls, tree: QTreeWidget, word: str) -> QTreeWidgetItem | None:
        """Return the first model row whose suitability column starts with *word*."""
        for group in cls._groups(tree):
            for index in range(group.childCount()):
                row = group.child(index)
                if row is not None and row.text(1).startswith(word):
                    return row
        return None

    def _choose_type(self, combo: QComboBox) -> str:
        """Pick the journey's computer type, and return it as the page words it.

        Detection may already have landed on it; then another type is chosen first, so the step
        checks a change of the teacher's own.
        """
        wanted = plain_words(mdl.profile_text(profile_setting(CHOSEN_TYPE.value)))
        index = combo.findText(wanted)
        if index < 0:
            raise _Failed(
                f"no computer type {wanted!r}: "
                f"{[combo.itemText(one) for one in range(combo.count())]}"
            )
        if combo.currentIndex() == index:
            combo.setCurrentIndex((index + 1) % combo.count())
        combo.setCurrentIndex(index)
        if combo.currentIndex() != index:  # pragma: no cover - the combo has no read-only items
            raise _Failed(f"the computer type stayed at {combo.currentText()!r}")
        return plain_words(combo.currentText())
