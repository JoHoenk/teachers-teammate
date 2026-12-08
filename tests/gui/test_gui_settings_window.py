"""GUI tests for the Settings window: lazy pages, shared state, deep links, restore, closing."""

from __future__ import annotations

import os
import threading
from typing import Any, ClassVar

from PySide6.QtCore import QRect, QThread, Qt
from PySide6.QtGui import QImage, QPainter
from PySide6.QtWidgets import QStyledItemDelegate, QStyleOptionViewItem
import pytest

from teachers_teammate.domain.anonymization import AnonymizerConfig
from teachers_teammate.domain.install_item import InstallItem, InstallKind
from teachers_teammate.config import OcrConfig
from teachers_teammate.settings_schema import DEFAULTS
from teachers_teammate.gui import _dialogs
from teachers_teammate.gui import _anonymizer_config_widget, _model_fetch
from teachers_teammate.gui.settings import (
    PAGE_TITLES,
    SettingsPage,
    SettingsWindow,
    last_page,
)
from teachers_teammate.gui.settings import _window as window_module
from teachers_teammate.gui.settings._addons_page import AddonsPage
from teachers_teammate.gui.settings._ai_models_page import AiModelsPage
from teachers_teammate.gui.settings._ai_setup_page import AiSetupPage
from teachers_teammate.gui.settings._page import (
    FOCUS_API_KEYS,
    FOCUS_DETECTION,
    FOCUS_PATTERNS,
    FOCUS_READING_MODELS,
    FOCUS_SENDING,
)
from teachers_teammate.texts._types import Answer, Choice, Notice, Question
from teachers_teammate.texts.settings import ADDONS_CANCEL_NOTE
from teachers_teammate.texts.dialogs import INSTALLATION_RUNNING
from teachers_teammate.texts import dialogs as dlg

from ..fakes.fake_keyring import FakeKeyring
from ..fakes.fake_sending_answers import FakeSendingAnswers
from ..fakes.memory_settings import SharedMemorySettings
from ._gui_harness import drain, settings_context
from ._settings_stubs import (
    AddonsCapableService,
    InertLatestTask,
    ProviderAddonsService,
)

_PRIVACY_TAB_INDEX = {FOCUS_SENDING: 0, FOCUS_DETECTION: 1, FOCUS_PATTERNS: 2}


class _MemoryQSettings(SharedMemorySettings):
    """The shared store, with the group calls the settings file's reader makes."""

    def beginGroup(self, _name: str) -> None:
        pass

    def endGroup(self) -> None:
        pass

    def childKeys(self) -> list[str]:
        return []


class _ScriptedAnswers:
    """Stands in for the window's questions: answers each with the button named in ``answers``.

    ``answers`` holds one button label per question, in the order the window asks them;
    ``questions`` keeps what was asked, so a test can read the buttons and the informative
    text, and ``notices`` keeps every notice the window showed.
    """

    answers: ClassVar[list[str]] = []
    questions: ClassVar[list[Question]] = []
    notices: ClassVar[list[Notice]] = []

    @classmethod
    def choose(cls, _parent: object, question: Question) -> Answer:
        cls.questions.append(question)
        label = cls.answers.pop(0)
        return Answer(next((c for c in question.choices if c.label == label), None), False)

    @classmethod
    def notify(cls, _parent: object, notice: Notice) -> None:
        cls.notices.append(notice)


def _choice(question: Question, label: str) -> Choice:
    """Return the button of *question* labelled *label*."""
    return next(choice for choice in question.choices if choice.label == label)


@pytest.fixture
def scripted_box(monkeypatch) -> type[_ScriptedAnswers]:
    """Replace the window's questions and notices; set ``answers`` to the buttons to click."""
    box = type("_Box", (_ScriptedAnswers,), {"answers": [], "questions": [], "notices": []})
    monkeypatch.setattr(_dialogs, "choose", box.choose)
    monkeypatch.setattr(_dialogs, "notify", box.notify)
    return box


@pytest.fixture(autouse=True)
def _hermetic_window(monkeypatch) -> None:
    """Keep the window offline: in-memory QSettings, no spaCy model discovery."""
    _MemoryQSettings.shared = {}
    monkeypatch.setattr(window_module, "app_settings", _MemoryQSettings)
    monkeypatch.setattr(_anonymizer_config_widget, "LatestTask", InertLatestTask)


def _window(
    qtbot,
    page: SettingsPage = SettingsPage.AI_MODELS,
    *,
    service: Any = None,
    settings: dict | None = None,
    focus: str = "",
    preselect=(),
) -> SettingsWindow:
    window = SettingsWindow(
        settings_context(service or AddonsCapableService(), settings=settings or {}),
        page=page,
        focus=focus,
        preselect=preselect,
    )
    qtbot.addWidget(window)
    return window


def _addons(window: SettingsWindow) -> AddonsPage:
    page = window.page(SettingsPage.ADDONS)
    assert isinstance(page, AddonsPage)
    return page


def _privacy_tab(window: SettingsWindow) -> int:
    return window.page(SettingsPage.PRIVACY).rules().tabs().currentIndex()


# ── structure ──────────────────────────────────────────────────────────────────


@pytest.mark.gui
def test_the_sidebar_lists_the_seven_pages_in_order(qtbot) -> None:
    """
    Given  the Settings window
    When   it is opened
    Then   the sidebar lists General, AI models, This computer, Online services, Scan quality,
           Privacy and Add-ons, and selects the page it was opened on
    """
    window = _window(qtbot, SettingsPage.PRIVACY)

    titles = [window._sidebar.item(i).text() for i in range(window._sidebar.count())]
    assert titles == [
        "General",
        "AI models",
        "This computer",
        "Online services",
        "Scan quality",
        "Privacy",
        "Add-ons",
    ]
    assert titles == [PAGE_TITLES[page] for page in SettingsPage]
    assert window._sidebar.currentRow() == 5
    assert window.current_page() is SettingsPage.PRIVACY


@pytest.mark.gui
@pytest.mark.criterion("Keep_The_Computer_Awake_Switch_Under_General")
def test_general_is_the_first_page_and_its_value_is_in_the_result(qtbot) -> None:
    """
    Given  the Settings window opened on General
    When   its result is read
    Then   General comes first in the page order, and keep_awake and check_for_updates are part
           of the result
    """
    window = _window(qtbot, SettingsPage.GENERAL)

    assert next(iter(SettingsPage)) is SettingsPage.GENERAL
    assert window._sidebar.currentRow() == 0
    assert window.values().settings["keep_awake"] is True
    assert window.values().settings["check_for_updates"] is True


@pytest.mark.gui
def test_this_computer_is_drawn_indented_under_ai_models(qtbot) -> None:
    """
    Given  the Settings window's sidebar
    When   its rows are drawn
    Then   This computer and Online services are drawn indented (they serve AI models), every other
           row is not
    """
    window = _window(qtbot, SettingsPage.AI_MODELS)
    lefts: dict[int, int] = {}

    class _Recorder(QStyledItemDelegate):
        def paint(self, painter, option, index) -> None:
            lefts[index.row()] = option.rect.left()

    class _Recording(window_module._SidebarDelegate, _Recorder):
        pass

    delegate = _Recording(window._sidebar)
    image = QImage(200, 40, QImage.Format.Format_ARGB32)
    painter = QPainter(image)
    try:
        for row in range(window._sidebar.count()):
            option = QStyleOptionViewItem()
            option.rect = QRect(0, 0, 190, 30)
            delegate.paint(painter, option, window._sidebar.model().index(row, 0))
    finally:
        painter.end()

    expected = {
        row: window_module.SUB_PAGE_INDENT if page in window_module.SUB_PAGES else 0
        for row, page in enumerate(SettingsPage)
    }
    assert lefts == expected
    assert window_module.SUB_PAGES == {SettingsPage.AI_SETUP, SettingsPage.ONLINE_SERVICES}


@pytest.mark.gui
def test_only_the_opened_page_is_built(qtbot, monkeypatch) -> None:
    """
    Given  the Settings window opened on Privacy
    When   nothing else is visited
    Then   only the Privacy page was built, no model-list fetch started, and the result holds
           the Privacy page's own key only (an unvisited page changes nothing)
    """
    started: list[int] = []
    monkeypatch.setattr(_model_fetch.ModelFetcher, "start", lambda self, *a, **k: started.append(1))

    window = _window(qtbot, SettingsPage.PRIVACY)
    drain(qtbot)  # the Privacy page's own work has ended

    assert window.built_pages() == [SettingsPage.PRIVACY]
    assert started == []
    result = window.values()
    assert set(result.settings) == {"results_keep_days"}
    assert result.anonymizer_config is not None
    assert result.display_anonymized is not None


@pytest.mark.gui
def test_a_page_is_built_the_first_time_it_is_shown(qtbot, monkeypatch) -> None:
    """
    Given  the Settings window opened on Privacy
    When   the sidebar is used to go to AI models
    Then   that page is built then (its model lists are asked for), and the window shows it
    """
    started: list[int] = []
    monkeypatch.setattr(_model_fetch.ModelFetcher, "start", lambda self, *a, **k: started.append(1))
    window = _window(qtbot, SettingsPage.PRIVACY)
    assert started == []

    window._sidebar.setCurrentRow(1)

    assert window.built_pages() == [SettingsPage.AI_MODELS, SettingsPage.PRIVACY]
    assert started
    assert window.current_page() is SettingsPage.AI_MODELS


@pytest.mark.gui
def test_the_page_header_names_the_page(qtbot) -> None:
    """
    Given  a built page
    When   its container is inspected
    Then   the title and the one-line description sit above the scrolled page
    """
    from PySide6.QtWidgets import QLabel, QScrollArea  # noqa: PLC0415

    window = _window(qtbot, SettingsPage.SCAN_QUALITY)

    container = window._containers[SettingsPage.SCAN_QUALITY]
    texts = [label.text() for label in container.findChildren(QLabel)]
    assert "Scan quality" in texts
    assert window.page(SettingsPage.SCAN_QUALITY).description in texts
    assert container.findChild(QScrollArea) is not None


# ── OK merges what was visited ─────────────────────────────────────────────────


@pytest.mark.gui
def test_ok_merges_the_values_of_the_pages_that_were_visited(qtbot) -> None:
    """
    Given  AI models, Scan quality and This computer were visited and changed
    When   the result is read
    Then   it holds each page's changes under their keys, and no key of an unvisited page
    """
    window = _window(qtbot, SettingsPage.AI_MODELS)
    window.page(SettingsPage.AI_MODELS)._ocr_picker.set_engine("ppocr")
    window.show_page(SettingsPage.SCAN_QUALITY)
    window.page(SettingsPage.SCAN_QUALITY)._controls._pdf_dpi.setValue(144)
    window.show_page(SettingsPage.AI_SETUP)
    window.page(SettingsPage.AI_SETUP)._ollama_url.setText("http://box:11434")

    settings = window.values().settings

    assert settings["ocr_engine"] == "ppocr"
    assert settings["pdf_render_dpi"] == 144
    assert settings["ollama_url"] == "http://box:11434"
    assert "output_dir" not in settings
    assert "anonymizer_patterns" not in settings


@pytest.mark.gui
def test_the_result_has_the_privacy_choices_once_privacy_was_visited(qtbot) -> None:
    """
    Given  the Privacy page was visited and the hiding choice changed
    When   the result is read
    Then   it carries the anonymizer rules and the hiding choice
    """
    window = _window(qtbot, SettingsPage.PRIVACY)
    window.page(SettingsPage.PRIVACY).hide_personal_checkbox().setChecked(False)
    drain(qtbot)  # the page's own work from the change has ended

    result = window.values()

    assert result.display_anonymized is False
    assert result.anonymizer_config is not None
    assert result.restore_all is False


def _enter_key(window: SettingsWindow, value: str = "sk-typed") -> None:
    """Add a row for OPENAI_API_KEY on Online services and type *value* into it."""
    credentials = window.page(SettingsPage.ONLINE_SERVICES)._credentials
    credentials._add_combo.setCurrentIndex(credentials._add_combo.findData("OPENAI_API_KEY"))
    credentials._add_btn.click()
    credentials.field("OPENAI_API_KEY").setText(value)


@pytest.fixture(name="no_openai_key")
def _no_openai_key(monkeypatch) -> None:
    monkeypatch.setattr(
        os, "environ", {k: v for k, v in os.environ.items() if k != "OPENAI_API_KEY"}
    )


@pytest.mark.gui
def test_ok_saves_a_key_pasted_on_the_ai_models_page_a_moment_ago(
    qtbot, monkeypatch, credential_file
) -> None:
    """
    Given  the AI models page on Mistral (EU) with a key pasted, its pause not over yet
    When   OK is pressed
    Then   the key is saved and in use, and closing starts no model list that is thrown away
    """
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
    service = ProviderAddonsService()
    window = _window(
        qtbot,
        SettingsPage.AI_MODELS,
        service=service,
        settings={"correction_provider": "mistral_eu"},
    )
    row = window.page(SettingsPage.AI_MODELS)._shared.key_row()
    row.field.setText("k-pasted")
    row.field.textEdited.emit("k-pasted")
    service.invalidated.clear()

    window.accept()

    assert credential_file["MISTRAL_API_KEY"] == "k-pasted"
    assert service.key("MISTRAL_API_KEY") == "k-pasted"
    assert service.invalidated == []


@pytest.mark.gui
def test_cancelling_forgets_the_lists_fetched_with_a_discarded_key(qtbot, monkeypatch) -> None:
    """
    Given  a key committed in the window and a list cached for the services that share it
    When   the window is cancelled
    Then   the app holds no key again and the cached lists are gone
    """
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
    service = ProviderAddonsService()
    window = _window(
        qtbot,
        SettingsPage.AI_MODELS,
        service=service,
        settings={"correction_provider": "mistral_eu"},
    )
    row = window.page(SettingsPage.AI_MODELS)._shared.key_row()
    row.field.setText("k-wrong")
    row.commit()
    service.seed_cache("mistral", ["from-the-wrong-key"])
    service.seed_cache("mistral_eu", ["from-the-wrong-key"])

    window.reject()

    assert service.held("MISTRAL_API_KEY") is None
    assert service.get_cached_models("mistral") is None
    assert service.get_cached_models("mistral_eu") is None


@pytest.mark.gui
def test_api_keys_are_saved_on_ok_and_not_on_cancel(qtbot, no_openai_key, credential_file) -> None:
    """
    Given  a key typed on the Online services page
    When   the window is cancelled, and in another window the same key is entered and OK pressed
    Then   Cancel stores nothing and the app holds nothing again; OK stores the key and the app
           keeps it in use
    """
    cancelled_service = AddonsCapableService()
    cancelled = _window(qtbot, SettingsPage.ONLINE_SERVICES, service=cancelled_service)
    _enter_key(cancelled)
    cancelled.page(SettingsPage.ONLINE_SERVICES)._credentials.commit()
    assert cancelled_service.key("OPENAI_API_KEY") == "sk-typed"  # used right away
    cancelled.reject()
    assert "OPENAI_API_KEY" not in credential_file
    assert cancelled_service.held("OPENAI_API_KEY") is None

    accepted_service = AddonsCapableService()
    accepted = _window(qtbot, SettingsPage.ONLINE_SERVICES, service=accepted_service)
    _enter_key(accepted)
    accepted.accept()
    assert credential_file["OPENAI_API_KEY"] == "sk-typed"
    assert accepted_service.held("OPENAI_API_KEY") == "sk-typed"


@pytest.mark.gui
def test_escape_and_restore_all_put_the_keys_back(
    qtbot, monkeypatch, no_openai_key, credential_file
) -> None:
    """
    Given  a key typed in the window, and a key already stored by an earlier session
    When   the window is closed with Esc, and another is closed through "Restore defaults → All"
    Then   the app holds no key again both times and the store is untouched
    """
    credential_file["MISTRAL_API_KEY"] = "m-stored"
    escaped_service = AddonsCapableService()
    escaped = _window(qtbot, SettingsPage.ONLINE_SERVICES, service=escaped_service)
    _enter_key(escaped)
    escaped.page(SettingsPage.ONLINE_SERVICES)._credentials.commit()
    qtbot.keyClick(escaped, Qt.Key.Key_Escape)
    assert escaped_service.held("OPENAI_API_KEY") is None

    restoring_service = AddonsCapableService()
    restoring = _window(qtbot, SettingsPage.ONLINE_SERVICES, service=restoring_service)
    _enter_key(restoring)
    restoring.page(SettingsPage.ONLINE_SERVICES)._credentials.commit()
    restoring.done(SettingsWindow.RESTORE_ALL_RESULT)
    assert restoring_service.held("OPENAI_API_KEY") is None
    assert credential_file == {"MISTRAL_API_KEY": "m-stored"}


@pytest.mark.gui
def test_a_key_waiting_for_its_pause_is_not_written_after_cancel(
    qtbot, no_openai_key, credential_file
) -> None:
    """
    Given  a key being typed, so its commit timer is running
    When   the window is cancelled before the pause is over
    Then   nothing is committed afterwards: the app holds no key and the store stays empty
    """
    service = AddonsCapableService()
    window = _window(qtbot, SettingsPage.ONLINE_SERVICES, service=service)
    _enter_key(window, "")
    row = window.page(SettingsPage.ONLINE_SERVICES)._credentials.rows()[0]
    row.field.setText("sk-half")
    row.field.textEdited.emit("sk-half")
    assert row._timer.isActive()

    window.reject()

    assert row._timer.isActive() is False  # the pause was stopped with the page
    assert service.held("OPENAI_API_KEY") is None
    assert credential_file == {}


@pytest.mark.gui
@pytest.mark.criterion("Keep_Api_Keys_Refused_By_The_Keychain")
def test_ok_stores_a_key_and_warns_when_the_keychain_refused_it(
    qtbot, monkeypatch, no_openai_key, credential_file
) -> None:
    """
    Given  a system keychain that refuses to store, and a key typed in the window
    When   OK is pressed
    Then   the key is kept in the settings file and a warning names the service
    """
    from teachers_teammate.infrastructure import credential_store  # noqa: PLC0415

    monkeypatch.setattr(credential_store, "_keyring", lambda: FakeKeyring(refuses_writes=True))
    warned: list[Notice] = []
    monkeypatch.setattr(_dialogs, "notify", lambda _parent, notice: warned.append(notice))
    window = _window(qtbot, SettingsPage.ONLINE_SERVICES)
    _enter_key(window)

    window.accept()

    assert credential_file["OPENAI_API_KEY"] == "sk-typed"
    assert len(warned) == 1
    assert "OpenAI" in warned[0].body or "openai" in warned[0].body.lower()


@pytest.mark.gui
def test_remembered_answers_are_written_back_on_ok_only(qtbot) -> None:
    """
    Given  one remembered "don't ask again" answer taken back on the Privacy page
    When   the window is cancelled, and in another window the answer is taken back and OK pressed
    Then   the answer stays after Cancel and is gone after OK
    """
    from teachers_teammate.domain.data_location import (  # noqa: PLC0415
        DataFlow,
        DataFlowStage,
        DataLocation,
        StageLocation,
    )
    from teachers_teammate.application.sending_answers import (  # noqa: PLC0415
        SendingAnswersService,
    )
    from teachers_teammate.gui._privacy_settings import FlowAcknowledgements  # noqa: PLC0415

    answers = FakeSendingAnswers()
    acks = FlowAcknowledgements(SendingAnswersService(answers))
    online = StageLocation(DataLocation.ONLINE, "Mistral")
    acks.remember(DataFlow((DataFlowStage("correction", online, "text"),)))

    def build() -> SettingsWindow:
        window = SettingsWindow(
            settings_context(AddonsCapableService(), acknowledgements=acks),
            page=SettingsPage.PRIVACY,
        )
        qtbot.addWidget(window)
        window.page(SettingsPage.PRIVACY).sending_tab()._forget_all_btn.click()
        return window

    build().reject()
    assert len(acks.remembered()) == 1

    build().accept()
    assert acks.remembered() == []


# ── shared state between pages ─────────────────────────────────────────────────


@pytest.mark.criterion("Hardware_Profile_Override_Everywhere_The_Same")
def test_the_profile_chosen_on_this_computer_reaches_the_other_pages(qtbot) -> None:
    """
    Given  AI models, This computer and Add-ons built, all on the "auto" profile
    When   "My computer" is changed to a basic computer on This computer
    Then   the "This computer" box of the AI models page (which the recognition picker and both
           AI sections follow) and Add-ons follow, and a page built afterwards starts with it
    """
    window = _window(qtbot, SettingsPage.AI_MODELS)
    window.show_page(SettingsPage.ADDONS)
    window.show_page(SettingsPage.AI_SETUP)
    computer = window.page(SettingsPage.AI_SETUP)

    with qtbot.waitSignal(computer.hardware_setting_changed, timeout=5000):
        computer._hardware_selector._combo.setCurrentText(
            "Basic computer or small graphics card (under 8 GB)"
        )

    models = window.page(SettingsPage.AI_MODELS)
    assert models._computer_box.selector.setting() == "cpu"
    assert models._ocr_picker._hw_selector is models._computer_box.selector
    assert models._shared._hw_selector is models._computer_box.selector
    assert models._review._hw_selector is models._computer_box.selector
    assert window.page(SettingsPage.ADDONS).ollama_models._hardware_selector.setting() == "cpu"
    assert window.values().settings["hardware_profile"] == "cpu"

    window.show_page(SettingsPage.SCAN_QUALITY)  # built later, not affected
    assert window._working["hardware_profile"] == "cpu"


@pytest.mark.criterion("Hardware_Profile_Override_Everywhere_The_Same")
def test_a_page_built_after_a_profile_change_starts_with_it(qtbot) -> None:
    """
    Given  the profile changed on This computer before Add-ons was ever opened
    When   Add-ons is opened
    Then   its read-only profile already shows the new choice
    """
    window = _window(qtbot, SettingsPage.AI_SETUP)
    computer = window.page(SettingsPage.AI_SETUP)
    with qtbot.waitSignal(computer.hardware_setting_changed, timeout=5000):
        computer._hardware_selector._combo.setCurrentText("Graphics card with 16 GB memory or more")

    window.show_page(SettingsPage.ADDONS)

    assert window.page(SettingsPage.ADDONS).ollama_models._hardware_selector.setting() == "16gb"


@pytest.mark.gui
def test_the_server_address_reaches_the_ai_model_sections(qtbot) -> None:
    """
    Given  the AI models page that asked the default server for its models
    When   another server address is entered on This computer (editing finished)
    Then   the recognition picker, both sections and Add-ons use the new address, and the
           shared section (the review is not loaded while it shares the model) asks the new
           server for its models
    """
    asked: list[str] = []

    class _Service(AddonsCapableService):
        def list_provider_models(self, provider: str, *, base_url: str = "") -> list[str]:
            asked.append(base_url)
            return super().list_provider_models(provider, base_url=base_url)

    window = _window(
        qtbot,
        SettingsPage.AI_MODELS,
        service=_Service(),
        settings={"correction_provider": "ollama", "evaluate_provider": "ollama"},
    )
    window.show_page(SettingsPage.ADDONS)
    window.show_page(SettingsPage.AI_SETUP)
    qtbot.waitUntil(lambda: len(asked) >= 1, timeout=5000)
    asked.clear()
    computer = window.page(SettingsPage.AI_SETUP)

    computer._ollama_url.setText("http://192.168.1.50:11434")
    computer._ollama_url.editingFinished.emit()

    models = window.page(SettingsPage.AI_MODELS)
    url = "http://192.168.1.50:11434"
    assert models._ocr_picker._ollama_url == url
    assert models._shared._ollama_url == url
    assert models._review._ollama_url == url
    assert not models._review._loaded
    assert window.page(SettingsPage.ADDONS)._ollama_url == url
    qtbot.waitUntil(lambda: asked.count(url) >= 1, timeout=5000)


@pytest.mark.gui
def test_choosing_a_method_leaves_the_image_preparation_alone(qtbot) -> None:
    """
    Given  AI models and Scan quality built, and Original page chosen on Scan quality
    When   the teacher picks the built-in reader as the recognition method
    Then   Scan quality still shows Original page: the preparation does not depend on the method
    """
    window = _window(qtbot, SettingsPage.SCAN_QUALITY)
    scan = window.page(SettingsPage.SCAN_QUALITY)
    scan.load({"preprocess_method": "none"})
    window.show_page(SettingsPage.AI_MODELS)

    window.page(SettingsPage.AI_MODELS)._ocr_picker.set_engine("ppocr")

    assert scan.values()["preprocess_method"] == "none"
    assert window.values().settings["preprocess_method"] == "none"


# ── preview ────────────────────────────────────────────────────────────────────


@pytest.mark.gui
def test_the_preview_builds_the_whole_config_from_both_ocr_parts(qtbot) -> None:
    """
    Given  AI models and Scan quality built, with another method, model and preset
    When   Preview… is pressed on Scan quality
    Then   the window emits an OcrConfig holding the method and model from AI
           models and the preparation from Scan quality
    """
    window = _window(qtbot, SettingsPage.AI_MODELS)
    models = window.page(SettingsPage.AI_MODELS)
    models._ocr_picker.set_engine("ppocr")
    window.show_page(SettingsPage.SCAN_QUALITY)
    scan = window.page(SettingsPage.SCAN_QUALITY)
    scan.load({"preprocess_method": "none"})
    scan._controls._pdf_dpi.setValue(144)

    with qtbot.waitSignal(window.preprocess_preview_requested, timeout=2000) as blocker:
        scan.preview_requested.emit()

    config = blocker.args[0]
    assert isinstance(config, OcrConfig)
    assert config.engine == "ppocr"
    assert config.temperature == 0.0  # fixed in the app
    assert config.preprocess_method == "none"
    assert config.pdf_render_dpi == 144


@pytest.mark.gui
def test_the_preview_uses_the_saved_recognition_choice_when_ai_models_is_unbuilt(qtbot) -> None:
    """
    Given  Scan quality opened first and AI models never opened, with a saved method
    When   Preview… is pressed
    Then   the OcrConfig uses the saved method
    """
    window = _window(
        qtbot,
        SettingsPage.SCAN_QUALITY,
        settings={"ocr_engine": "ppocr"},
    )
    scan = window.page(SettingsPage.SCAN_QUALITY)

    with qtbot.waitSignal(window.preprocess_preview_requested, timeout=2000) as blocker:
        scan.preview_requested.emit()

    config = blocker.args[0]
    assert config.engine == "ppocr"


# ── deep links ─────────────────────────────────────────────────────────────────


@pytest.mark.gui
@pytest.mark.parametrize("focus", [FOCUS_SENDING, FOCUS_DETECTION, FOCUS_PATTERNS])
def test_privacy_deep_links_land_on_their_tab(qtbot, focus: str) -> None:
    """
    Given  a caller asking for the sending, detection or patterns part of Privacy
    When   the window is opened with that focus
    Then   the Privacy page shows the matching tab
    """
    window = _window(qtbot, SettingsPage.PRIVACY, focus=focus)

    assert _privacy_tab(window) == _PRIVACY_TAB_INDEX[focus]


@pytest.mark.gui
def test_a_deep_link_into_an_open_window_switches_page_and_tab(qtbot) -> None:
    """
    Given  the window open on AI models
    When   show_page is called for Add-ons with the reading-models focus
    Then   Add-ons is built and shown on the reading-models tab
    """
    window = _window(qtbot, SettingsPage.AI_MODELS)

    window.show_page(SettingsPage.ADDONS, FOCUS_READING_MODELS)

    assert window.current_page() is SettingsPage.ADDONS
    assert window.page(SettingsPage.ADDONS)._tabs.currentIndex() == AddonsPage.TAB_READING_MODELS
    assert window._sidebar.currentRow() == 6


@pytest.mark.gui
def test_a_provider_preselect_opens_online_services_with_the_package_ticked(qtbot) -> None:
    """
    Given  a caller asking for Add-ons with provider:mistral preselected
    When   the window is opened and what is installed has been detected
    Then   the Online AI services tab is shown with the Mistral package ticked
    """
    service = ProviderAddonsService()
    service.missing = {"mistral": "langchain-mistralai", "openai": "langchain-openai"}
    window = _window(
        qtbot,
        SettingsPage.ADDONS,
        service=service,
        preselect=[InstallItem(InstallKind.PROVIDER, "mistral")],
    )
    addons = window.page(SettingsPage.ADDONS)

    qtbot.waitUntil(
        lambda: addons.providers.checkboxes[
            InstallItem(InstallKind.PROVIDER, "mistral")
        ].isChecked(),
        timeout=5000,
    )

    assert addons._tabs.currentIndex() == AddonsPage.TAB_ONLINE_SERVICES
    assert not addons.providers.checkboxes[InstallItem(InstallKind.PROVIDER, "openai")].isChecked()


@pytest.mark.gui
def test_the_api_keys_focus_brings_the_keys_into_view(qtbot, monkeypatch) -> None:
    """
    Given  a caller asking for the API keys on AI models
    When   the window is opened with that focus
    Then   the page scrolls the keys group into view
    """
    from PySide6.QtWidgets import QScrollArea  # noqa: PLC0415

    seen: list[object] = []
    monkeypatch.setattr(
        QScrollArea, "ensureWidgetVisible", lambda self, widget, *a, **k: seen.append(widget)
    )

    window = _window(qtbot, SettingsPage.ONLINE_SERVICES, focus=FOCUS_API_KEYS)
    window.show()
    qtbot.waitUntil(lambda: bool(seen), timeout=2000)

    assert seen[-1] is window.page(SettingsPage.ONLINE_SERVICES)._credentials


@pytest.mark.gui
def test_download_a_model_on_this_computer_opens_add_ons(qtbot) -> None:
    """
    Given  the This computer page
    When   "Download a model…" is pressed
    Then   the window shows Add-ons on the local models tab
    """
    window = _window(qtbot, SettingsPage.AI_SETUP)

    window.page(SettingsPage.AI_SETUP)._download_model_btn.click()

    assert window.current_page() is SettingsPage.ADDONS
    assert window.page(SettingsPage.ADDONS)._tabs.currentIndex() == AddonsPage.TAB_LOCAL_MODELS


@pytest.mark.gui
def test_the_change_link_on_add_ons_opens_this_computer(qtbot) -> None:
    """
    Given  the Add-ons page with its read-only "My computer" line
    When   "change…" is clicked
    Then   the window shows This computer
    """
    window = _window(qtbot, SettingsPage.ADDONS)

    window.page(SettingsPage.ADDONS).ollama_models._profile_line.change_link.linkActivated.emit(
        "change"
    )

    assert window.current_page() is SettingsPage.AI_SETUP


@pytest.mark.criterion("Runtime_Addon_Installation_Installs_Without_A_Terminal")
def test_a_package_hint_install_switches_to_add_ons_and_the_hint_goes_after_the_install(
    qtbot, monkeypatch
) -> None:
    """
    Given  Mistral chosen for proofreading with its package missing, on the AI models page
    When   the hint's "Install…" is pressed, and the install later finishes
    Then   the window switches to Add-ons with the Mistral package preselected (no dialog), and
           after packages_changed the hint is gone and the main window is told
    """
    monkeypatch.setenv("MISTRAL_API_KEY", "k-test")
    service = ProviderAddonsService()
    service.missing = {"mistral": "langchain-mistralai"}
    window = _window(
        qtbot,
        SettingsPage.AI_MODELS,
        service=service,
        settings={"correction_provider": "mistral"},
    )
    models = window.page(SettingsPage.AI_MODELS)
    hint = models._shared._package_hint
    assert not hint.isHidden()

    hint._button.click()

    assert window.current_page() is SettingsPage.ADDONS
    addons = window.page(SettingsPage.ADDONS)
    assert addons._tabs.currentIndex() == AddonsPage.TAB_ONLINE_SERVICES
    qtbot.waitUntil(
        lambda: addons.providers.checkboxes[
            InstallItem(InstallKind.PROVIDER, "mistral")
        ].isChecked(),
        timeout=5000,
    )

    service.missing = {}  # the install finished
    with qtbot.waitSignal(window.packages_changed, timeout=2000):
        addons.packages_changed.emit()

    assert hint.isHidden()


# ── restore defaults ───────────────────────────────────────────────────────────


@pytest.mark.gui
def test_restore_this_page_resets_only_that_page(qtbot, scripted_box) -> None:
    """
    Given  changed values on Scan quality and AI models
    When   "Restore defaults…" is answered with "This page" on Scan quality
    Then   Scan quality shows the defaults, AI models keeps its values, and the window stays open
    """
    window = _window(qtbot, SettingsPage.AI_MODELS)
    window.page(SettingsPage.AI_MODELS)._ocr_picker.set_engine("ppocr")
    window.show_page(SettingsPage.SCAN_QUALITY)
    scan = window.page(SettingsPage.SCAN_QUALITY)
    scan._controls._pdf_dpi.setValue(600)
    scripted_box.answers = ["This page"]

    window._restore_btn.click()

    assert scan.values()["pdf_render_dpi"] == DEFAULTS["pdf_render_dpi"]
    assert window.page(SettingsPage.AI_MODELS).values()["ocr_engine"] == "ppocr"
    assert window.values().restore_all is False
    assert window.result() == 0


@pytest.mark.gui
def test_restore_this_page_on_privacy_keeps_the_remembered_answers(qtbot, scripted_box) -> None:
    """
    Given  the Privacy page with the hiding choice switched off
    When   "Restore defaults…" is answered with "This page"
    Then   the hiding choice is back to its default; the remembered answers are untouched
    """
    window = _window(qtbot, SettingsPage.PRIVACY)
    privacy = window.page(SettingsPage.PRIVACY)
    privacy.hide_personal_checkbox().setChecked(False)
    scripted_box.answers = ["This page"]

    window._restore_btn.click()

    assert privacy.display_anonymized() is True


@pytest.mark.gui
def test_restore_this_page_is_disabled_on_add_ons(qtbot, scripted_box) -> None:
    """
    Given  the Add-ons page, where installs take effect at once
    When   "Restore defaults…" is pressed
    Then   the "This page" choice is disabled (there is nothing to restore)
    """
    window = _window(qtbot, SettingsPage.ADDONS)
    scripted_box.answers = ["Cancel"]

    window._restore_btn.click()

    [question] = scripted_box.questions
    assert _choice(question, "This page").enabled is False
    assert _choice(question, "All settings").enabled is True


@pytest.mark.gui
def test_restore_on_add_ons_does_not_promise_a_change_on_ok(qtbot, scripted_box) -> None:
    """
    Given  the Add-ons page and, for comparison, Scan quality
    When   "Restore defaults…" is pressed on each
    Then   Scan quality says its values are saved with OK; Add-ons says it has nothing to
           restore instead of promising a change
    """
    window = _window(qtbot, SettingsPage.ADDONS)
    scripted_box.answers = ["Cancel", "Cancel"]

    window._restore_btn.click()
    window.show_page(SettingsPage.SCAN_QUALITY)
    window._restore_btn.click()

    addons_question, scan_question = scripted_box.questions
    assert addons_question.informative == dlg.restore_settings(applies_immediately=True).informative
    assert scan_question.informative == dlg.restore_settings(applies_immediately=False).informative


@pytest.mark.gui
def test_restoring_scan_quality_shows_the_defaults(qtbot, scripted_box) -> None:
    """
    Given  Original page chosen and another PDF resolution on Scan quality
    When   "Restore defaults…" is answered with "This page"
    Then   the preparation is Automatic again and the resolution is the default
    """
    window = _window(
        qtbot,
        SettingsPage.SCAN_QUALITY,
        settings={"preprocess_method": "none", "pdf_render_dpi": 600},
    )
    scan = window.page(SettingsPage.SCAN_QUALITY)
    scripted_box.answers = ["This page"]

    window._restore_btn.click()

    assert scan.values()["preprocess_method"] == "auto"
    assert scan.values()["pdf_render_dpi"] == DEFAULTS["pdf_render_dpi"]


@pytest.mark.gui
def test_restore_all_needs_a_second_confirmation_and_closes_with_a_special_result(
    qtbot, scripted_box
) -> None:
    """
    Given  the window open on any page
    When   "Restore defaults…" is answered with "All settings" and the second question with
           "Reset everything"
    Then   the window closes with the restore-all result, asks the second question,
           and the result says restore_all
    """
    window = _window(qtbot, SettingsPage.AI_MODELS)
    scripted_box.answers = ["All settings", "Reset everything"]

    window._restore_btn.click()

    assert window.result() == SettingsWindow.RESTORE_ALL_RESULT
    assert window.values().restore_all is True
    confirm = scripted_box.questions[-1]
    assert "including the choices in the main window" in confirm.body
    assert "saved API keys are kept" in confirm.body


@pytest.mark.gui
def test_cancelling_the_second_confirmation_resets_nothing(qtbot, scripted_box) -> None:
    """
    Given  "All settings" chosen
    When   the second question is answered with Cancel
    Then   the window stays open and the result does not ask for a reset
    """
    window = _window(qtbot, SettingsPage.AI_MODELS)
    scripted_box.answers = ["All settings", "Cancel"]

    window._restore_btn.click()

    assert window.result() == 0
    assert window.values().restore_all is False


@pytest.mark.gui
def test_cancelling_restore_defaults_changes_nothing(qtbot, scripted_box) -> None:
    """
    Given  a changed value
    When   "Restore defaults…" is cancelled
    Then   the value is unchanged
    """
    window = _window(qtbot, SettingsPage.SCAN_QUALITY)
    scan = window.page(SettingsPage.SCAN_QUALITY)
    scan._controls._pdf_dpi.setValue(600)
    scripted_box.answers = ["Cancel"]

    window._restore_btn.click()

    assert scan.values()["pdf_render_dpi"] == 600


# ── footer ─────────────────────────────────────────────────────────────────────


@pytest.mark.gui
def test_the_add_ons_note_shows_only_on_add_ons(qtbot) -> None:
    """
    Given  the Settings window
    When   Add-ons is shown, and then another page
    Then   the note "Downloads and installs start right away…" is visible only on Add-ons
    """
    window = _window(qtbot, SettingsPage.AI_MODELS)
    window.show()
    assert not window._addons_note.isVisible()

    window.show_page(SettingsPage.ADDONS)
    assert window._addons_note.isVisible()
    assert ADDONS_CANCEL_NOTE in window._addons_note.text()

    window.show_page(SettingsPage.PRIVACY)
    assert not window._addons_note.isVisible()


@pytest.mark.gui
def test_ok_is_not_the_default_button_on_add_ons(qtbot) -> None:
    """
    Given  the Settings window
    When   Add-ons is shown (where Enter in "Add a model by name" must only add the model)
    Then   OK is not the default button there, and is again on the other pages
    """
    from PySide6.QtWidgets import QDialogButtonBox  # noqa: PLC0415

    window = _window(qtbot, SettingsPage.ADDONS)
    ok = window._buttons.button(QDialogButtonBox.StandardButton.Ok)
    assert not ok.isDefault() and not ok.autoDefault()

    window.show_page(SettingsPage.PRIVACY)
    assert ok.autoDefault()


@pytest.mark.gui
def test_enter_in_a_field_on_add_ons_does_not_close_the_window(qtbot, monkeypatch) -> None:
    """
    Given  the Settings window opened straight on Add-ons and really shown (Qt then picks a
           default button for the dialog)
    When   Enter is pressed in "Add a model by name"
    Then   no button of the window is the default, and the window stays open
    """
    from PySide6.QtTest import QTest  # noqa: PLC0415
    from PySide6.QtWidgets import QPushButton  # noqa: PLC0415

    monkeypatch.setattr(_model_fetch.ModelFetcher, "start", lambda self, *a, **k: None)
    window = _window(qtbot, SettingsPage.ADDONS)
    window.show()
    qtbot.waitExposed(window)

    assert [b.text() for b in window.findChildren(QPushButton) if b.isDefault()] == []
    field = _addons(window).ollama_models._ollama_custom_input
    field.setFocus()
    QTest.keyClick(field, Qt.Key.Key_Return)

    assert window.isVisible()


@pytest.mark.gui
def test_ok_is_the_default_button_again_after_leaving_add_ons(qtbot, monkeypatch) -> None:
    """
    Given  a shown Settings window that was on Add-ons
    When   another page is shown
    Then   OK is the default button again
    """
    from PySide6.QtWidgets import QDialogButtonBox  # noqa: PLC0415

    monkeypatch.setattr(_model_fetch.ModelFetcher, "start", lambda self, *a, **k: None)
    window = _window(qtbot, SettingsPage.ADDONS)
    window.show()
    qtbot.waitExposed(window)

    window.show_page(SettingsPage.PRIVACY)

    ok = window._buttons.button(QDialogButtonBox.StandardButton.Ok)
    assert ok.isDefault()


@pytest.mark.gui
def test_a_finished_install_does_not_reset_the_image_preparation(qtbot, monkeypatch) -> None:
    """
    Given  saved settings with the built-in reader and the image preparation "none", both pages built
    When   an install finishes and every page looks again (the recognition method itself
           did not change)
    Then   the image preparation is still "none", not the method's default
    """
    monkeypatch.setattr(_model_fetch.ModelFetcher, "start", lambda self, *a, **k: None)
    window = _window(
        qtbot,
        SettingsPage.SCAN_QUALITY,
        settings={"ocr_engine": "ppocr", "preprocess_method": "none"},
    )
    window.show_page(SettingsPage.AI_MODELS)
    scan = window.page(SettingsPage.SCAN_QUALITY)
    assert scan.values()["preprocess_method"] == "none"

    window._on_packages_changed()

    assert scan.values()["preprocess_method"] == "none"


@pytest.mark.gui
def test_a_finished_install_leaves_an_unbuilt_scan_page_alone(qtbot, monkeypatch) -> None:
    """
    Given  saved settings with the built-in reader and the image preparation "none", Scan quality
           never opened
    When   an install finishes and every built page looks again
    Then   no image preparation is carried into the result (an unvisited page changes nothing)
    """
    monkeypatch.setattr(_model_fetch.ModelFetcher, "start", lambda self, *a, **k: None)
    window = _window(
        qtbot,
        SettingsPage.AI_MODELS,
        settings={"ocr_engine": "ppocr", "preprocess_method": "none"},
    )

    window._on_packages_changed()

    assert "preprocess_method" not in window.values().settings


# ── validity ───────────────────────────────────────────────────────────────────


@pytest.mark.gui
def test_an_invalid_pattern_disables_ok_and_blocks_accepting(qtbot) -> None:
    """
    Given  the Privacy page with a valid pattern
    When   the pattern is broken, then fixed
    Then   OK is disabled and accept() does nothing while it is broken, and works again after
    """
    from PySide6.QtWidgets import QDialogButtonBox  # noqa: PLC0415

    window = _window(qtbot, SettingsPage.PRIVACY)
    rules = window.page(SettingsPage.PRIVACY).rules()
    ok = window._buttons.button(QDialogButtonBox.StandardButton.Ok)
    rules.set_config(AnonymizerConfig(patterns=(("ID", r"\d+"),)))
    assert ok.isEnabled()

    rules._table.item(0, 1).setText("[open")
    assert not ok.isEnabled()
    window.accept()
    assert window.result() == 0

    rules._table.item(0, 1).setText(r"\d+")
    assert ok.isEnabled()
    window.accept()
    assert window.result() == 1


# ── closing ────────────────────────────────────────────────────────────────────


class _Busy(QThread):
    """A thread that stands in for a running pip install."""

    def __init__(self) -> None:
        super().__init__()
        self.release = threading.Event()

    def run(self) -> None:
        self.release.wait(5)


@pytest.mark.gui
def test_closing_waits_while_an_install_runs(qtbot, scripted_box) -> None:
    """
    Given  a pip install or language-model download running on Add-ons
    When   OK, Cancel and Restore → All are tried
    Then   the window stays open and says why, nothing is shut down, and once the install has
           finished the window closes
    """
    window = _window(qtbot, SettingsPage.ADDONS)
    addons = _addons(window)
    shut_down: list[bool] = []
    addons.shutdown = lambda: shut_down.append(True)  # ty: ignore[invalid-assignment]
    busy = _Busy()
    addons._round.busy = busy.isRunning  # ty: ignore[invalid-assignment]  # stands in for pip
    busy.start()
    try:
        window.accept()
        window.reject()
        scripted_box.answers = ["All settings", "Reset everything"]
        window._restore_btn.click()

        assert window.result() == 0
        assert window.values().restore_all is False
        assert len(scripted_box.notices) == 3
        assert INSTALLATION_RUNNING in scripted_box.notices[0].body
        assert shut_down == []
    finally:
        busy.release.set()
        busy.wait(5000)

    window.reject()
    assert shut_down == [True]


@pytest.mark.gui
def test_closing_shuts_down_every_built_page(qtbot) -> None:
    """
    Given  a window with several pages built
    When   it is closed
    Then   shutdown() is called on each built page and on no unbuilt one
    """
    window = _window(qtbot, SettingsPage.AI_MODELS)
    window.show_page(SettingsPage.AI_SETUP)
    window.show_page(SettingsPage.ADDONS)
    drain(qtbot)  # every built page has asked what it needed before it is watched
    shut_down: list[SettingsPage] = []
    for page in window.built_pages():
        built = window.page(page)
        built.shutdown = lambda p=page: shut_down.append(p)  # ty: ignore[invalid-assignment]

    window.reject()

    assert sorted(shut_down) == sorted(
        [SettingsPage.AI_MODELS, SettingsPage.AI_SETUP, SettingsPage.ADDONS]
    )


@pytest.mark.gui
def test_closing_does_not_wait_for_a_running_model_fetch(qtbot) -> None:
    """
    Given  an AI models page whose model list is still being fetched
    When   the window is closed and the list arrives afterwards
    Then   closing did not wait for it, and the late list no longer reaches the page
    """
    release = threading.Event()
    started = threading.Event()

    class _Slow(AddonsCapableService):
        def list_provider_models(self, provider: str, *, base_url: str = "") -> list[str]:
            started.set()
            release.wait(10)
            return [f"{provider}-model"]

    window = _window(
        qtbot,
        SettingsPage.AI_MODELS,
        service=_Slow(),
        settings={"correction_provider": "ollama"},
    )
    section = window.page(SettingsPage.AI_MODELS)._shared
    assert started.wait(5), "the model list was never asked for"

    window.reject()
    release.set()
    drain(qtbot)  # the late answer arrived, and was dropped

    assert section._guidance._models == []


# ── remembered window state ────────────────────────────────────────────────────


@pytest.mark.gui
def test_the_window_remembers_the_last_page_and_its_size(qtbot) -> None:
    """
    Given  a window closed on This computer
    When   a new window is built, and "All settings…" asks for the last page
    Then   last_page() names This computer and the geometry was stored
    """
    assert last_page() is SettingsPage.AI_MODELS  # nothing stored yet

    window = _window(qtbot, SettingsPage.AI_SETUP)
    window.reject()

    assert last_page() is SettingsPage.AI_SETUP
    assert _MemoryQSettings.shared[window_module.GEOMETRY_KEY] is not None


@pytest.mark.gui
def test_an_unknown_stored_page_falls_back_to_ai_models(qtbot) -> None:
    """
    Given  a stored page name from a different version
    When   last_page() is asked
    Then   AI models is returned
    """
    _MemoryQSettings.shared[window_module.LAST_PAGE_KEY] = "no_such_page"

    assert last_page() is SettingsPage.AI_MODELS


@pytest.mark.gui
def test_a_maximized_window_never_shows_a_small_frame(qtbot) -> None:
    """
    Given  a saved geometry that is maximized
    When   the window is shown
    Then   it is maximized and no frame it drew was smaller than the screen
    """
    from PySide6.QtCore import QEvent, QObject  # noqa: PLC0415
    from PySide6.QtWidgets import QApplication, QWidget  # noqa: PLC0415

    donor = QWidget()
    qtbot.addWidget(donor)
    donor.setGeometry(QRect(100, 100, 760, 680))
    donor.setWindowState(Qt.WindowState.WindowMaximized)
    _MemoryQSettings.shared[window_module.GEOMETRY_KEY] = donor.saveGeometry()

    window = _window(qtbot)
    sizes: list[tuple[int, int]] = []

    class _Watcher(QObject):
        def eventFilter(self, watched: QObject, event: QEvent) -> bool:
            if event.type() == QEvent.Type.Resize:
                sizes.append((watched.width(), watched.height()))
            return False

    watcher = _Watcher()
    window.installEventFilter(watcher)
    window.show()
    qtbot.waitExposed(window)

    screen = window.screen() or QApplication.primaryScreen()
    available = screen.availableGeometry()
    assert window.isMaximized()
    assert sizes, "the window was never resized"
    assert all(w >= available.width() and h >= available.height() for w, h in sizes)


@pytest.mark.gui
def test_the_window_is_sized_for_a_screen(qtbot) -> None:
    """
    Given  the Settings window
    When   it is created
    Then   it is about 960 x 680 (or smaller on a small screen)
    """
    window = _window(qtbot)

    assert window.width() <= 960
    assert window.height() <= 680
    assert window.width() >= 600


def test_every_page_class_declares_its_enum_value(qtbot) -> None:
    """
    Given  the page classes the window builds
    When   their page and title are read
    Then   each declares the enum value it is registered under and the sidebar title
    """
    for page, cls in window_module._PAGE_CLASSES.items():
        assert cls.page is page
        assert cls.title == PAGE_TITLES[page]
        assert cls.description


@pytest.mark.gui
def test_the_result_carries_the_turn_on_of_personal_info_removal(qtbot, monkeypatch) -> None:
    """
    Given  the AI models page where an online service was chosen with removal off, and a
           second window where AI models was never opened
    When   the results are read
    Then   the first asks to turn "Remove personal info" on, the second does not
    """
    from teachers_teammate.gui.settings._ai_models_page import PrivacyLineState  # noqa: PLC0415

    monkeypatch.setenv("OPENAI_API_KEY", "sk-x")
    window = _window(qtbot, SettingsPage.AI_MODELS, settings={"anonymization_enabled": False})
    models = window.page(SettingsPage.AI_MODELS)
    index = models._shared._provider.findData("openai")
    models._shared._provider.setCurrentIndex(index)
    assert models._privacy_state is PrivacyLineState.WILL_TURN_ON

    assert window.values().turn_on_anonymization is True

    never = _window(qtbot, SettingsPage.SCAN_QUALITY)
    assert never.values().turn_on_anonymization is False


@pytest.mark.gui
def test_the_speed_test_measures_the_models_chosen_on_ai_models(qtbot) -> None:
    """
    Given  the Settings window with both AI models and This computer opened
    When   the speed test on This computer asks for the settings it measures
    Then   it gets those of the AI models page as it is shown now, with the server address
    """
    window = _window(qtbot, SettingsPage.AI_MODELS)
    window.show_page(SettingsPage.AI_SETUP)
    window.show_page(SettingsPage.AI_MODELS)
    drain(qtbot)  # both pages have asked what they needed
    models = window.page(SettingsPage.AI_MODELS)
    setup = window.page(SettingsPage.AI_SETUP)
    assert isinstance(models, AiModelsPage)
    assert isinstance(setup, AiSetupPage)

    measured = setup._speed_panel._settings_provider()

    assert measured["ocr_model"] == models.speed_settings()["ocr_model"]
    assert measured["ollama_url"] == setup._url


@pytest.mark.gui
def test_a_measurement_on_this_computer_refreshes_the_line_on_ai_models(qtbot) -> None:
    """
    Given  the Settings window with both pages opened
    When   a speed test on This computer reports a measurement
    Then   the speed line on AI models is redrawn
    """
    window = _window(qtbot, SettingsPage.AI_MODELS)
    window.show_page(SettingsPage.AI_SETUP)
    window.show_page(SettingsPage.AI_MODELS)
    drain(qtbot)  # both pages have asked what they needed
    models = window.page(SettingsPage.AI_MODELS)
    setup = window.page(SettingsPage.AI_SETUP)
    assert isinstance(models, AiModelsPage)
    assert isinstance(setup, AiSetupPage)
    redrawn: list[bool] = []
    models._computer_box.refresh_speed = lambda: redrawn.append(True)  # type: ignore[method-assign]  # ty: ignore[invalid-assignment]

    setup.speed_measured.emit()

    assert redrawn == [True]


@pytest.mark.gui
def test_a_page_that_fills_the_window_is_not_scrolled(qtbot) -> None:
    """
    Given  the Add-ons page, which fills the window instead of scrolling
    When   its container is inspected
    Then   no scroll area sits between the page and the container, so its action row stays
           at the bottom of the window
    """
    from PySide6.QtWidgets import QScrollArea  # noqa: PLC0415

    window = _window(qtbot, SettingsPage.ADDONS)

    container = window._containers[SettingsPage.ADDONS]
    parent = window.page(SettingsPage.ADDONS).parentWidget()
    while parent is not None and parent is not container:
        assert not isinstance(parent, QScrollArea)
        parent = parent.parentWidget()
