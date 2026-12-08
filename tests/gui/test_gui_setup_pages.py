"""GUI tests for the assistant's pages: what each one asks and what it hands back."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import replace
from typing import Any

from PySide6.QtCore import QObject, QPoint, Signal
from PySide6.QtWidgets import QDialog, QLabel, QLayout, QScrollArea, QWidget
import pytest

from teachers_teammate.application.data_flow import llm_location
from teachers_teammate.application.ai_resources import (
    DownloadKind,
    HandIn,
    PlannedDownload,
    PlannedStep,
    ProofreadingPlace,
    SetupPlan,
)
from teachers_teammate.settings_schema import DEFAULTS
from teachers_teammate.domain.anonymization import SECONDARY_MODEL_NONE
from teachers_teammate.domain.data_location import DataRegion
from teachers_teammate.domain.install_item import (
    PAGE_MODELS_ITEM,
    READER_ITEM,
    InstallItem,
    InstallKind,
)
from teachers_teammate.domain.hardware_profile import HardwareProfile
from teachers_teammate.domain.model_catalog import DEFAULT_OCR_MODEL
from teachers_teammate.domain.model_fit import (
    RECOMMENDED,
    DiskVerdict,
    ModelRating,
    Suitability,
)
from teachers_teammate.domain.model_tags import short_model_name
from teachers_teammate.domain.providers import ProviderInfo
from teachers_teammate.texts.addons import PAGE_MODELS_PROGRESS_STATUS
from teachers_teammate.texts import privacy as privacy_text
from teachers_teammate.texts.privacy import PLACE_OWN_SERVER, PLACE_THIS_COMPUTER
from teachers_teammate.gui.setup import SetupAssistant, SetupContext
from teachers_teammate.gui.setup._flow import ORDER, SetupPageId
from teachers_teammate.gui.setup._pages import _fit_words
from teachers_teammate.texts.setup import (
    CLASSES_NAME,
    DONE_DONE,
    DONE_FAILED,
    DONE_PROGRESS,
    DONE_RUNNING,
    DONE_WAITING,
    FIT_VERY_SLOW,
    FIT_WORDS,
    HANDWRITTEN,
    PAGE_MODELS_DETAIL,
    PAGE_MODELS_NAME,
    PRIVACY_ALREADY_ON,
    PRIVACY_HAS_DETECTION,
    PRIVACY_NEEDS_DETECTION,
    ROW_CLASSES,
    ROW_DOWNLOADED,
    ROW_INSTALLED,
    ROW_KEEPS_OWN,
    ROW_KEPT,
    ROW_KEY_MISSING,
    ROW_OFF,
    ROW_SAME_MODEL,
    SIZE_GB,
    STEP_NAMES,
    SUMMARY_DISK_SHORT,
    SUMMARY_DOWNLOADS_TOTAL,
    SUMMARY_FAILED,
    SUMMARY_NO_DOWNLOADS,
    SUGGESTION,
    SUGGESTION_DOWNLOADED,
    TYPED,
)
from teachers_teammate.gui.setup._summary import SummaryRow, SummaryRows, summary_rows
from teachers_teammate.texts import setup as setup_text

from tests._places import locate
from tests._qt_events import deliver_queued_events

from ._service_stubs import services_of, setup_context
from ._settings_stubs import SetupAppService


def _context(
    service: SetupAppService,
    *,
    start_language: str = "",
    first_start: bool = False,
    **settings: Any,
) -> SetupContext:
    """Return a context over *service* with the given settings keys overridden.

    *start_language* is what the main window hands in (the system language on a first start);
    a ``language`` keyword is the saved setting instead.
    """
    values: dict[str, Any] = dict(DEFAULTS)
    values.update(settings)
    return setup_context(
        service,
        values,
        language=start_language,
        first_start=first_start,
    )


def _assistant(qtbot, context: SetupContext) -> SetupAssistant:
    """Build the assistant for *context* and register it with qtbot."""
    assistant = SetupAssistant(context)
    qtbot.addWidget(assistant)
    return assistant


def _page(assistant: SetupAssistant, page_id: SetupPageId):
    """Return the page of *page_id*."""
    return assistant._pages[page_id]


def _summary(qtbot, service: SetupAppService):
    """Return the assistant and its summary page over *service*."""
    assistant = _assistant(qtbot, _context(service))
    return assistant, _page(assistant, SetupPageId.SUMMARY)


def _show_plan(page, assistant: SetupAssistant) -> SetupPlan:
    """Work the setup plan out for the assistant's answers and put it on *page*."""
    plan = assistant._context.setup.plan_setup(
        assistant.answers(), dict(assistant._context.settings)
    )
    page._on_plan(plan, None)
    return plan


def _choose_online(assistant: SetupAssistant) -> None:
    """Walk to the privacy page the way the wizard does: proofreading at an online service."""
    proofreading = _page(assistant, SetupPageId.PROOFREADING)
    proofreading.initializePage()
    proofreading._online.setChecked(True)


#: The pip package of the OpenAI service, which the setup plan installs.
OPENAI_PACKAGE = InstallItem(InstallKind.PACKAGE, "langchain-openai")


def _round_item(name: str) -> InstallItem:
    """Return the install round's item for a download of the setup plan, named by its own name."""
    if name == PAGE_MODELS_ITEM.name:
        return PAGE_MODELS_ITEM
    if name == READER_ITEM.name:
        return READER_ITEM
    return InstallItem(InstallKind.OLLAMA, name)


# ── Your classes ──────────────────────────────────────────────────────────────


def test_the_classes_page_starts_on_the_system_language_on_a_first_start(qtbot) -> None:
    """
    Given  a first start, where the main window found the system language
    When   the classes page is built
    Then   it shows that language, because no settings file names one yet
    """
    assistant = _assistant(
        qtbot, _context(SetupAppService(), start_language="German", first_start=True)
    )
    assert _page(assistant, SetupPageId.CLASSES).language() == "German"


def test_the_classes_page_starts_on_the_saved_language_otherwise(qtbot) -> None:
    """
    Given  a settings file that names French
    When   the assistant is opened from the Tools menu
    Then   the classes page shows French, so the answers start from the current settings
    """
    assistant = _assistant(qtbot, _context(SetupAppService(), language="French"))
    assert _page(assistant, SetupPageId.CLASSES).language() == "French"


def test_the_classes_page_starts_on_what_the_students_hand_in(qtbot) -> None:
    """
    Given  a settings file with text recognition off
    When   the classes page is built
    Then   "Only typed texts" is chosen, so the answers start from the current settings
    """
    assistant = _assistant(qtbot, _context(SetupAppService(), recognition_enabled=False))
    assert _page(assistant, SetupPageId.CLASSES).hand_in() is HandIn.TYPED


# ── The AI on this computer ───────────────────────────────────────────────────


def test_the_local_ai_page_hides_the_address_for_this_computer(qtbot) -> None:
    """
    Given  Ollama on this computer
    When   the local AI page is built
    Then   the address field and "Find…" are disabled, because there is nothing to type
    """
    assistant = _assistant(qtbot, _context(SetupAppService(), ollama_url="http://127.0.0.1:11434"))
    page = _page(assistant, SetupPageId.LOCAL_AI)
    assert page.ollama_url() == "http://127.0.0.1:11434"
    assert not page._url.isEnabled()
    assert not page._find.isEnabled()


def test_the_local_ai_page_shows_the_address_of_a_server_elsewhere(qtbot) -> None:
    """
    Given  Ollama on a server at school
    When   the local AI page is built
    Then   the address field and "Find…" are usable, and the address is the saved one
    """
    assistant = _assistant(qtbot, _context(SetupAppService(), ollama_url="http://gpu-box:11434"))
    page = _page(assistant, SetupPageId.LOCAL_AI)
    assert page.ollama_url() == "http://gpu-box:11434"
    assert page._url.isEnabled()
    assert page._find.isEnabled()


def test_find_opens_the_search_dialog(qtbot, monkeypatch) -> None:
    """
    Given  the local AI page with a server elsewhere
    When   "Find…" is pressed
    Then   the search dialog opens, and it searches this computer only until its own
           network button is pressed
    """
    from teachers_teammate.gui.setup import _pages  # noqa: PLC0415

    opened: list[dict[str, Any]] = []

    class _Dialog(QDialog):
        """Records how it was opened; the real dialog searches this computer at once."""

        server_chosen = Signal(str)

        def __init__(self, service, parent, **kwargs) -> None:
            super().__init__(parent)
            opened.append({"service": service, "parent": parent, **kwargs})

        def exec(self) -> int:
            return QDialog.DialogCode.Rejected

    monkeypatch.setattr(_pages, "ServerSearchDialog", _Dialog)
    assistant = _assistant(qtbot, _context(SetupAppService(), ollama_url="http://gpu-box:11434"))
    _page(assistant, SetupPageId.LOCAL_AI)._find.click()
    assert len(opened) == 1
    assert "start_search" not in opened[0]  # the dialog's own default: this computer only


# ── Proofreading ──────────────────────────────────────────────────────────────


def test_the_fit_wording_says_how_the_model_runs_here() -> None:
    """
    Given  a rating for each suitability
    When   the fit wording is asked for
    Then   it names the fit in plain words, and a model that spills to the processor
           says it runs very slowly
    """
    for suitability, words in FIT_WORDS.items():
        step = PlannedStep(
            stage="correction",
            provider="ollama",
            model="m",
            rating=ModelRating(
                tag="m",
                task="general",
                model_uses=None,
                suitability=suitability,
                memory_gb=None,
                note="",
            ),
        )
        assert _fit_words(step) == words
    spilling = PlannedStep(
        stage="correction",
        provider="ollama",
        model="m",
        rating=ModelRating(
            tag="m",
            task="general",
            model_uses=None,
            suitability=Suitability.SLOW,
            memory_gb=None,
            note="",
            very_slow=True,
        ),
    )
    assert _fit_words(spilling) == FIT_VERY_SLOW


def test_the_fit_wording_is_empty_without_a_rating() -> None:
    """
    Given  a step that runs no model of ours
    When   the fit wording is asked for
    Then   there is none, so the page says nothing about a fit
    """
    assert _fit_words(PlannedStep(stage="ocr", provider="ppocr", model="")) == ""


def test_the_proofreading_page_offers_not_now_only_with_handwriting(qtbot) -> None:
    """
    Given  typed texts, where nothing has to be read
    When   the proofreading page is shown
    Then   "Not now" is hidden: there is no reading to fall back on
    """
    assistant = _assistant(qtbot, _context(SetupAppService(), recognition_enabled=False))
    page = _page(assistant, SetupPageId.PROOFREADING)
    page.initializePage()
    assert not page._off.isVisible()
    assert page.place() is ProofreadingPlace.LOCAL


def test_the_proofreading_page_offers_not_now_with_handwriting(qtbot) -> None:
    """
    Given  handwritten pages
    When   the proofreading page is shown
    Then   "Not now — only read the text" is offered, and choosing it says so
    """
    assistant = _assistant(qtbot, _context(SetupAppService(), recognition_enabled=True))
    page = _page(assistant, SetupPageId.PROOFREADING)
    page.initializePage()
    assert page._off.isVisibleTo(page)
    page._off.setChecked(True)
    assert page.place() is ProofreadingPlace.OFF


def test_the_online_section_offers_no_ollama(qtbot) -> None:
    """
    Given  the proofreading page
    When   the online option is chosen
    Then   the service list has no Ollama entry, because the local AI is the other option
    """
    assistant = _assistant(qtbot, _context(SetupAppService()))
    page = _page(assistant, SetupPageId.PROOFREADING)
    page.initializePage()
    page._online.setChecked(True)
    section = page._section
    assert section is not None
    offered = [section._provider.itemData(index) for index in range(section._provider.count())]
    assert "ollama" not in offered
    assert "openai" in offered


@pytest.mark.criterion("Runtime_Addon_Installation_Installs_Without_A_Terminal")
def test_install_now_installs_the_package_through_the_round(qtbot, monkeypatch) -> None:
    """
    Given  an online service whose package is missing
    When   "Install now" is pressed
    Then   the round installs that package, so the key can be checked afterwards
    """
    service = SetupAppService()
    service.missing["openai"] = "langchain-openai"
    assistant = _assistant(qtbot, _context(service))
    started: list[dict[str, Any]] = []
    monkeypatch.setattr(
        assistant.install_round(), "start", lambda **kwargs: started.append(kwargs) or True
    )
    page = _page(assistant, SetupPageId.PROOFREADING)
    page.initializePage()
    page._install_package([InstallItem(InstallKind.PROVIDER, "openai")], None)
    assert started == [{"packages": ["langchain-openai"]}]


def test_install_now_does_nothing_when_the_package_is_there(qtbot, monkeypatch) -> None:
    """
    Given  an online service whose package is installed
    When   "Install now" is pressed
    Then   no round starts, because there is nothing to install
    """
    assistant = _assistant(qtbot, _context(SetupAppService()))
    started: list[dict[str, Any]] = []
    monkeypatch.setattr(
        assistant.install_round(), "start", lambda **kwargs: started.append(kwargs) or True
    )
    _page(assistant, SetupPageId.PROOFREADING)._install_package(
        [InstallItem(InstallKind.PROVIDER, "openai")], None
    )
    assert started == []


def test_the_suggestion_names_the_model_and_its_fit(qtbot) -> None:
    """
    Given  a plan whose proofreading model is not downloaded yet
    When   the suggestion arrives
    Then   the page names the model, how it fits and how large the download is
    """
    assistant = _assistant(qtbot, _context(SetupAppService()))
    page = _page(assistant, SetupPageId.PROOFREADING)
    step = PlannedStep(
        stage="correction",
        provider="ollama",
        model=DEFAULT_OCR_MODEL,
        rating=ModelRating(
            tag=DEFAULT_OCR_MODEL,
            task="general",
            model_uses=None,
            suitability=Suitability.BEST,
            memory_gb=None,
            note="",
        ),
    )
    plan = SetupPlan(
        settings={},
        batch={},
        steps=(step,),
        downloads=(),
        review_kept=False,
        disk=DiskVerdict.ENOUGH,
    )
    page._on_suggestion(plan, None)
    assert page._suggestion.text() == SUGGESTION.format(
        model=DEFAULT_OCR_MODEL, fit=FIT_WORDS[Suitability.BEST], size="5.5 GB download"
    )


def test_the_suggestion_says_when_the_model_is_already_there(qtbot) -> None:
    """
    Given  a plan whose proofreading model is installed
    When   the suggestion arrives
    Then   the page says it is already downloaded, so nothing is promised twice
    """
    assistant = _assistant(qtbot, _context(SetupAppService()))
    page = _page(assistant, SetupPageId.PROOFREADING)
    step = PlannedStep(
        stage="correction",
        provider="ollama",
        model=DEFAULT_OCR_MODEL,
        rating=ModelRating(
            tag=DEFAULT_OCR_MODEL,
            task="general",
            model_uses=None,
            suitability=Suitability.GOOD,
            memory_gb=None,
            note="",
        ),
        installed=True,
    )
    plan = SetupPlan(
        settings={},
        batch={},
        steps=(step,),
        downloads=(),
        review_kept=False,
        disk=DiskVerdict.ENOUGH,
    )
    page._on_suggestion(plan, None)
    assert page._suggestion.text() == SUGGESTION_DOWNLOADED.format(
        model=DEFAULT_OCR_MODEL, fit=FIT_WORDS[Suitability.GOOD]
    )


# ── Names and personal information ────────────────────────────────────────────


def test_the_privacy_page_starts_ticked(qtbot) -> None:
    """
    Given  "Remove personal info" is off, and proofreading at an online service
    When   the privacy page is shown
    Then   the box is ticked in advance, because text is about to go online
    """
    assistant = _assistant(qtbot, _context(SetupAppService(), anonymization_enabled=False))
    _choose_online(assistant)
    page = _page(assistant, SetupPageId.PRIVACY)
    page.initializePage()
    assert page.remove_names()
    assert page._remove.isEnabled()
    assert not page._already.isVisibleTo(page)


def test_the_privacy_page_says_already_on_when_it_is(qtbot) -> None:
    """
    Given  "Remove personal info" is on already, and proofreading at an online service
    When   the privacy page is shown
    Then   the box is ticked and disabled, with "Already on." under it: nothing is turned off
    """
    assistant = _assistant(qtbot, _context(SetupAppService(), anonymization_enabled=True))
    _choose_online(assistant)
    page = _page(assistant, SetupPageId.PRIVACY)
    page.initializePage()
    assert page.remove_names()
    assert not page._remove.isEnabled()
    assert page._already.isVisibleTo(page)
    assert page._already.text() == PRIVACY_ALREADY_ON


def test_the_privacy_page_names_the_service_and_what_name_detection_needs(qtbot) -> None:
    """
    Given  proofreading at OpenAI, whose name detection is not installed
    When   the privacy page is shown
    Then   it names the service and says the detection model joins the downloads
    """
    service = SetupAppService()
    service.anonymizer_ready = False
    assistant = _assistant(qtbot, _context(service, correction_provider="openai"))
    _choose_online(assistant)
    page = _page(assistant, SetupPageId.PRIVACY)
    page.initializePage()
    assert "OpenAI (ChatGPT)" in page._sent.text()
    assert page._detection.text() == PRIVACY_NEEDS_DETECTION.format(
        language="English", model="en_core_web_sm"
    )


def test_the_privacy_page_says_when_name_detection_is_installed(qtbot) -> None:
    """
    Given  name detection that is installed for the document language
    When   the privacy page is shown
    Then   it says so, instead of promising a download that will not happen
    """
    assistant = _assistant(qtbot, _context(SetupAppService(), correction_provider="openai"))
    _choose_online(assistant)
    page = _page(assistant, SetupPageId.PRIVACY)
    page.initializePage()
    assert page._detection.text() == PRIVACY_HAS_DETECTION.format(
        language="English", model="en_core_web_sm"
    )


def test_the_privacy_page_offers_an_extra_language_for_the_names(qtbot) -> None:
    """
    Given  proofreading at an online service, English texts and a computer set to German
    When   the privacy page is shown
    Then   the list holds every model but the English one with German chosen and ticked, so the
           students' names are found whatever the text's language, and an installed one is marked
    """
    service = SetupAppService()
    service.system_model = "de_core_news_sm"
    service.installed_spacy = ("fr_core_news_sm",)
    assistant = _assistant(qtbot, _context(service, correction_provider="openai"))
    _choose_online(assistant)
    page = _page(assistant, SetupPageId.PRIVACY)
    page.initializePage()

    models = [page._extra_model.itemData(i) for i in range(page._extra_model.count())]
    assert "en_core_web_sm" not in models
    assert "xx_ent_wiki_sm" in models
    assert page._extra_model.currentData() == "de_core_news_sm"
    assert "installed" in page._extra_model.itemText(models.index("fr_core_news_sm"))
    assert page._extra.isChecked()
    assert page._extra_model.isEnabled()
    assert page.extra_names_model() == "de_core_news_sm"
    assert assistant.answers().extra_names_model == "de_core_news_sm"


@pytest.mark.gui
def test_the_privacy_page_does_not_suggest_a_language_when_none_is_saved(qtbot) -> None:
    """
    Given  "(none)" saved as the extra language and a computer in another language than the texts
    When   the privacy page is shown
    Then   the extra language is not ticked and the answers carry no extra model
    """
    service = SetupAppService()
    service.system_model = "de_core_news_sm"
    context = _context(
        service, correction_provider="openai", anonymizer_secondary_model=SECONDARY_MODEL_NONE
    )
    assistant = _assistant(qtbot, context)
    _choose_online(assistant)
    page = _page(assistant, SetupPageId.PRIVACY)

    page.initializePage()

    assert not page._extra.isChecked()
    assert page.extra_names_model() == ""


@pytest.mark.gui
def test_the_privacy_page_keeps_an_extra_language_the_teacher_unticked(qtbot) -> None:
    """
    Given  the privacy page with the computer's language ticked as the extra one
    When   the teacher unticks it and the page is shown again
    Then   it stays unticked and the answers carry no extra model
    """
    service = SetupAppService()
    service.system_model = "de_core_news_sm"
    assistant = _assistant(qtbot, _context(service, correction_provider="openai"))
    _choose_online(assistant)
    page = _page(assistant, SetupPageId.PRIVACY)
    page.initializePage()

    page._extra.click()
    page.initializePage()

    assert not page._extra.isChecked()
    assert page.extra_names_model() == ""


def test_the_privacy_page_offers_the_extra_language_only_while_names_are_looked_for(
    qtbot,
) -> None:
    """
    Given  proofreading at an online service
    When   the teacher unticks "Remove personal info"
    Then   the extra language goes, and a ticked one does not count
    """
    assistant = _assistant(qtbot, _context(SetupAppService(), correction_provider="openai"))
    _choose_online(assistant)
    page = _page(assistant, SetupPageId.PRIVACY)
    page.initializePage()
    page._extra.setChecked(True)
    assert page._extra_holder.isVisibleTo(page)

    page._remove.setChecked(False)

    assert not page._extra_holder.isVisibleTo(page)
    assert page.extra_names_model() == ""


def test_the_privacy_page_says_a_language_without_a_model_gets_the_multilingual_one(qtbot) -> None:
    """
    Given  Spanish texts, for which there is no model of its own
    When   the privacy page is shown
    Then   it says the multilingual detection is used, and the extra list does not offer it again
    """
    service = SetupAppService()
    assistant = _assistant(
        qtbot, _context(service, correction_provider="openai", language="Spanish")
    )
    _choose_online(assistant)
    page = _page(assistant, SetupPageId.PRIVACY)
    page.initializePage()

    assert "multilingual" in page._detection.text()
    models = [page._extra_model.itemData(i) for i in range(page._extra_model.count())]
    assert "xx_ent_wiki_sm" not in models


def test_the_privacy_page_uses_the_shared_step_name(qtbot) -> None:
    """
    Given  the privacy page
    When   it is built
    Then   its checkbox says what the main window's checkbox says
    """
    assistant = _assistant(qtbot, _context(SetupAppService()))
    page = _page(assistant, SetupPageId.PRIVACY)
    assert page._remove.text() == privacy_text.REMOVE_PERSONAL_INFO


# ── The answers the pages hand back ───────────────────────────────────────────


def test_the_answers_follow_the_pages(qtbot) -> None:
    """
    Given  a teacher who chose German, typed texts and proofreading at OpenAI
    When   the assistant collects the answers
    Then   they carry every choice, and the local AI page counts as not shown
    """
    assistant = _assistant(qtbot, _context(SetupAppService(), recognition_enabled=False))
    classes = _page(assistant, SetupPageId.CLASSES)
    classes._language.setCurrentText("German")
    proofreading = _page(assistant, SetupPageId.PROOFREADING)
    proofreading.initializePage()
    proofreading._online.setChecked(True)
    answers = assistant.answers()
    assert answers.language == "German"
    assert answers.hand_in is HandIn.TYPED
    assert answers.proofreading is ProofreadingPlace.ONLINE
    assert not answers.local_ai_shown


def test_the_local_ai_page_counts_as_shown_with_handwriting(qtbot) -> None:
    """
    Given  handwritten pages
    When   the assistant collects the answers
    Then   the local AI page counts as shown, so its address and profile are written
    """
    assistant = _assistant(qtbot, _context(SetupAppService(), recognition_enabled=True))
    assert assistant.answers().local_ai_shown


def test_the_local_ai_page_counts_as_shown_for_local_proofreading(qtbot) -> None:
    """
    Given  typed texts whose proofreading runs on the local AI
    When   the assistant collects the answers
    Then   the local AI page counts as shown, because the path goes through it
    """
    assistant = _assistant(qtbot, _context(SetupAppService(), recognition_enabled=False))
    assert assistant.answers().local_ai_shown


def test_the_answers_are_a_mapping_of_the_settings(qtbot) -> None:
    """
    Given  a context whose settings are a plain dict
    When   the assistant is built
    Then   it never writes into them: the context is the main window's copy
    """
    values: Mapping[str, Any] = dict(DEFAULTS)
    before = dict(values)
    context = setup_context(SetupAppService(), values)
    _assistant(qtbot, context)
    assert dict(values) == before


@pytest.mark.parametrize("language", ["German", "English"])
def test_the_classes_page_offers_every_language(qtbot, language: str) -> None:
    """
    Given  a document language
    When   the classes page is built
    Then   the combo shows it, so the teacher can change it without leaving the assistant
    """
    assistant = _assistant(
        qtbot, _context(SetupAppService(), start_language=language, first_start=True)
    )
    page = _page(assistant, SetupPageId.CLASSES)
    assert page._language.currentText() == language


# ── Ready to set up ───────────────────────────────────────────────────────────


def _plan(
    *steps: PlannedStep,
    downloads: tuple[PlannedDownload, ...] = (),
    **fields: Any,
) -> SetupPlan:
    """Return a setup plan with *steps* and *downloads* and nothing else."""
    values: dict[str, Any] = {
        "settings": {},
        "batch": {"language": "English", "recognition_enabled": True},
        "steps": steps,
        "downloads": downloads,
        "review_kept": False,
        "disk": DiskVerdict.ENOUGH,
    }
    values.update(fields)
    return SetupPlan(**values)


def _rows(plan: SetupPlan, *, key_missing: Collection[str] = ()) -> list[SummaryRow]:
    """Return the summary's lines for *plan*, with every place named "this computer"."""
    return summary_rows(plan, lambda _provider: PLACE_THIS_COMPUTER, key_missing=key_missing)


def _step(
    stage: str, provider: str = "ollama", model: str = "gemma4:12b", **fields: Any
) -> PlannedStep:
    """Return one planned step of *stage*."""
    return PlannedStep(stage=stage, provider=provider, model=model, **fields)


def _download(stage: str, name: str = "gemma4:12b", **fields: Any) -> PlannedDownload:
    """Return one planned Ollama download for *stage*."""
    return PlannedDownload(
        kind=DownloadKind.OLLAMA_MODEL, name=name, stage=stage, size_gb=8.0, **fields
    )


def test_the_summary_starts_with_what_the_students_hand_in() -> None:
    """
    Given  a plan for handwritten German pages
    When   the summary's lines are worked out
    Then   the first line says the language and that the pages are handwritten
    """
    plan = _plan(_step("correction"), batch={"language": "German", "recognition_enabled": True})
    assert _rows(plan)[0] == SummaryRow(
        name=CLASSES_NAME, detail=ROW_CLASSES.format(language="German", hand_in=HANDWRITTEN)
    )


def test_the_summary_says_typed_texts_when_recognition_is_off() -> None:
    """
    Given  a plan whose text recognition is off
    When   the summary's lines are worked out
    Then   the first line says the students hand in typed texts
    """
    plan = _plan(_step("correction"), batch={"language": "English", "recognition_enabled": False})
    assert _rows(plan)[0].detail == ROW_CLASSES.format(language="English", hand_in=TYPED)


def test_the_summary_names_the_model_and_where_it_runs() -> None:
    """
    Given  a plan whose proofreading runs on this computer
    When   the summary's lines are worked out
    Then   the row names the model and the place, so the teacher sees both at once
    """
    plan = _plan(_step("correction", model="gemma4:12b"))
    assert _rows(plan)[1] == SummaryRow(
        name=STEP_NAMES["correction"],
        detail=f"gemma4:12b · {PLACE_THIS_COMPUTER}",
        downloads=(),
        note="",
    )


def test_the_summary_says_when_the_review_uses_the_proofreading_model() -> None:
    """
    Given  a plan whose content review runs the same model as the proofreading
    When   the summary's lines are worked out
    Then   the review's row says so instead of naming the model twice
    """
    plan = _plan(_step("correction"), _step("evaluation"))
    assert _rows(plan)[2].detail == ROW_SAME_MODEL


def test_the_summary_says_when_a_step_keeps_what_it_had() -> None:
    """
    Given  a plan whose reading keeps the built-in reader and whose review keeps its own model
    When   the summary's lines are worked out
    Then   both rows say what is kept (the reader by its name), so nothing looks replaced
    """
    plan = _plan(
        _step("ocr", provider="ppocr", model="", kept=True),
        _step("evaluation", kept=True),
    )
    rows = _rows(plan)
    assert rows[1] == SummaryRow(
        name=STEP_NAMES["ocr"], detail=ROW_KEPT.format(engine="Built-in reader"), note=ROW_INSTALLED
    )
    assert rows[2] == SummaryRow(
        name=STEP_NAMES["evaluation"], detail=ROW_KEEPS_OWN, note=ROW_INSTALLED
    )


def test_the_summary_lists_the_reader_download_in_megabytes() -> None:
    """
    Given  a plan that keeps the built-in reader and downloads its model files
    When   the summary's lines are worked out
    Then   the reading row names the reader, lists one download of "31 MB" and has no "installed"
    """
    from teachers_teammate.gui.setup._summary import size_text  # noqa: PLC0415

    reader = PlannedDownload(
        kind=DownloadKind.READER_MODEL, name="ppocr", stage="ocr", size_gb=0.031
    )
    plan = _plan(
        _step("ocr", provider="ppocr", model="PP-OCRv6 small", kept=True), downloads=(reader,)
    )

    row = _rows(plan)[1]

    assert row.detail == ROW_KEPT.format(engine="Built-in reader")
    assert row.downloads == (reader,)
    assert row.note == ""
    assert size_text(reader) == "31 MB"


def test_the_summary_gives_the_page_models_a_row_of_their_own() -> None:
    """
    Given  a plan that reads with an Ollama model and downloads the page models
    When   the summary's lines are worked out
    Then   a "Page models" row follows the reading row with one download of "39 MB", and the
           reading row does not list it
    """
    from teachers_teammate.domain.local_models import (  # noqa: PLC0415
        PAGE_MODELS_ADDON_ID,
        PAGE_MODELS_SIZE_GB,
    )
    from teachers_teammate.gui.setup._summary import size_text  # noqa: PLC0415

    page_models = PlannedDownload(
        kind=DownloadKind.PAGE_MODELS,
        name=PAGE_MODELS_ADDON_ID,
        stage="ocr",
        size_gb=PAGE_MODELS_SIZE_GB,
    )
    reading = _download("ocr", "qwen2.5vl:7b")
    plan = _plan(_step("ocr", model="qwen2.5vl:7b"), downloads=(reading, page_models))

    _classes, reading_row, page_row = _rows(plan)

    assert reading_row.downloads == (reading,)
    assert (page_row.name, page_row.detail) == (PAGE_MODELS_NAME, PAGE_MODELS_DETAIL)
    assert page_row.downloads == (page_models,)
    assert size_text(page_models) == "39 MB"


def test_the_summary_has_no_page_models_row_when_none_are_planned() -> None:
    """
    Given  a plan that reads with an Ollama model and plans no page-models download
    When   the summary's lines are worked out
    Then   there is no "Page models" row
    """
    plan = _plan(_step("ocr"), downloads=(_download("ocr"),))

    assert PAGE_MODELS_NAME not in [row.name for row in _rows(plan)]


def test_the_summary_says_when_a_step_is_off() -> None:
    """
    Given  a plan whose proofreading is not set up
    When   the summary's lines are worked out
    Then   the row says it is off and where to turn it on, so nothing is promised
    """
    plan = _plan(_step("correction", provider="", model=""))
    assert _rows(plan)[1] == SummaryRow(name=STEP_NAMES["correction"], detail=ROW_OFF)


def test_the_summary_says_when_a_model_is_already_downloaded() -> None:
    """
    Given  a plan whose model is installed and needs no download
    When   the summary's lines are worked out
    Then   the row says it is downloaded, so the teacher knows nothing is fetched
    """
    plan = _plan(_step("correction", installed=True))
    assert _rows(plan)[1].note == ROW_DOWNLOADED


def test_the_summary_says_when_a_key_is_missing() -> None:
    """
    Given  a plan whose proofreading runs at an online service with no key
    When   the summary's lines are worked out
    Then   the row says the key is missing, so the teacher is not surprised later
    """
    plan = _plan(_step("correction", provider="openai", model="gpt-4o-mini"))
    assert _rows(plan, key_missing={"openai"})[1].note == ROW_KEY_MISSING


def test_the_summary_puts_every_download_on_its_own_line() -> None:
    """
    Given  a plan with two downloads for one step
    When   the rows are drawn
    Then   each download has its own ticked box on a line below the step, named and sized
    """
    rows = SummaryRows()
    rows.set_rows(
        _rows(
            _plan(
                _step("correction"),
                downloads=(
                    _download("correction", "gemma4:12b"),
                    _download("correction", "qwen3:8b"),
                ),
            )
        ),
        "",
    )
    boxes = list(rows._boxes.values())
    assert all(box.text().endswith(f" · {SIZE_GB.format(size=8.0)}") for box in boxes)
    assert [box.text().split(" · ")[0] for box in boxes] == [
        short_model_name("gemma4:12b"),
        short_model_name("qwen3:8b"),
    ]
    lines = [
        next(
            line
            for line in range(rows._grid.rowCount())
            if (cell := rows._grid.itemAtPosition(line, 1)) is not None and cell.widget() is box
        )
        for box in boxes
    ]
    assert lines[1] == lines[0] + 1
    assert all(rows._grid.itemAtPosition(line, 0) is None for line in lines), (
        "a download shares its line with a step's name"
    )
    assert all(box.isChecked() for box in rows._boxes.values())
    assert [item.name for item in rows.downloads()] == ["gemma4:12b", "qwen3:8b"]


def test_a_download_whose_licence_restricts_use_says_so_in_its_tooltip() -> None:
    """
    Given  a plan that pulls the default reading model and a model under Apache-2.0
    When   the download boxes are drawn
    Then   the reading model's tooltip carries its terms, the other one only its name
    """
    rows = SummaryRows()
    rows.set_rows(
        _rows(
            _plan(
                _step("ocr"),
                downloads=(
                    _download("ocr", DEFAULT_OCR_MODEL),
                    _download("ocr", "gemma4:12b"),
                ),
            )
        ),
        "",
    )
    assert "check the licence" in rows._boxes[DEFAULT_OCR_MODEL].toolTip()
    assert rows._boxes["gemma4:12b"].toolTip() == "gemma4:12b"


def test_the_summary_hands_back_only_the_ticked_downloads() -> None:
    """
    Given  a plan with two downloads
    When   the teacher unticks one
    Then   only the other is handed to the install round
    """
    rows = SummaryRows()
    rows.set_rows(
        _rows(
            _plan(
                _step("correction"),
                downloads=(
                    _download("correction", "gemma4:12b"),
                    _download("correction", "qwen3:8b"),
                ),
            )
        ),
        "",
    )
    rows._boxes["qwen3:8b"].setChecked(False)
    assert [item.name for item in rows.downloads()] == ["gemma4:12b"]


def test_the_summary_says_what_the_downloads_add_up_to(qtbot) -> None:
    """
    Given  a plan that needs 13.5 GB with 200 GB free
    When   the setup plan arrives on the summary page
    Then   the line under the rows says both figures, so the teacher can judge the space
    """
    assistant, page = _summary(qtbot, SetupAppService())
    _show_plan(page, assistant)
    assert page._total.text() == SUMMARY_DOWNLOADS_TOTAL.format(needed=13.5, free=200.0)


def test_the_summary_says_nothing_to_download_when_there_is_nothing(qtbot) -> None:
    """
    Given  a plan whose models are all installed
    When   the setup plan arrives on the summary page
    Then   the line says there is nothing to download
    """
    assistant, page = _summary(qtbot, SetupAppService())
    page._on_plan(_plan(_step("correction", installed=True)), None)
    assert page._total.text() == SUMMARY_NO_DOWNLOADS


def test_the_summary_warns_when_the_disk_is_short(qtbot) -> None:
    """
    Given  a plan whose downloads do not fit on the disk
    When   the setup plan arrives on the summary page
    Then   the warning names both figures, so the teacher can free space or untick a download
    """
    assistant, page = _summary(qtbot, SetupAppService())
    page._on_plan(
        _plan(
            _step("correction"),
            downloads=(_download("correction"),),
            disk=DiskVerdict.NOT_ENOUGH,
            needed_gb=13.5,
            free_disk_gb=4.0,
        ),
        None,
    )
    assert page._disk.isVisibleTo(page)
    assert page._disk.text() == SUMMARY_DISK_SHORT.format(free=4.0, needed=13.5)


def test_the_summary_says_when_ollama_is_not_running(qtbot) -> None:
    """
    Given  a plan whose Ollama model cannot be pulled because Ollama is not running
    When   the setup plan arrives on the summary page
    Then   the page says the main window offers it later, so the gap is explained
    """
    assistant, page = _summary(qtbot, SetupAppService())
    page._on_plan(
        _plan(_step("correction"), downloads=(_download("correction", possible=False),)), None
    )
    assert page._stopped.isVisibleTo(page)


def test_the_summary_says_the_setup_plan_could_not_be_worked_out(qtbot) -> None:
    """
    Given  a summary page whose plan failed
    When   the failure arrives
    Then   the page says so and points at Settings, and Set up stays disabled
    """
    assistant, page = _summary(qtbot, SetupAppService())
    page._on_plan(None, RuntimeError("no facts"))
    assert page._headline.text() == SUMMARY_FAILED
    assert not page.isComplete()


def test_the_summary_says_where_an_online_service_runs(qtbot) -> None:
    """
    Given  a plan whose proofreading runs at OpenAI
    When   the summary names that place
    Then   it names the service and its region, as the main window's lines do
    """
    assistant, page = _summary(qtbot, SetupAppService())
    assert page._place_of("openai") == f"OpenAI (ChatGPT) · {DataRegion.NON_EU.label}"


def test_the_summary_says_where_ollama_runs(qtbot) -> None:
    """
    Given  the default local AI server address
    When   the summary names that place
    Then   it says "this computer", because the address is a local one
    """
    assistant, page = _summary(qtbot, SetupAppService())
    assert page._place_of("ollama") == PLACE_THIS_COMPUTER


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("http://school-server:11434", PLACE_OWN_SERVER),
        ("http://203.0.113.7:11434", f"Ollama · {DataRegion.UNKNOWN.label}"),
    ],
)
@pytest.mark.criterion("See_Where_Each_Step_Runs_Outside_Address_Counts_As_Online")
def test_the_summary_says_where_a_remote_ollama_runs(qtbot, url: str, expected: str) -> None:
    """
    Given  an Ollama address on the school's network, or one on the internet
    When   the summary names that place
    Then   the first is "own server" and the other an online service, as Settings and the
           confirmation before a run say, not "own server" for every address but this computer
    """

    class _RealRule(SetupAppService):
        def describe_llm_location(self, provider, model, ollama_url):
            return llm_location(
                provider,
                model,
                ollama_url,
                lambda _p: ProviderInfo(
                    name=_p, display_name="Ollama", default_model="ollama-model", self_hosted=True
                ),
                locate,
            )

    assistant = _assistant(qtbot, _context(_RealRule(), ollama_url=url))
    page = _page(assistant, SetupPageId.SUMMARY)

    assert page._place_of("ollama") == expected


# ── All set ───────────────────────────────────────────────────────────────────


class _FakeSpeed(QWidget):
    """Stands in for the speed panel: records what the done page asks of it."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(kwargs.get("parent"))
        self.kwargs = kwargs
        self.refreshed = 0
        self.stopped = 0

    def refresh(self) -> None:
        """Count a redraw."""
        self.refreshed += 1

    def shutdown(self) -> None:
        """Count a shutdown."""
        self.stopped += 1


class _FakePullManager(QObject):
    """Stands in for the main window's download manager."""

    started = Signal(str)
    progress = Signal(str, float, float)
    finished = Signal(str)
    error = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        self.queued: list[str] = []


def _done(qtbot, service: SetupAppService, manager: _FakePullManager | None = None):
    """Return the assistant, its summary page and its done page over *service*."""
    values: dict[str, Any] = dict(DEFAULTS)
    context = setup_context(service, values, pull_manager=manager or _FakePullManager())
    assistant = _assistant(qtbot, context)
    return (
        assistant,
        _page(assistant, SetupPageId.SUMMARY),
        _page(assistant, SetupPageId.DONE),
    )


def test_not_now_and_the_other_places_exclude_each_other(qtbot) -> None:
    """
    Given  handwritten pages, where "Not now" sits in its own indented row
    When   "Not now" and then "With the AI on this computer" are clicked
    Then   only the last one is chosen, so Set up never turns proofreading off by mistake
    """
    assistant = _assistant(qtbot, _context(SetupAppService(), recognition_enabled=True))
    page = _page(assistant, SetupPageId.PROOFREADING)
    page.initializePage()

    page._off.setChecked(True)
    page._local.setChecked(True)

    assert not page._off.isChecked()
    assert page.place() is ProofreadingPlace.LOCAL


def test_the_review_note_shows_on_the_first_visit(qtbot) -> None:
    """
    Given  saved settings whose content review has a model of its own
    When   the proofreading page is shown for the first time, before any plan exists
    Then   it says that the review keeps its own model
    """
    assistant = _assistant(
        qtbot,
        _context(SetupAppService(), evaluate_provider="openai", correction_provider="ollama"),
    )
    page = _page(assistant, SetupPageId.PROOFREADING)
    page.initializePage()
    assert page._review_note.isVisibleTo(page)


def test_the_review_note_stays_hidden_without_an_own_review_model(qtbot) -> None:
    """
    Given  settings where the review uses the proofreading model
    When   the proofreading page is shown
    Then   the note stays hidden
    """
    assistant = _assistant(qtbot, _context(SetupAppService()))
    page = _page(assistant, SetupPageId.PROOFREADING)
    page.initializePage()
    assert not page._review_note.isVisibleTo(page)


def _fake_speed(monkeypatch) -> None:
    """Make the done page build a recording stand-in instead of the real speed panel."""
    monkeypatch.setattr("teachers_teammate.gui.setup._pages.SpeedPanel", _FakeSpeed)
    monkeypatch.setattr(
        "teachers_teammate.gui.setup._pages.HardwareProfileSelector",
        lambda **_kwargs: QWidget(),
    )


def _in_layout(layout: QLayout | None) -> set[QWidget]:
    """Return every widget a layout holds, nested layouts included."""
    found: set[QWidget] = set()
    if layout is None:
        return found
    for index in range(layout.count()):
        item = layout.itemAt(index)
        if item is None:
            continue
        widget = item.widget()
        if widget is not None:
            found.add(widget)
        found |= _in_layout(item.layout())
    return found


def _floating(page: QWidget) -> list[str]:
    """Return the visible widgets of *page* that sit in no layout of their parent.

    Such a widget stays at its parent's top-left corner, over whatever is drawn there.
    """
    floating: list[str] = []
    for widget in page.findChildren(QWidget):
        parent = widget.parentWidget()
        if parent is None or not widget.isVisibleTo(page):
            continue
        if parent.layout() is None or (
            type(parent).__module__.startswith("PySide6") and type(parent) is not QWidget
        ):
            continue  # a Qt container (viewport, combo box, …) arranges its own children
        if widget not in _in_layout(parent.layout()):
            floating.append(f"{type(widget).__name__} in {type(parent).__name__}")
    return floating


def test_no_widget_of_the_done_page_floats_outside_its_layout(qtbot, monkeypatch) -> None:
    """
    Given  the done page with a plan whose downloads run
    When   it is shown and every visible child is looked up in its parent's layout
    Then   there is none outside a layout, so nothing sits over the intro text in the corner
           (the hardware selector the speed test needs once did)
    """
    monkeypatch.setattr(
        "teachers_teammate.gui.setup._pages.SpeedPanel",
        lambda **kwargs: QWidget(kwargs.get("parent")),
    )
    assistant, summary, done = _done(qtbot, SetupAppService())
    _show_plan(summary, assistant)
    done.initializePage()
    done.show()

    assert _floating(done) == []


def test_the_done_page_lists_the_downloads_it_started(qtbot, monkeypatch) -> None:
    """
    Given  a plan with two Ollama models and the page models
    When   the done page is shown
    Then   each download has a line, and each says it is still waiting
    """
    _fake_speed(monkeypatch)
    assistant, summary, done = _done(qtbot, SetupAppService())
    _show_plan(summary, assistant)

    done.initializePage()

    assert list(done._rows._labels) == [
        "hf.co/prithivMLmods/chandra-ocr-2-GGUF:Q8_0",
        "page_models",
        "gemma4:12b",
    ]
    assert [label.text() for label in done._rows._labels.values()] == [DONE_WAITING] * 3


def test_the_done_page_follows_the_install_round(qtbot, monkeypatch) -> None:
    """
    Given  a done page whose round is installing a package
    When   the round starts, finishes and fails an item
    Then   the line says so, so the teacher sees the progress without the log
    """
    _fake_speed(monkeypatch)
    assistant, summary, done = _done(qtbot, SetupAppService())
    _show_plan(summary, assistant)
    done.initializePage()
    round_ = assistant.install_round()

    round_.item_started.emit(OPENAI_PACKAGE)
    assert done._rows._state["langchain-openai"] == DONE_RUNNING
    round_.item_done.emit(OPENAI_PACKAGE)
    assert done._rows._state["langchain-openai"] == DONE_DONE
    round_.failed.emit(InstallItem(InstallKind.SPACY, "de_core_news_sm"), "no network")
    assert done._rows._state["de_core_news_sm"] == DONE_FAILED.format(message="no network")


def test_the_done_page_follows_a_pull_in_gigabytes(qtbot, monkeypatch) -> None:
    """
    Given  a done page whose Ollama model is being pulled
    When   the manager reports how far it is, in bytes
    Then   the line says how many gigabytes are done, so the figure is readable
    """
    _fake_speed(monkeypatch)
    manager = _FakePullManager()
    assistant, summary, done = _done(qtbot, SetupAppService(), manager)
    _show_plan(summary, assistant)
    done.initializePage()

    manager.started.emit("gemma4:12b")
    # What Ollama reports is a status text, not the model: the row is the one that started.
    manager.progress.emit("pulling sha256:0a1b2c", 4_000_000_000.0, 8_000_000_000.0)

    assert done._rows._labels["gemma4:12b"].text() == DONE_PROGRESS.format(done=4.0, total=8.0)


def test_the_done_page_says_why_a_pull_failed(qtbot, monkeypatch) -> None:
    """
    Given  a done page whose Ollama model is being pulled
    When   the manager reports an error
    Then   every running line says why, because the manager names no model
    """
    _fake_speed(monkeypatch)
    manager = _FakePullManager()
    assistant, summary, done = _done(qtbot, SetupAppService(), manager)
    _show_plan(summary, assistant)
    done.initializePage()
    manager.started.emit("gemma4:12b")

    manager.error.emit("connection lost")

    assert done._rows._labels["gemma4:12b"].text() == DONE_FAILED.format(message="connection lost")


def test_a_failed_pull_does_not_fail_the_readers_download(qtbot) -> None:
    """
    Given  a download list with the built-in reader and an Ollama model, both running
    When   the pull manager reports an error
    Then   the Ollama model's line says why, and the reader's line keeps running
    """
    from teachers_teammate.gui.setup._pages import _DownloadRows  # noqa: PLC0415

    rows = _DownloadRows()
    qtbot.addWidget(rows)
    rows.set_downloads(
        [
            PlannedDownload(kind=DownloadKind.READER_MODEL, name="ppocr", stage="ocr"),
            PlannedDownload(kind=DownloadKind.OLLAMA_MODEL, name="gemma4:12b", stage="correction"),
        ],
        "",
    )
    rows.started(READER_ITEM)
    rows.pull_progress("Built-in reader", 1_000_000.0, 31_000_000.0)
    rows.started(InstallItem(InstallKind.OLLAMA, "gemma4:12b"))

    rows.error("connection lost")

    assert rows._labels["gemma4:12b"].text() == DONE_FAILED.format(message="connection lost")
    assert rows._state["ppocr"] == rows._labels["ppocr"].text()
    assert not rows._labels["ppocr"].text().startswith("✗")
    assert "ppocr" in rows._fraction


def test_the_page_models_row_shows_its_own_progress(qtbot) -> None:
    """
    Given  a download list with the page models and an Ollama model that is pulling
    When   the install round reports progress under the page models' status
    Then   the page models' row advances and the Ollama row keeps its own line
    """
    from teachers_teammate.gui.setup._pages import _DownloadRows  # noqa: PLC0415

    rows = _DownloadRows()
    qtbot.addWidget(rows)
    rows.set_downloads(
        [
            PlannedDownload(kind=DownloadKind.PAGE_MODELS, name="page_models", stage="ocr"),
            PlannedDownload(kind=DownloadKind.OLLAMA_MODEL, name="gemma4:12b", stage="correction"),
        ],
        "",
    )
    rows.started(InstallItem(InstallKind.OLLAMA, "gemma4:12b"))
    ollama_line = rows._labels["gemma4:12b"].text()

    rows.pull_progress(PAGE_MODELS_PROGRESS_STATUS, 10_000_000.0, 40_000_000.0)

    assert rows._fraction["page_models"] == 0.25
    assert "10" in rows._labels["page_models"].text()
    assert rows._labels["gemma4:12b"].text() == ollama_line
    assert "gemma4:12b" not in rows._fraction


def test_the_done_page_says_when_an_ollama_download_goes_on_afterwards(qtbot, monkeypatch) -> None:
    """
    Given  a plan whose downloads include an Ollama model
    When   the done page is shown
    Then   it says the pull goes on after the window closes, so the teacher is not surprised
    """
    _fake_speed(monkeypatch)
    assistant, summary, done = _done(qtbot, SetupAppService())
    _show_plan(summary, assistant)

    done.initializePage()

    assert done._goes_on.isVisibleTo(done)


def test_the_done_page_offers_the_speed_test_on_the_plan_s_settings(qtbot, monkeypatch) -> None:
    """
    Given  a plan that leaves a local AI server address behind
    When   the done page is shown
    Then   the speed test is built on that address, so it measures the server just set up
    """
    _fake_speed(monkeypatch)
    assistant, summary, done = _done(qtbot, SetupAppService())
    plan = _show_plan(summary, assistant)

    done.initializePage()

    assert done._speed is not None
    assert done._speed.kwargs["ollama_url"] == plan.settings["ollama_url"]


def test_the_speed_test_is_drawn_again_when_the_queue_runs_empty(qtbot, monkeypatch) -> None:
    """
    Given  a done page whose speed test was drawn before the models arrived
    When   the last pull finishes
    Then   the test is drawn again, so the new models can be measured
    """
    _fake_speed(monkeypatch)
    manager = _FakePullManager()
    assistant, summary, done = _done(qtbot, SetupAppService(), manager)
    _show_plan(summary, assistant)
    done.initializePage()
    done._speed.refreshed = 0

    manager.finished.emit("gemma4:12b")

    assert done._speed.refreshed == 1


def test_the_speed_test_waits_while_more_pulls_are_queued(qtbot, monkeypatch) -> None:
    """
    Given  a done page whose manager still has models queued
    When   one pull finishes
    Then   the test is not drawn again yet, so it does not measure a half-downloaded set
    """
    _fake_speed(monkeypatch)
    manager = _FakePullManager()
    assistant, summary, done = _done(qtbot, SetupAppService(), manager)
    _show_plan(summary, assistant)
    done.initializePage()
    done._speed.refreshed = 0
    manager.queued.append("qwen3:8b")

    manager.finished.emit("gemma4:12b")

    assert done._speed.refreshed == 0


def test_select_documents_closes_the_window_and_asks_for_the_folder(qtbot, monkeypatch) -> None:
    """
    Given  the done page
    When   "Select documents…" is pressed
    Then   the window finishes and the main window is asked to choose the folder
    """
    _fake_speed(monkeypatch)
    assistant, summary, done = _done(qtbot, SetupAppService())
    _show_plan(summary, assistant)
    done.initializePage()
    assistant.show()

    done._select.click()

    assert assistant.documents_wanted()
    assert assistant.result() == QDialog.DialogCode.Accepted


def test_the_done_page_stops_the_speed_test_when_the_window_closes(qtbot, monkeypatch) -> None:
    """
    Given  a done page whose speed test is running
    When   the window closes
    Then   the test is stopped, so no measurement answers into a destroyed window
    """
    _fake_speed(monkeypatch)
    assistant, summary, done = _done(qtbot, SetupAppService())
    _show_plan(summary, assistant)
    done.initializePage()

    done.shutdown()

    assert done._speed.stopped == 1


def test_the_done_page_follows_the_reader_download_in_megabytes(qtbot) -> None:
    """
    Given  a download list with the built-in reader
    When   the round starts it, reports how far it is, and finishes it
    Then   the reader's line says running, then megabytes (not "0.0 of 0.0 GB"), then done
    """
    from teachers_teammate.gui.setup._pages import _DownloadRows  # noqa: PLC0415
    from teachers_teammate.texts.setup import DONE_PROGRESS_MB  # noqa: PLC0415

    rows = _DownloadRows()
    qtbot.addWidget(rows)
    reader = PlannedDownload(kind=DownloadKind.READER_MODEL, name="ppocr", stage="ocr")
    rows.set_downloads([reader], "")

    rows.started(READER_ITEM)
    assert rows._state["ppocr"] == DONE_RUNNING
    rows.pull_progress("Built-in reader", 12_000_000.0, 31_000_000.0)
    assert rows._labels["ppocr"].text() == DONE_PROGRESS_MB.format(done=12, total=31)
    rows.done(READER_ITEM)

    assert rows._labels["ppocr"].text() == DONE_DONE


# ── The Ollama page: order, heading, card (S2 to S4) ─────────────────────────────


def _shown(qtbot, assistant: SetupAssistant, page_id: SetupPageId):
    """Show the assistant on *page_id*, laid out, and return that page."""
    assistant.show()
    assistant.setCurrentId(ORDER.index(page_id))
    deliver_queued_events()
    return _page(assistant, page_id)


def _y(widget: QWidget, page: QWidget) -> int:
    """Return the top edge of *widget* in the coordinates of *page*."""
    return widget.mapTo(page, QPoint(0, 0)).y()


def test_the_local_ai_page_lists_what_was_found_first_and_the_address_below_the_network_choice(
    qtbot,
) -> None:
    """
    Given  the Ollama page
    When   it is laid out
    Then   under "Where does Ollama run?" come the found server, "On this computer", "On another
           PC in my network" and, below that choice, the address field with "Find…"
    """
    assistant = _assistant(qtbot, _context(SetupAppService(), ollama_url="http://gpu-box:11434"))
    page = _shown(qtbot, assistant, SetupPageId.LOCAL_AI)

    assert page._here.text() == setup_text.LOCAL_AI_HERE
    assert page._server.text() == setup_text.LOCAL_AI_SERVER
    assert (
        _y(page._status_holder, page)
        <= _y(page._here, page)
        < _y(page._server, page)
        < _y(page._url, page)
    )
    assert _y(page._find, page) == pytest.approx(_y(page._url, page), abs=6)


def test_the_computer_heading_speaks_of_the_pc_ollama_runs_on(qtbot) -> None:
    """
    Given  the Ollama page with its computer section
    When   the address is a PC in the network, and then this computer again
    Then   the heading and sentence speak of the other PC, and then of "Your computer"
    """
    assistant = _assistant(qtbot, _context(SetupAppService()))
    page = _page(assistant, SetupPageId.LOCAL_AI)
    assert page._computer_heading.text() == "Your computer"
    assert "graphics card with 8 GB" in page._computer_text.text()
    assert "this PC" in page._computer_text.text()

    page._server.setChecked(True)
    page._url.setText("http://192.168.1.20:11434")
    page._url.editingFinished.emit()

    assert page._computer_heading.text() == setup_text.LOCAL_AI_OTHER_PC_HEADING
    assert "that PC" in page._computer_text.text()

    page._here.setChecked(True)

    assert page._computer_heading.text() == "Your computer"


def test_a_server_found_on_this_computer_selects_this_computer(qtbot) -> None:
    """
    Given  the Ollama page set to another PC
    When   "Use it" is pressed on a server found on this computer
    Then   "On this computer" is chosen and the address is the found one
    """
    assistant = _assistant(qtbot, _context(SetupAppService(), ollama_url="http://gpu-box:11434"))
    page = _page(assistant, SetupPageId.LOCAL_AI)

    page._on_use_server("http://127.0.0.1:11435")

    assert page._here.isChecked()
    assert page.ollama_url() == "http://127.0.0.1:11435"


# ── The proofreading page (S5, S6) ───────────────────────────────────────────


def test_not_now_is_not_indented(qtbot) -> None:
    """
    Given  the proofreading page with handwritten pages
    When   its three choices are laid out
    Then   "Not now" sits at the same level as the other two, not in an indented row
    """
    assistant = _assistant(qtbot, _context(SetupAppService(), recognition_enabled=True))
    page = _shown(qtbot, assistant, SetupPageId.PROOFREADING)

    left = page._local.mapTo(page, QPoint(0, 0)).x()
    assert page._online.mapTo(page, QPoint(0, 0)).x() == left
    assert page._off.mapTo(page, QPoint(0, 0)).x() == left


def _wait_for_choices(qtbot, page) -> None:
    """Wait until the proofreading page filled its model list."""
    qtbot.waitUntil(lambda: page._choices is not None, timeout=3000)


def test_the_proofreading_page_follows_the_recommended_model_until_one_is_chosen(qtbot) -> None:
    """
    Given  the proofreading page for the AI on this computer
    When   the models arrive, and then "Use the recommended model" is unticked and another chosen
    Then   the list shows the recommendation and is disabled while it is ticked; after unticking
           it is usable and the answer carries the chosen model
    """
    assistant = _assistant(qtbot, _context(SetupAppService()))
    page = _page(assistant, SetupPageId.PROOFREADING)
    page.initializePage()
    _wait_for_choices(qtbot, page)
    suggested = page._choices.suggested

    assert page._use_recommended.isChecked()
    assert not page._model_box.isEnabled()
    assert page._model_box.currentData() == suggested
    assert page.local_model() == ""
    assert assistant.answers().local_model == ""

    other = next(c.tag for c in page._choices.choices if c.tag != suggested)
    page._use_recommended.setChecked(False)
    assert page._model_box.isEnabled()
    page._model_box.setCurrentIndex(page._model_box.findData(other))

    assert page.local_model() == other
    assert assistant.answers().local_model == other

    page._use_recommended.setChecked(True)
    assert page._model_box.currentData() == suggested
    assert page.local_model() == ""


def test_the_model_list_names_the_best_quality_and_the_faster_model(qtbot) -> None:
    """
    Given  the proofreading page on a computer whose tier names two writing models
    When   the model list is filled
    Then   the tier's quality model is marked "★ Best quality" and its speed model "Faster", and
           a writing model of another tier carries neither word
    """
    from teachers_teammate.gui._model_item_delegate import ITEM_LABEL_ROLE  # noqa: PLC0415

    assistant = _assistant(qtbot, _context(SetupAppService()))
    page = _page(assistant, SetupPageId.PROOFREADING)
    page.initializePage()
    _wait_for_choices(qtbot, page)

    quality, speed = RECOMMENDED["general"][HardwareProfile.CARD_16GB]

    def label(tag: str) -> str:
        return page._model_box.itemData(page._model_box.findData(tag), ITEM_LABEL_ROLE) or ""

    assert label(quality).startswith("★ Best quality · ")
    assert label(speed).startswith("Faster · ")
    assert not label("gemma4:e4b").startswith(("★ Best quality", "Faster"))


def test_the_model_choice_is_for_the_local_ai_only(qtbot) -> None:
    """
    Given  the proofreading page
    When   the online choice is made
    Then   the model list and its checkbox are hidden
    """
    assistant = _assistant(qtbot, _context(SetupAppService()))
    page = _page(assistant, SetupPageId.PROOFREADING)
    page.initializePage()
    assert page._model_row.isVisibleTo(page)

    page._online.setChecked(True)

    assert not page._model_row.isVisibleTo(page)


# ── Pages that scroll instead of squeezing (S7) ──────────────────────────────


def test_every_page_holds_its_content_in_a_scroll_area(qtbot) -> None:
    """
    Given  the assistant's pages
    When   each is built
    Then   its content sits in a frameless scroll area, so a page that is taller than the window
           scrolls instead of squeezing its widgets
    """
    assistant = _assistant(qtbot, _context(SetupAppService()))

    for page_id, page in assistant._pages.items():
        scroll = page._scroll
        assert scroll is not None, f"{page_id} has no scroll area"
        assert scroll.frameShape() == QScrollArea.Shape.NoFrame
        assert scroll.widgetResizable()


def test_the_online_drop_downs_keep_their_height_on_a_small_window(qtbot) -> None:
    """
    Given  the proofreading page with the online service chosen, in a window of 1366 x 768
           minus the wizard's frame
    When   the page is laid out
    Then   the service and model drop-downs are as high as they want to be, and the page scrolls
    """
    assistant = _assistant(qtbot, _context(SetupAppService()))
    page = _shown(qtbot, assistant, SetupPageId.PROOFREADING)
    page._online.setChecked(True)
    page._scroll.setFixedHeight(180)  # what a short window leaves the page
    deliver_queued_events()

    section = page._section
    assert section is not None
    for box in (section._provider, section._model):
        assert box.height() >= box.sizeHint().height()
    assert page._scroll.verticalScrollBar().maximum() > 0


# ── Names (S8) ───────────────────────────────────────────────────────────────


def test_the_privacy_page_for_a_pc_in_the_network_names_it_and_offers_removal(qtbot) -> None:
    """
    Given  proofreading on Ollama at another PC in the network
    When   the privacy page is shown
    Then   it says the text goes to that PC, and offers "Remove personal info" as for an online
           service
    """
    assistant = _assistant(qtbot, _context(SetupAppService(), anonymization_enabled=False))
    local = _page(assistant, SetupPageId.LOCAL_AI)
    local._server.setChecked(True)
    local._url.setText("http://192.168.1.20:11434")
    page = _page(assistant, SetupPageId.PRIVACY)

    page.initializePage()

    assert "192.168.1.20" in page._sent.text()
    assert "that PC" in page._school.text()
    assert "this service" not in page._school.text()
    assert page._sending.isVisibleTo(page)
    assert not page._stays.isVisibleTo(page)
    assert page.remove_names()
    assert not page.hide_names()
    assert assistant.answers().remove_names


def test_the_privacy_page_for_everything_on_this_computer_says_so_and_offers_hiding(
    qtbot,
) -> None:
    """
    Given  proofreading on this computer, and the 👁 setting off
    When   the privacy page is shown
    Then   it says the texts stay here, has no removal, and offers "Hide names in this app",
           which is unticked and carries into the answers when ticked
    """
    assistant = _assistant(qtbot, _context(SetupAppService(), anonymization_enabled=False))
    before = assistant._context
    assistant._context = replace(before, display_anonymized=False)
    page = _page(assistant, SetupPageId.PRIVACY)
    page._context = assistant._context

    page.initializePage()

    assert page._stays.isVisibleTo(page)
    assert not page._sending.isVisibleTo(page)
    assert not page._hide.isChecked()
    assert page._hide.isEnabled()
    assert not assistant.answers().hide_names

    page._hide.setChecked(True)

    assert assistant.answers().hide_names


def test_hiding_names_that_is_on_already_is_ticked_and_left_alone(qtbot) -> None:
    """
    Given  names already hidden in the app, and name detection installed
    When   the privacy page is shown
    Then   the box is ticked and disabled with "Already on.", so the assistant does not turn it off
    """
    assistant = _assistant(qtbot, _context(SetupAppService()))
    page = _page(assistant, SetupPageId.PRIVACY)

    page.initializePage()

    assert page._hide.isChecked()
    assert not page._hide.isEnabled()
    assert page._hide_already.isVisibleTo(page)


def test_hiding_names_without_name_detection_says_it_is_added_to_the_downloads(qtbot) -> None:
    """
    Given  names to be hidden in the app, and no name detection installed
    When   the privacy page is shown
    Then   the box stays usable and says the detection model joins the downloads
    """
    service = SetupAppService()
    service.anonymizer_ready = False
    assistant = _assistant(qtbot, _context(service))
    page = _page(assistant, SetupPageId.PRIVACY)

    page.initializePage()

    assert page._hide.isChecked()
    assert page._hide.isEnabled()
    assert page._hide_detection.isVisibleTo(page)
    assert "English" in page._hide_detection.text()


def test_set_up_hands_the_hiding_of_names_to_the_main_window(qtbot) -> None:
    """
    Given  an assistant whose Privacy page asks for the names to be hidden in the app
    When   Set up is pressed
    Then   the result carries the view setting as True; and as None when the box was left alone
    """
    service = SetupAppService()
    assistant = _assistant(qtbot, _context(service))
    results: list[Any] = []
    assistant.committed.connect(results.append)
    summary = _page(assistant, SetupPageId.SUMMARY)
    page = _page(assistant, SetupPageId.PRIVACY)
    page.initializePage()
    page._hide.setEnabled(True)
    page._hide.setChecked(True)
    _show_plan(summary, assistant)

    assistant.commit([])

    assert results[-1].display_anonymized is True

    page._hide.setChecked(False)
    _show_plan(summary, assistant)
    assistant.commit([])

    assert results[-1].display_anonymized is None


# ── The last page (S9) ───────────────────────────────────────────────────────


def test_the_done_page_titles_follow_the_downloads(qtbot, monkeypatch) -> None:
    """
    Given  a done page with downloads that are waiting
    When   they run and then all finish
    Then   the title reads "Setting up" and then "All set"
    """
    _fake_speed(monkeypatch)
    assistant, summary, done = _done(qtbot, SetupAppService())
    plan = _show_plan(summary, assistant)
    done.initializePage()
    assert done.title() == "Setting up"

    for download in plan.downloads:
        done._rows.done(_round_item(download.name))

    assert done.title() == "All set"


def test_the_done_page_says_when_a_download_failed(qtbot, monkeypatch) -> None:
    """
    Given  a done page whose downloads are over, one of them failed
    When   the title is read
    Then   it does not say "All set"
    """
    _fake_speed(monkeypatch)
    assistant, summary, done = _done(qtbot, SetupAppService())
    plan = _show_plan(summary, assistant)
    done.initializePage()
    names = [download.name for download in plan.downloads]
    done._rows.failed(_round_item(names[0]), "no network")
    for name in names[1:]:
        done._rows.done(_round_item(name))

    assert "failed" in done.title()


def test_the_done_page_rows_say_what_each_download_is_for(qtbot, monkeypatch) -> None:
    """
    Given  a plan that downloads a reading model, the page models and a proofreading model
    When   the done page lists them
    Then   every row names its purpose and a name a teacher knows, and its size
    """
    _fake_speed(monkeypatch)
    assistant, summary, done = _done(qtbot, SetupAppService())
    _show_plan(summary, assistant)

    done.initializePage()

    texts = [label.text() for label in done.findChildren(QLabel)]
    assert "Reading handwriting" in texts
    assert "Page models" in texts
    assert "Proofreading" in texts
    assert setup_text.DONE_NAME_PAGE_MODELS in texts


def test_the_done_page_has_one_bar_for_all_downloads(qtbot, monkeypatch) -> None:
    """
    Given  a done page with three downloads
    When   one finishes and another is half way
    Then   the bar is at a half of the way... of three: one and a half over three, and says how
           many are done
    """
    _fake_speed(monkeypatch)
    manager = _FakePullManager()
    assistant, summary, done = _done(qtbot, SetupAppService(), manager)
    plan = _show_plan(summary, assistant)
    done.initializePage()
    assert len(plan.downloads) == 3
    done._rows.done(PAGE_MODELS_ITEM)
    first_pull = next(d.name for d in plan.downloads if d.name.startswith("hf.co"))
    manager.started.emit(first_pull)
    manager.progress.emit("pulling sha256:0a", 4.0e9, 8.0e9)

    assert done._overall.value() == round((1 + 0.5) / 3 * 1000)
    assert done._overall.format() == "1 of 3 downloads"


def test_the_done_page_says_when_there_is_nothing_to_download(qtbot, monkeypatch) -> None:
    """
    Given  a plan without any download
    When   the done page is shown
    Then   the downloads section says so instead of standing as a bare heading, and the bar is gone
    """
    _fake_speed(monkeypatch)
    assistant, _summary, done = _done(qtbot, SetupAppService())
    done._rows.set_downloads([], "")

    done._refresh()

    assert [label.text() for label in done._rows.findChildren(QLabel)] == [setup_text.DONE_NOTHING]
    assert not done._overall.isVisibleTo(done)
    assert done.title() == "All set"


def test_the_done_page_says_the_speed_test_waits_for_the_proofreading_model(
    qtbot, monkeypatch
) -> None:
    """
    Given  a done page whose proofreading model has not arrived
    When   the model arrives
    Then   a line says the speed test starts when it has, and goes
    """
    _fake_speed(monkeypatch)
    manager = _FakePullManager()
    assistant, summary, done = _done(qtbot, SetupAppService(), manager)
    plan = _show_plan(summary, assistant)
    done.initializePage()
    assert done._speed_waits.isVisibleTo(done)

    for download in plan.downloads:
        if download.kind is DownloadKind.OLLAMA_MODEL:
            done._rows.done(_round_item(download.name))

    assert not done._speed_waits.isVisibleTo(done)


@pytest.mark.parametrize(
    "page_id", [page_id for page_id in SetupPageId if page_id is not SetupPageId.DONE]
)
def test_no_widget_of_the_other_pages_floats_outside_its_layout(qtbot, page_id) -> None:
    """
    Given  a page of the assistant (the done page has its own test above)
    When   every visible child is looked up in its parent's layout
    Then   none is outside a layout: a widget like that sits over the text in the corner
    """
    assistant = _assistant(qtbot, _context(SetupAppService()))
    assistant.show()
    assistant.setCurrentId(ORDER.index(page_id))
    deliver_queued_events()

    assert _floating(_page(assistant, page_id)) == []
