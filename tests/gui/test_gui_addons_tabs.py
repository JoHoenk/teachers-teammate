"""Widget tests for the Add-ons tabs: each tab owns its rows, its ticks and what it reports.

The page tests (``test_gui_addons_page.py``) check the page as a whole — the tabs, the status
line and the round.  These tests check one tab at a time: a tab is handed a deep link's entries
or the installation check's answer, and answers for itself what the teacher ticked.
"""

from __future__ import annotations

from PySide6.QtWidgets import QCheckBox
import pytest

from teachers_teammate.domain.install_item import InstallItem, InstallKind
from teachers_teammate.domain.hardware_profile import HardwareProfileSetting
from teachers_teammate.domain.name_models import BUNDLED_NAME_MODELS, NAME_MODELS
from teachers_teammate.texts import addons as txt
from teachers_teammate.texts.settings import license_tooltip
from teachers_teammate.texts.setup import name_model_choice
from teachers_teammate.gui.settings.addons import (
    DetectedAddons,
    NameDetectionTab,
    OllamaModelsTab,
)

from ._gui_harness import FakeGuiService, drain, settings_context
from ._service_stubs import RecommendationServiceStub

#: The German name-detection model.
GERMAN_NAMES = InstallItem(InstallKind.SPACY, "de_core_news_sm")


class _LicensedGuiService(FakeGuiService):
    """The GUI fake that knows each model's licence, as the installed inventory does."""

    def license_of(self, part: str) -> str | None:
        return "LGPL-LR" if part == "fr_core_news_sm" else "MIT"


def _ticked(tab: NameDetectionTab) -> list[InstallItem]:
    """Return the items of the boxes *tab* shows ticked."""
    return [key for key, box in tab.checkboxes.items() if _is_ticked(box)]


def _is_ticked(box: QCheckBox) -> bool:
    """Return whether *box* is ticked and could be ticked (installed ones cannot)."""
    return box.isChecked() and box.isEnabled()


def test_a_deep_link_ticks_the_name_detection_model_it_names(qtbot) -> None:
    """
    Given  the Name detection tab
    When   a deep link names one model
    Then   that model's box is ticked
    """
    context = settings_context(RecommendationServiceStub())
    tab = NameDetectionTab(context.addons)
    qtbot.addWidget(tab)

    tab.preselect([GERMAN_NAMES])
    assert _ticked(tab) == [GERMAN_NAMES]


def test_the_name_detection_tab_marks_the_bundled_models_and_prices_the_french_one(qtbot) -> None:
    """
    Given  the Name detection tab of an installed app, which carries five of the six models
    When   the tab is built and the installation check reports what is there
    Then   the bundled boxes say included and cannot be ticked, and the French box names its size and licence
    """
    context = settings_context(_LicensedGuiService())
    tab = NameDetectionTab(context.addons)
    qtbot.addWidget(tab)

    french = InstallItem(InstallKind.SPACY, "fr_core_news_sm")
    french_label = name_model_choice("french", "fr_core_news_sm")

    # A model the app carries needs no size; the French box names the bytes it costs.
    assert tab.labels[GERMAN_NAMES] == name_model_choice("german", "de_core_news_sm")
    assert tab.labels[french] == txt.model_file_label(
        french_label, NAME_MODELS["fr_core_news_sm"].size
    )
    assert tab.checkboxes[french].toolTip() == license_tooltip("LGPL-LR")

    tab.mark_installed({}, bundled=BUNDLED_NAME_MODELS)

    for model_id in BUNDLED_NAME_MODELS:
        box = tab.checkboxes[InstallItem(InstallKind.SPACY, model_id)]
        assert box.text().endswith(txt.BUNDLED_MARK)
        assert not box.isEnabled()
    assert tab.checkboxes[french].isEnabled()
    assert txt.BUNDLED_MARK not in tab.checkboxes[french].text()


def test_the_ollama_tab_lists_the_catalog_and_marks_a_downloaded_model(qtbot) -> None:
    """
    Given  the AI models for this computer tab and a check that finds one model downloaded
    When   the tab is told what is installed
    Then   that row shows a tick in the Size column, cannot be ticked, and the others can
    """
    from teachers_teammate.domain.model_catalog import DEFAULT_OCR_MODEL  # noqa: PLC0415

    context = settings_context(RecommendationServiceStub())
    tab = OllamaModelsTab(
        recommendations=context.ai.recommendations,
        hardware_setting=HardwareProfileSetting.CARD_8GB,
        ollama_url="http://127.0.0.1:11434",
    )
    qtbot.addWidget(tab)
    drain(qtbot)  # the tab resolved the profile for this computer when it was built

    assert DEFAULT_OCR_MODEL in tab.all_tags()

    tab.mark_installed(
        DetectedAddons(
            installed={InstallItem(InstallKind.OLLAMA, DEFAULT_OCR_MODEL): True},
            model_sizes={DEFAULT_OCR_MODEL: 5_000_000_000},
        )
    )

    item = tab._model_items[DEFAULT_OCR_MODEL]
    assert item.text(3).startswith("✓")
    # The models the app ticks for download are the ones still missing, never this one.
    assert DEFAULT_OCR_MODEL not in tab.checked_models()
