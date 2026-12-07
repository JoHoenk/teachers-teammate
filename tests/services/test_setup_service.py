"""Unit tests for :class:`~teachers_teammate.application.ai_resources.SetupService`."""

from __future__ import annotations

from unittest.mock import patch

from teachers_teammate.composition import build_app_services
from teachers_teammate.application.ai_resources import (
    HandIn,
    OllamaStatus,
    ProofreadingPlace,
    SetupAnswers,
)
from teachers_teammate.settings_schema import DEFAULTS
from teachers_teammate.domain.hardware_profile import (
    DetectionReason,
    HardwareDetection,
    HardwareProfile,
)
from teachers_teammate.domain.model_fit import ModelRating, Suitability
from teachers_teammate.domain.ollama_address import ServerPlace
from teachers_teammate.domain.ollama_discovery import OllamaState
from teachers_teammate.domain.ollama_snapshot import InstalledModel, ServerSnapshot

#: The setup plan's own module: which model a plan recommends is decided there, so that is where
#: the test stands in for the catalog's best model.
_SETUP = "teachers_teammate.application.ai_resources._setup"


def test_the_setup_plan_comes_from_the_facts_and_the_ratings() -> None:
    """
    Given  a computer with a running Ollama, no models and 100 GB of free disk space
    When   plan_setup is asked for handwritten pages and local proofreading
    Then   the facts are gathered once and the setup plan names the recommended models
    """

    setup = build_app_services().setup
    answers = SetupAnswers(
        language="German",
        hand_in=HandIn.HANDWRITTEN,
        proofreading=ProofreadingPlace.LOCAL,
        ollama_url="http://127.0.0.1:11434",
        hardware_profile="auto",
        local_ai_shown=True,
    )
    hardware = HardwareDetection(profile=HardwareProfile.CARD_8GB, reason=DetectionReason.MANUAL)
    recommended = {"ocr": "qwen2.5vl:7b", "general": "gemma4:e4b"}
    asked_cached_only: list[bool] = []

    def rate(tags, task, profile, url, **kwargs):
        asked_cached_only.append(kwargs["cached_only"])
        return [
            ModelRating(
                tag=tag,
                task=task,
                model_uses=None,
                suitability=Suitability.BEST,
                memory_gb=None,
                note="",
            )
            for tag in tags
        ]

    with (
        patch.object(
            setup._ollama,
            "ollama_status",
            return_value=OllamaStatus(OllamaState.RUNNING, ServerPlace.THIS_COMPUTER),
        ),
        patch.object(setup._ollama, "snapshot", return_value=ServerSnapshot()),
        patch.object(setup._recommendations, "resolve_hardware_profile", return_value=hardware),
        patch.object(setup._anonymization, "anonymizer_available", return_value=False),
        patch.object(setup._addons, "is_addon_available", return_value=True),
        patch.object(
            setup._anonymization, "spacy_model_for_language", return_value="de_core_news_sm"
        ),
        patch.object(setup._providers, "missing_provider_package", return_value=None),
        patch.object(setup._reader, "page_models_installed", return_value=False),
        patch.object(setup._recommendations, "rate_ollama_models", side_effect=rate),
        patch(
            f"{_SETUP}.best_model",
            side_effect=lambda task, profile, **kwargs: recommended[task],
        ),
        patch.object(setup._ollama, "free_disk_gb", return_value=100.0),
    ):
        plan = setup.plan_setup(answers, dict(DEFAULTS))

    assert plan.settings["ocr_model"] == "qwen2.5vl:7b"
    assert plan.settings["correction_model"] == "gemma4:e4b"
    assert plan.batch["recognition_enabled"] is True
    assert [download.name for download in plan.downloads] == [
        "page_models",
        "qwen2.5vl:7b",
        "gemma4:e4b",
    ]
    # Background thread: an installed model outside the catalog is classified by the server.
    assert asked_cached_only
    assert not any(asked_cached_only)


def test_the_plan_and_the_model_choices_are_made_from_one_set_of_facts() -> None:
    """
    Given  a computer with a running Ollama that holds one model
    When   plan_with_model_choices is asked for local proofreading
    Then   the facts are gathered once, the setup plan is the one plan_setup gives, and the
           choices carry its proofreading model as the suggestion and list the installed one
    """

    setup = build_app_services().setup
    answers = SetupAnswers(
        language="German",
        hand_in=HandIn.TYPED,
        proofreading=ProofreadingPlace.LOCAL,
        ollama_url="http://127.0.0.1:11434",
        hardware_profile="auto",
        local_ai_shown=True,
    )
    hardware = HardwareDetection(profile=HardwareProfile.CARD_8GB, reason=DetectionReason.MANUAL)

    def rate(tags, task, profile, url, **kwargs):
        return [
            ModelRating(
                tag=tag,
                task=task,
                model_uses=None,
                suitability=Suitability.BEST,
                memory_gb=None,
                note="",
            )
            for tag in tags
        ]

    with (
        patch.object(
            setup._ollama,
            "ollama_status",
            return_value=OllamaStatus(OllamaState.RUNNING, ServerPlace.THIS_COMPUTER),
        ),
        patch.object(
            setup._ollama,
            "snapshot",
            return_value=ServerSnapshot(models=(InstalledModel("mymodel:7b"),)),
        ) as listing,
        patch.object(setup._recommendations, "resolve_hardware_profile", return_value=hardware),
        patch.object(setup._anonymization, "anonymizer_available", return_value=False),
        patch.object(setup._addons, "is_addon_available", return_value=True),
        patch.object(
            setup._anonymization, "spacy_model_for_language", return_value="de_core_news_sm"
        ),
        patch.object(setup._providers, "missing_provider_package", return_value=None),
        patch.object(setup._reader, "page_models_installed", return_value=False),
        patch.object(setup._recommendations, "rate_ollama_models", side_effect=rate),
        patch(f"{_SETUP}.best_model", return_value="gemma4:e4b"),
        patch.object(setup._ollama, "free_disk_gb", return_value=100.0),
    ):
        plan, choices = setup.plan_with_model_choices(answers, dict(DEFAULTS))
        again = setup.plan_setup(answers, dict(DEFAULTS))

    assert plan == again
    assert choices.suggested == plan.settings["correction_model"] == "gemma4:e4b"
    assert "mymodel:7b" in {choice.tag for choice in choices.choices}
    assert listing.call_count == 2  # once for the combined call, once for plan_setup
