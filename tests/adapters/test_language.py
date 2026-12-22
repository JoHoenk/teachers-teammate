"""Unit tests for the extra detection model default and the system-locale mapping."""

from __future__ import annotations

from dataclasses import replace
import os
from pathlib import Path

import pytest

from teachers_teammate.settings_schema import DEFAULTS
from teachers_teammate.domain.anonymization import (
    SECONDARY_MODEL_AUTO,
    SECONDARY_MODEL_NONE,
    AnonymizerConfig,
    AnonymizerNoticeKind,
    resolve_anonymizer_config,
)
from teachers_teammate.domain.language import LANGUAGES, language_from_locale
from teachers_teammate.domain.name_models import (
    BUNDLED_NAME_MODELS,
    FALLBACK_SPACY_MODEL,
    NAME_MODELS,
    SPACY_MODELS,
    spacy_model_for,
)
from teachers_teammate.infrastructure.system_locale import system_language, system_locale_code
from teachers_teammate.messages import MessageKey
from tests.conftest import make_config

# ── language_from_locale ───────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("de_DE", "German"),
        ("de_DE.UTF-8", "German"),
        ("de-DE", "German"),
        ("de", "German"),
        ("en_US", "English"),
        ("fr_FR@euro", "French"),
        ("pt_BR", "Portuguese"),
    ],
)
def test_locale_maps_to_language_name(code: str, expected: str) -> None:
    """
    Given  a system locale code
    When   language_from_locale() is called
    Then   it returns the language name used in the document-language list
    """
    assert language_from_locale(code) == expected


@pytest.mark.parametrize("code", ["", None, "C", "POSIX", "tlh_KL"])
def test_locale_unknown_gives_none(code: str | None) -> None:
    """
    Given  an empty, unset or unsupported locale
    When   language_from_locale() is called
    Then   it returns None
    """
    assert language_from_locale(code) is None


def test_every_mapped_language_is_offered() -> None:
    """
    Given  the language list the pickers show
    When   a locale is mapped to a language name
    Then   that name is one of them (so the name exists in the UI)
    """
    for code in ("en_GB", "de_AT", "fr_BE", "es_ES", "it_IT", "pt_PT", "nl_NL"):
        assert language_from_locale(code) in LANGUAGES


# ── system locale ──────────────────────────────────────────────────────────


def test_system_locale_falls_back_to_environment() -> None:
    """
    Given  locale.getlocale() reports nothing
    When   system_locale_code() is asked
    Then   it uses LANG, and system_language() names that language
    """
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("locale.getlocale", lambda: (None, None))
        patch.setenv("LANG", "de_DE.UTF-8")
        patch.delenv("LC_ALL", raising=False)
        patch.delenv("LC_MESSAGES", raising=False)

        assert system_locale_code() == "de_DE.UTF-8"
        assert system_language() == "German"


def test_system_language_none_when_nothing_is_set() -> None:
    """
    Given  neither locale.getlocale(), LANG/LC_ALL nor macOS report a locale
    When   system_language() is asked
    Then   it returns None instead of guessing
    """
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("locale.getlocale", lambda: (None, None))
        patch.setattr("teachers_teammate.infrastructure.system_locale._macos_locale", lambda: "")
        for name in ("LC_ALL", "LC_MESSAGES", "LANG"):
            patch.delenv(name, raising=False)

        assert system_language() is None


# ── resolving the extra detection model ────────────────────────────────────


def test_auto_uses_the_system_language_model() -> None:
    """
    Given  the "auto:system" default, a German document and an English system
    When   the anonymizer config is resolved
    Then   the English model is added as the extra detection model, and there is nothing to say
    """
    resolved, notice = resolve_anonymizer_config(
        AnonymizerConfig(secondary_model=SECONDARY_MODEL_AUTO),
        document_language="German",
        system_language="English",
        installed_models=["de_core_news_sm", "en_core_web_sm"],
    )

    assert resolved.secondary_model == "en_core_web_sm"
    assert notice is None


def test_auto_drops_the_extra_model_for_the_same_language() -> None:
    """
    Given  "auto:system" and a system language whose model is already the primary one
    When   the anonymizer config is resolved
    Then   no extra model is used (a second pass with the same model adds nothing)
    """
    resolved, notice = resolve_anonymizer_config(
        AnonymizerConfig(secondary_model=SECONDARY_MODEL_AUTO),
        document_language="German",
        system_language="German",
        installed_models=["de_core_news_sm"],
    )

    assert resolved.secondary_model is None
    assert notice is None


def test_auto_missing_model_reports_the_model_and_skips() -> None:
    """
    Given  "auto:system" but the system language's model is not downloaded
    When   the anonymizer config is resolved
    Then   no extra model is used, and the notice names the model that is missing
    """
    resolved, notice = resolve_anonymizer_config(
        AnonymizerConfig(secondary_model=SECONDARY_MODEL_AUTO),
        document_language="German",
        system_language="English",
        installed_models=["de_core_news_sm"],
    )

    assert resolved.secondary_model is None
    assert notice is not None and notice.kind is AnonymizerNoticeKind.MODEL_MISSING
    said = notice.message
    assert said.key is MessageKey.ANONYMIZER_EXTRA_MODEL_MISSING
    assert said.args["model"] == "en_core_web_sm"


def test_auto_without_system_language_reports_it_and_skips() -> None:
    """
    Given  "auto:system" and a system language that could not be determined
    When   the anonymizer config is resolved
    Then   no extra model is used, and the notice says the language is unknown
    """
    resolved, notice = resolve_anonymizer_config(
        AnonymizerConfig(secondary_model=SECONDARY_MODEL_AUTO),
        document_language="German",
        system_language=None,
    )

    assert resolved.secondary_model is None
    assert notice is not None and notice.kind is AnonymizerNoticeKind.LANGUAGE_UNKNOWN
    said = notice.message
    assert said.key is MessageKey.ANONYMIZER_EXTRA_MODEL_UNKNOWN
    assert said.args["document_language"] == "German"


def test_explicit_model_is_kept_even_when_missing() -> None:
    """
    Given  an explicitly chosen extra model that is not installed
    When   the anonymizer config is resolved
    Then   it is kept as it is (the anonymizer then fails as before), without a notice
    """
    resolved, notice = resolve_anonymizer_config(
        AnonymizerConfig(secondary_model="xx_ent_wiki_sm"),
        document_language="German",
        system_language="English",
        installed_models=["de_core_news_sm"],
    )

    assert resolved.secondary_model == "xx_ent_wiki_sm"
    assert notice is None


@pytest.mark.parametrize("configured", [None, SECONDARY_MODEL_NONE, ""])
def test_explicit_none_means_no_extra_model(configured: str | None) -> None:
    """
    Given  a config that switches the extra pass off (None, "none" or "")
    When   the anonymizer config is resolved
    Then   no extra model is used, and nothing is said about it
    """
    resolved, notice = resolve_anonymizer_config(
        AnonymizerConfig(secondary_model=configured),
        document_language="German",
        system_language="English",
        installed_models=["de_core_news_sm", "en_core_web_sm"],
    )

    assert resolved.secondary_model is None
    assert notice is None


def test_resolution_keeps_primary_and_patterns() -> None:
    """
    Given  a config with an explicit primary model and patterns
    When   the extra model is resolved
    Then   the primary model and the patterns are unchanged
    """
    config = AnonymizerConfig(
        primary_model="xx_ent_wiki_sm",
        secondary_model=SECONDARY_MODEL_AUTO,
        patterns=(("EMAIL", r"\S+@\S+"),),
    )

    resolved, _notice = resolve_anonymizer_config(
        config, document_language="German", system_language="English", installed_models=()
    )

    assert resolved.primary_model == "xx_ent_wiki_sm"
    assert resolved.patterns == (("EMAIL", r"\S+@\S+"),)


# ── the fallback model ─────────────────────────────────────────────────────


@pytest.mark.criterion("Language_Model_Download_Falls_Back_To_The_Multilingual_Model")
def test_a_missing_language_model_falls_back_to_the_multilingual_one() -> None:
    """
    Given  German documents, no chosen primary model, and no German name model installed
    When   the anonymizer config is resolved
    Then   the multilingual model hides the names, and a notice says the German one finds more
    """
    resolved, notice = resolve_anonymizer_config(
        AnonymizerConfig(),
        document_language="German",
        installed_models=["xx_ent_wiki_sm"],
    )

    assert resolved.primary_model == FALLBACK_SPACY_MODEL
    assert notice is not None and notice.kind is AnonymizerNoticeKind.FALLBACK_MODEL
    said = notice.message
    assert said.key is MessageKey.ANONYMIZER_FALLBACK_MODEL
    assert said.args["model"] == "de_core_news_sm"


def test_a_language_without_a_model_of_its_own_says_nothing() -> None:
    """
    Given  documents in a language spaCy has no model for
    When   the anonymizer config is resolved
    Then   the multilingual model is used, and nothing is said about a missing one
    """
    resolved, notice = resolve_anonymizer_config(
        AnonymizerConfig(),
        document_language="Klingon",
        installed_models=["xx_ent_wiki_sm"],
    )

    assert spacy_model_for("Klingon") == FALLBACK_SPACY_MODEL
    assert resolved.primary_model is None
    assert notice is None


def test_no_fallback_is_promised_when_the_multilingual_model_is_missing_too() -> None:
    """
    Given  German documents, no chosen primary model, and neither name model installed
    When   the anonymizer config is resolved
    Then   the config is unchanged and nothing is said: the run fails on the model it asks for
    """
    resolved, notice = resolve_anonymizer_config(
        AnonymizerConfig(),
        document_language="German",
        installed_models=[],
    )

    assert resolved.primary_model is None
    assert notice is None


def test_a_chosen_primary_model_is_not_replaced_by_the_fallback() -> None:
    """
    Given  a chosen primary model that is not installed
    When   the anonymizer config is resolved
    Then   it is kept as it is (the anonymizer then fails as before), without a notice
    """
    resolved, notice = resolve_anonymizer_config(
        AnonymizerConfig(primary_model="de_core_news_sm"),
        document_language="German",
        installed_models=["xx_ent_wiki_sm"],
    )

    assert resolved.primary_model == "de_core_news_sm"
    assert notice is None


# ── config compatibility ───────────────────────────────────────────────────


def test_default_extra_model_is_auto_system() -> None:
    """
    Given  the shipped defaults
    When   they are read
    Then   the extra detection model follows the system language
    """
    assert DEFAULTS["anonymizer_secondary_model"] == SECONDARY_MODEL_AUTO
    assert AnonymizerConfig().secondary_model is None


def test_old_config_with_none_still_means_no_extra_model(tmp_path: Path) -> None:
    """
    Given  a settings value saved by an older version (None) and a config file holding "none"
    When   a Config is built from it
    Then   no extra model is used, so an earlier choice is honoured
    """
    from teachers_teammate.infrastructure.settings_store import (  # noqa: PLC0415
        TomlSettingsFile,
    )

    config = make_config(tmp_path, anonymizer_secondary_model=None)
    assert config.anonymizer.secondary_model is None

    path = tmp_path / "ocr.toml"
    path.write_text('anonymizer_secondary_model = "none"\n', encoding="utf-8")
    assert (
        TomlSettingsFile().load(path).values["anonymizer_secondary_model"] == SECONDARY_MODEL_NONE
    )


def test_replacing_a_config_field_keeps_the_resolved_value() -> None:
    """
    Given  a resolved anonymizer config
    When   another field is replaced
    Then   the resolved extra model stays as it was resolved
    """
    resolved, _notice = resolve_anonymizer_config(
        AnonymizerConfig(secondary_model=SECONDARY_MODEL_AUTO),
        document_language="German",
        system_language="English",
        installed_models=["en_core_web_sm"],
    )

    assert replace(resolved, primary_model="de_core_news_sm").secondary_model == "en_core_web_sm"


def test_spacy_model_for_unknown_language_falls_back() -> None:
    """
    Given  a language spaCy has no model for
    When   spacy_model_for() is asked
    Then   it returns the multilingual model
    """
    assert spacy_model_for("Klingon") == "xx_ent_wiki_sm"


def test_every_offered_spacy_model_is_a_pinned_file_set() -> None:
    """
    Given  the models the app offers
    When   their file sets are looked up
    Then   each has one, and the fallback is among them
    """
    offered = {*SPACY_MODELS.values(), FALLBACK_SPACY_MODEL}

    assert offered <= set(NAME_MODELS)


def test_the_multilingual_and_the_five_languages_of_the_app_ship() -> None:
    """
    Given  the name-detection models the app knows
    When   the bundled ones are read
    Then   five ship, French is left out, and the fallback is one of the five
    """
    assert BUNDLED_NAME_MODELS == set(NAME_MODELS) - {"fr_core_news_sm"}
    assert FALLBACK_SPACY_MODEL in BUNDLED_NAME_MODELS


def _addon_lock() -> Path:
    """Return the add-on lock from the Bazel runfiles, or from the source checkout."""
    root = os.environ.get("TEST_SRCDIR", "")
    relative = os.environ.get("ADDON_LOCK", "")
    if root and relative:
        return Path(root) / relative
    return Path(__file__).resolve().parents[2] / "requirements_addons_lock.txt"


def test_every_spacy_pin_matches_the_locked_spacy() -> None:
    """
    Given  the pinned model versions and the add-on lock
    When   the locked spaCy version is read
    Then   every pin's major.minor is the same — a spaCy bump is a model bump
    """
    locked = next(
        line.split("==")[1].strip().rstrip("\\")
        for line in _addon_lock().read_text(encoding="utf-8").splitlines()
        if line.startswith("spacy==")
    )

    assert {model.revision.rsplit(".", 1)[0] for model in NAME_MODELS.values()} == {
        locked.rsplit(".", 1)[0]
    }


def test_a_name_model_url_names_the_pinned_release_wheel() -> None:
    """
    Given  a model the app offers
    When   its download address is built
    Then   it is the GitHub release of the pinned version, with the wheel name spaCy publishes
    """
    model = NAME_MODELS["en_core_web_sm"]

    assert model.url(model.files[0]) == (
        "https://github.com/explosion/spacy-models/releases/download/"
        "en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl"
    )


def test_a_model_the_app_does_not_offer_has_no_address() -> None:
    """
    Given  a model name the app does not offer
    When   its file set is looked up
    Then   it raises instead of guessing a version
    """
    with pytest.raises(KeyError):
        NAME_MODELS["es_core_news_sm"]


# ── Windows and macOS locale names ─────────────────────────────────────────


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("Dutch_Netherlands.1252", "Dutch"),
        ("English_United States", "English"),
        ("German_Germany", "German"),
        ("Portuguese_Brazil", "Portuguese"),
    ],
)
def test_windows_locale_names_map_to_language_name(code: str, expected: str) -> None:
    """
    Given  a Windows locale name that spells the language out
    When   language_from_locale() is called
    Then   it returns the language name used in the document-language list
    """
    assert language_from_locale(code) == expected


def test_system_language_understands_a_windows_locale() -> None:
    """
    Given  locale.getlocale() answers like Windows does ("Dutch_Netherlands", "1252")
    When   system_language() is asked
    Then   it names the language instead of giving None
    """
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("locale.getlocale", lambda: ("Dutch_Netherlands", "1252"))

        assert system_language() == "Dutch"
