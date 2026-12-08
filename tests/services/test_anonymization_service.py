"""Tests for the personal-info removal service: its caches and the spaCy models it loads."""

from __future__ import annotations

from collections.abc import Callable
import logging
from pathlib import Path
import threading
from unittest.mock import MagicMock, patch

import pytest

from teachers_teammate.application.anonymization import (
    AnonymizationResultCache,
    AnonymizationService,
    CachedAnonymizer,
)
from teachers_teammate.domain.anonymization import AnonymizerConfig
from teachers_teammate.infrastructure.spacy_models import SpacyModels
from tests.conftest import make_config


def _no_system_language() -> None:
    """Answer that this computer's language is not known, as a test wants it."""
    return None


def _service(
    system_language: Callable[[], str | None] = _no_system_language,
) -> AnonymizationService:
    """Return a service whose spaCy models are never asked for at construction."""
    return AnonymizationService(names=SpacyModels(), system_language=system_language)


# ── The anonymizer and its caches ─────────────────────────────────────────────


def test_clear_anonymizer_cache_empties_dict() -> None:
    """
    Given  a service with cached anonymizer entries
    When   clear_anonymizer_cache() is called
    Then   the internal cache is empty
    """
    svc = _service()
    svc._anonymizer_cache[("English", object())] = MagicMock()
    assert len(svc._anonymizer_cache) == 1

    svc.clear_anonymizer_cache()

    assert len(svc._anonymizer_cache) == 0


def test_warm_up_anonymizer_builds_it_once_for_later_exports() -> None:
    """
    Given  a service whose anonymizer was warmed up
    When   anonymize_text() is called with the same language and config
    Then   the cached anonymizer is reused instead of being built again
    """
    anonymizer = MagicMock()
    anonymizer.anonymize.return_value = ("x", {})
    svc = _service()

    with patch(
        "teachers_teammate.infrastructure.anonymizer.SpacyAnonymizer", return_value=anonymizer
    ) as ctor:
        svc.warm_up_anonymizer("English")
        svc.anonymize_text("text", "English")

    ctor.assert_called_once()


def test_anonymizer_is_never_used_by_two_threads_at_once() -> None:
    """
    Given  a shared anonymizer and several threads anonymizing through the service
    When   the threads run at the same time
    Then   the anonymizer is never entered by more than one thread at a time
    """
    import time  # noqa: PLC0415

    lock = threading.Lock()
    state = {"inside": 0, "max": 0}

    def _slow_anonymize(text: str):
        with lock:
            state["inside"] += 1
            state["max"] = max(state["max"], state["inside"])
        time.sleep(0.02)
        with lock:
            state["inside"] -= 1
        return text, {}

    anonymizer = MagicMock()
    anonymizer.anonymize.side_effect = _slow_anonymize
    svc = _service()

    with patch(
        "teachers_teammate.infrastructure.anonymizer.SpacyAnonymizer", return_value=anonymizer
    ) as ctor:
        threads = [
            threading.Thread(target=svc.anonymize_text, args=("text", "English")) for _ in range(6)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    assert state["max"] == 1
    ctor.assert_called_once()


@pytest.mark.criterion("Privacy_Preview_Diff_Uses_A_Runs_Settings")
def test_anonymizer_for_shares_one_result_between_run_and_preview(tmp_path: Path) -> None:
    """
    Given  a config whose anonymizer a run asks the service for
    When   the run's anonymizer and anonymize_text() are asked about the same text
    Then   spaCy runs once, so a run and the "What is sent" view agree
    """
    anonymizer = MagicMock()
    anonymizer.anonymize.return_value = ("[PERSON_1] wrote", {"[PERSON_1]": "Anna"})
    svc = _service()

    with patch(
        "teachers_teammate.infrastructure.anonymizer.SpacyAnonymizer", return_value=anonymizer
    ):
        from_run, _ = svc.anonymizer_for(make_config(tmp_path))
        from_run.anonymize("Anna wrote")
        from_view = svc.anonymize_text("Anna wrote", "English")

    anonymizer.anonymize.assert_called_once_with("Anna wrote")
    assert from_view == ("[PERSON_1] wrote", {"[PERSON_1]": "Anna"})


def test_anonymizer_for_resolves_the_settings_and_says_what_it_left_out(
    tmp_path: Path,
) -> None:
    """
    Given  a German document whose automatic extra model is not downloaded
    When   a run asks for the anonymizer of its config
    Then   the anonymizer is built from the resolved settings, and the notice names the model
    """
    from teachers_teammate.domain.anonymization import (  # noqa: PLC0415
        AnonymizerNoticeKind,
    )

    anonymizer = MagicMock()
    svc = _service(lambda: "English")
    config = make_config(
        tmp_path,
        language="German",
        anonymizer_secondary_model="auto:system",
        text_anonymized_enabled=True,
    )

    with (
        patch.object(svc, "list_installed_spacy_models", return_value=[]),
        patch(
            "teachers_teammate.infrastructure.anonymizer.SpacyAnonymizer",
            return_value=anonymizer,
        ),
    ):
        built, notice = svc.anonymizer_for(config)

    assert isinstance(built, CachedAnonymizer)
    assert built._inner is anonymizer
    assert notice is not None
    assert notice.kind is AnonymizerNoticeKind.MODEL_MISSING
    assert (notice.document_language, notice.system_language) == ("German", "English")
    assert notice.missing_model == "en_core_web_sm"


def test_changed_anonymizer_settings_analyse_the_text_again() -> None:
    """
    Given  a text already anonymized with one set of patterns
    When   the preview asks for it with different patterns
    Then   the text is analysed again, because the sent text would differ
    """
    anonymizer = MagicMock()
    anonymizer.anonymize.return_value = ("hidden", {})
    svc = _service()

    with patch(
        "teachers_teammate.infrastructure.anonymizer.SpacyAnonymizer", return_value=anonymizer
    ):
        svc.anonymize_text("text", "English", AnonymizerConfig(patterns=()))
        svc.anonymize_text("text", "English", AnonymizerConfig(patterns=(("ID", r"\d+"),)))

    assert anonymizer.anonymize.call_count == 2


def test_changed_language_analyses_the_text_again() -> None:
    """
    Given  a text already anonymized for English
    When   the same text is asked for in German
    Then   the text is analysed again with the German model
    """
    anonymizer = MagicMock()
    anonymizer.anonymize.return_value = ("hidden", {})
    svc = _service()

    with patch(
        "teachers_teammate.infrastructure.anonymizer.SpacyAnonymizer", return_value=anonymizer
    ) as ctor:
        svc.anonymize_text("text", "English")
        svc.anonymize_text("text", "German")

    assert ctor.call_count == 2
    assert anonymizer.anonymize.call_count == 2


def test_clear_anonymizer_cache_forgets_the_anonymized_texts() -> None:
    """
    Given  a service with a cached anonymized text
    When   clear_anonymizer_cache() is called
    Then   the result cache is empty as well, so no hidden text outlives the reset
    """
    anonymizer = MagicMock()
    anonymizer.anonymize.return_value = ("hidden", {})
    svc = _service()

    with patch(
        "teachers_teammate.infrastructure.anonymizer.SpacyAnonymizer", return_value=anonymizer
    ):
        svc.anonymize_text("text", "English")
        assert len(svc._anonymization_cache) == 1

        svc.clear_anonymizer_cache()

    assert len(svc._anonymization_cache) == 0


# ── The spaCy models ──────────────────────────────────────────────────────────


def test_describe_anonymizer_models_is_empty_without_personal_info_removal(
    tmp_path: Path,
) -> None:
    """
    Given  a config with personal-info removal off
    When   the anonymizer models of the status box are asked for
    Then   there are none, so no model is loaded just to draw the box
    """
    assert _service().describe_anonymizer_models(make_config(tmp_path)) == []


def test_describe_anonymizer_models_names_the_resolved_models(tmp_path: Path, mocker) -> None:
    """
    Given  personal-info removal on, a German document and a system language of English
    When   the anonymizer models of the status box are asked for
    Then   the document model and the system model are named, as a run would load them
    """
    mocker.patch(
        "teachers_teammate.infrastructure.spacy_models.installed_spacy_models",
        return_value=["de_core_news_sm", "en_core_web_sm"],
    )
    cfg = make_config(tmp_path, language="German", anonymization_enabled=True)

    assert _service(lambda: "English").describe_anonymizer_models(cfg) == [
        "de_core_news_sm",
        "en_core_web_sm",
    ]


def test_installed_models_are_listed_once_until_forgotten(caplog: pytest.LogCaptureFixture) -> None:
    """
    Given  a service that resolves anonymizer settings on every preview
    When   the settings are resolved several times, then models are forgotten
    Then   spaCy is asked for its models once per remembered state, and the missing-model
           warning is logged once
    """
    svc = AnonymizationService(names=SpacyModels(), system_language=lambda: "German")
    config = AnonymizerConfig(secondary_model="auto:system")
    with (
        patch.object(svc, "list_installed_spacy_models", return_value=[]) as listing,
        caplog.at_level(logging.WARNING),
    ):
        for _ in range(3):
            svc.resolve_anonymizer_config("English", config)
        assert listing.call_count == 1
        assert caplog.text
        first = len(caplog.records)

        svc.resolve_anonymizer_config("English", config)
        assert len(caplog.records) == first  # same warning is not repeated

        svc.forget_installed_models()
        svc.resolve_anonymizer_config("English", config)

        assert listing.call_count == 2


def test_rereading_the_installed_models_keeps_what_was_warned(monkeypatch) -> None:
    """
    Given  a service that printed a warning once and remembers the installed models
    When   it rereads the installed models, and later forgets them after an install
    Then   the reread asks spaCy again but keeps the warning quiet; only the install lets it
           be printed again
    """
    svc = _service()
    asked: list[int] = []
    monkeypatch.setattr(
        svc, "list_installed_spacy_models", lambda: asked.append(1) or ["de_core_news_sm"]
    )
    svc._remembered_installed_models()
    svc._warned.add("a warning")

    svc.reread_installed_models()
    svc._remembered_installed_models()

    assert asked == [1, 1]
    assert svc._warned == {"a warning"}

    svc.forget_installed_models()

    assert svc._warned == set()


def test_a_chosen_primary_model_counts_for_name_detection(monkeypatch) -> None:
    """
    Given  a chosen primary model that is installed while the model of the document language
           is not
    When   the service is asked whether names can be hidden
    Then   it says yes, because that is the model a run would load
    """
    svc = _service()
    monkeypatch.setattr(svc, "list_installed_spacy_models", lambda: ["de_core_news_sm"])
    svc.forget_installed_models()

    # spaCy itself is not installed under Bazel; only its presence is asked for here.
    monkeypatch.setattr(
        "teachers_teammate.application.anonymization.find_spec",
        lambda name: object() if name == "spacy" else None,
    )
    assert not svc.anonymizer_available("English")
    assert svc.anonymizer_available("English", AnonymizerConfig(primary_model="de_core_news_sm"))


# ── AnonymizationResultCache ──────────────────────────────────────────────


def test_result_cache_returns_a_stored_result() -> None:
    """
    Given  an empty result cache
    When   a result is put and read back
    Then   the stored text and mapping are returned and the size is one
    """
    cache = AnonymizationResultCache()
    mapping = {"[PERSON_1]": "Anna"}

    cache.put(("English", "hash"), ("[PERSON_1] wrote", mapping))

    assert cache.get(("English", "hash")) == ("[PERSON_1] wrote", mapping)
    assert len(cache) == 1


def test_result_cache_returns_none_for_an_unknown_key() -> None:
    """
    Given  an empty result cache
    When   an unknown key is looked up
    Then   the answer is None
    """
    assert AnonymizationResultCache().get(("English", "hash")) is None


def test_result_cache_drops_the_least_recently_used_entry() -> None:
    """
    Given  a cache holding two texts and a capacity of two
    When   a third text is put
    Then   the least recently read entry is gone and the other two are kept
    """
    cache = AnonymizationResultCache(capacity=2)
    cache.put(("a",), ("A", {}))
    cache.put(("b",), ("B", {}))
    cache.get(("a",))  # reading "a" makes "b" the least recently used entry

    cache.put(("c",), ("C", {}))

    assert cache.get(("b",)) is None
    assert cache.get(("a",)) is not None
    assert cache.get(("c",)) is not None


def test_result_cache_clear_forgets_every_text() -> None:
    """
    Given  a cache holding two texts
    When   clear() is called
    Then   the cache is empty
    """
    cache = AnonymizationResultCache()
    cache.put(("a",), ("A", {}))
    cache.put(("b",), ("B", {}))

    cache.clear()

    assert len(cache) == 0


# ── CachedAnonymizer ──────────────────────────────────────────────────────


def _cached(inner: MagicMock, *, prefix: tuple[object, ...] = ("English",)) -> CachedAnonymizer:
    """Return a :class:`CachedAnonymizer` wrapping *inner* with a shared cache."""
    return CachedAnonymizer(inner, AnonymizationResultCache(), prefix)


def test_cached_anonymizer_analyses_the_same_text_once() -> None:
    """
    Given  a cached anonymizer and a text that was already anonymized
    When   anonymize() is called again with that text
    Then   the inner anonymizer is not asked a second time and both calls agree
    """
    inner = MagicMock()
    inner.anonymize.return_value = ("[PERSON_1] wrote", {"[PERSON_1]": "Anna"})
    anon = _cached(inner)

    first = anon.anonymize("Anna wrote")
    second = anon.anonymize("Anna wrote")

    inner.anonymize.assert_called_once_with("Anna wrote")
    assert first == second == ("[PERSON_1] wrote", {"[PERSON_1]": "Anna"})


def test_cached_anonymizer_analyses_different_texts_separately() -> None:
    """
    Given  a cached anonymizer
    When   two different texts are anonymized
    Then   the inner anonymizer runs for each of them
    """
    inner = MagicMock()
    inner.anonymize.side_effect = lambda text: (f"hidden {text}", {})
    anon = _cached(inner)

    anon.anonymize("one")
    anon.anonymize("two")

    assert inner.anonymize.call_count == 2


def test_cached_anonymizer_keys_by_its_settings() -> None:
    """
    Given  two cached anonymizers with different settings over one shared cache
    When   the same text is anonymized through each
    Then   each has its own entry, because the sent text would differ
    """
    cache = AnonymizationResultCache()
    first_inner, second_inner = MagicMock(), MagicMock()
    first_inner.anonymize.return_value = ("hidden by first", {})
    second_inner.anonymize.return_value = ("hidden by second", {})

    first = CachedAnonymizer(first_inner, cache, ("English", "patterns-a"))
    second = CachedAnonymizer(second_inner, cache, ("English", "patterns-b"))

    assert first.anonymize("text")[0] == "hidden by first"
    assert second.anonymize("text")[0] == "hidden by second"
    assert len(cache) == 2


def test_cached_anonymizer_returns_an_independent_mapping() -> None:
    """
    Given  a cached anonymizer whose result is already cached
    When   the mapping of the cached result is changed by the caller
    Then   the next call still returns the original mapping
    """
    inner = MagicMock()
    inner.anonymize.return_value = ("[PERSON_1] wrote", {"[PERSON_1]": "Anna"})
    anon = _cached(inner)
    anon.anonymize("Anna wrote")

    _text, mapping = anon.anonymize("Anna wrote")
    mapping.clear()

    assert anon.anonymize("Anna wrote")[1] == {"[PERSON_1]": "Anna"}


def test_cached_anonymizer_delegates_restore() -> None:
    """
    Given  a cached anonymizer
    When   restore() is called
    Then   the wrapped anonymizer puts the names back
    """
    inner = MagicMock()
    inner.restore.return_value = "Anna wrote"
    anon = _cached(inner)

    assert anon.restore("[PERSON_1] wrote", {"[PERSON_1]": "Anna"}) == "Anna wrote"
    inner.restore.assert_called_once_with("[PERSON_1] wrote", {"[PERSON_1]": "Anna"})


def test_cached_anonymizer_shares_one_entry_between_two_instances() -> None:
    """
    Given  two cached anonymizers with the same settings over one shared cache
    When   both anonymize the same text
    Then   the wrapped anonymizer runs once, so a preview and a run share the result
    """
    cache = AnonymizationResultCache()
    inner = MagicMock()
    inner.anonymize.return_value = ("[PERSON_1] wrote", {})
    prefix = ("English", "settings")

    CachedAnonymizer(inner, cache, prefix).anonymize("Anna wrote")
    CachedAnonymizer(inner, cache, prefix).anonymize("Anna wrote")

    inner.anonymize.assert_called_once_with("Anna wrote")


def test_result_cache_survives_parallel_readers_and_writers() -> None:
    """
    Given  a small cache that several threads fill and read at once
    When   lookups race with evictions
    Then   nothing raises (a lookup of an entry evicted meanwhile is a miss, not a KeyError)
    """
    import threading  # noqa: PLC0415

    cache = AnonymizationResultCache(capacity=4)
    errors: list[BaseException] = []

    def hammer(offset: int) -> None:
        try:
            for i in range(2000):
                key = ("k", (i + offset) % 16)
                cache.put(key, ("t", {}))
                cache.get(("k", (i * 7 + offset) % 16))
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=hammer, args=(n,)) for n in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    assert len(cache) <= 4


def test_anonymizer_for_asks_again_which_models_are_installed(tmp_path: Path) -> None:
    """
    Given  a session that already listed the installed models, then one more is installed
           outside the app
    When   a run asks for the anonymizer of its config
    Then   the new model is used and nothing is reported as left out
    """
    svc = _service(lambda: "English")
    config = make_config(tmp_path, language="German", anonymizer_secondary_model="auto:system")
    installed = ["de_core_news_sm"]

    with (
        patch.object(svc, "list_installed_spacy_models", side_effect=lambda: list(installed)),
        patch("teachers_teammate.infrastructure.anonymizer.SpacyAnonymizer"),
    ):
        _, before = svc.anonymizer_for(config)
        installed.append("en_core_web_sm")
        _, after = svc.anonymizer_for(config)

    assert before is not None
    assert after is None
