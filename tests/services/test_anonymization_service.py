"""Tests for the personal-info removal service: its caches and the spaCy models it loads."""

from __future__ import annotations

from collections.abc import Callable
import logging
from pathlib import Path
import threading
import time
from typing import cast
from unittest.mock import MagicMock, patch

import pytest

from teachers_teammate.application.anonymization import (
    AnonymizationResultCache,
    AnonymizationService,
    CachedAnonymizer,
)
from teachers_teammate.application.ports import NameHider
from teachers_teammate.domain.anonymization import (
    AnonymizerConfig,
    AnonymizerNotice,
    AnonymizerNoticeKind,
)
from teachers_teammate.domain.name_models import BUNDLED_NAME_MODELS, FALLBACK_SPACY_MODEL
from teachers_teammate.exceptions import ProviderNotAvailableError
from teachers_teammate.infrastructure.model_files import ModelStore
from teachers_teammate.infrastructure.spacy_models import SpacyModels
from teachers_teammate.messages import detail, personal_info_setup_failed
from tests.conftest import make_config
from tests.fakes.fake_name_models import FakeNameHider, FakeNameModels


def _no_system_language() -> None:
    """Answer that this computer's language is not known, as a test wants it."""
    return None


def _service(
    system_language: Callable[[], str | None] = _no_system_language,
) -> AnonymizationService:
    """Return a service whose spaCy models are never asked for at construction."""
    return AnonymizationService(names=SpacyModels(ModelStore()), system_language=system_language)


def _service_over(
    names: FakeNameModels, system_language: str | None = None
) -> AnonymizationService:
    """Return a service over scripted name models, on a computer set to *system_language*."""
    return AnonymizationService(names=names, system_language=lambda: system_language)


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


def test_describe_anonymizer_models_names_the_resolved_models(tmp_path: Path) -> None:
    """
    Given  personal-info removal on, a German document and a system language of English
    When   the anonymizer models of the status box are asked for
    Then   the document model and the system model are named, as a run would load them
    """
    svc = AnonymizationService(
        names=FakeNameModels(installed=["de_core_news_sm", "en_core_web_sm"]),
        system_language=lambda: "English",
    )
    cfg = make_config(tmp_path, language="German", anonymization_enabled=True)

    assert svc.describe_anonymizer_models(cfg) == [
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
    svc = AnonymizationService(names=SpacyModels(ModelStore()), system_language=lambda: "German")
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


@pytest.mark.criterion("Ready_After_Install_Hides_Names_Without_A_Download")
def test_the_installed_app_hides_names_in_its_bundled_languages_at_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Given  an install that carries the five name models and downloaded nothing
    When   name hiding is asked about each bundled language and one without a model of its own
    Then   it answers yes for every one of them
    """
    svc = _service_over(FakeNameModels(installed=sorted(BUNDLED_NAME_MODELS)))
    # spaCy itself is not installed under Bazel; only its presence is asked for here.
    monkeypatch.setattr(
        "teachers_teammate.application.anonymization.find_spec",
        lambda name: object() if name == "spacy" else None,
    )

    assert [
        language
        for language in ("German", "English", "Dutch", "Portuguese", "Spanish")
        if not svc.anonymizer_available(language)
    ] == []


@pytest.mark.criterion("Language_Model_Download_Falls_Back_To_The_Multilingual_Model")
def test_a_french_text_is_hidden_with_the_multilingual_model_and_says_so(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """
    Given  a French document and an install without the French model, with nothing chosen
    When   the anonymizer settings are resolved
    Then   the multilingual model hides the names, and a warning names the French model
    """
    svc = _service_over(FakeNameModels(installed=["xx_ent_wiki_sm", "de_core_news_sm"]))

    with caplog.at_level(logging.WARNING):
        resolved = svc.resolve_anonymizer_config("French", AnonymizerConfig())

    assert resolved.primary_model == FALLBACK_SPACY_MODEL
    assert "fr_core_news_sm" in caplog.text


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


# ── The result cache, the lock, the notices and the models ────────────────────


def test_a_cache_keeps_one_text_however_small_it_is_asked_to_be() -> None:
    """
    Given  a cache asked to keep no text at all
    When   two texts are put
    Then   the last one is still there, because an eviction never empties the cache
    """
    cache = AnonymizationResultCache(capacity=0)

    cache.put(("a",), ("A", {}))
    cache.put(("b",), ("B", {}))

    assert len(cache) == 1
    assert cache.get(("b",)) is not None


class _WaitingLock:
    """A lock that says when a caller had to wait for it, so a test stops waiting instead."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        #: Set once a second caller had to wait, which is the overlap a test needs.
        self.waited = threading.Event()

    def acquire(self, blocking: bool = True, timeout: float = -1.0) -> bool:
        """Take the lock, saying so when that means waiting for the thread that holds it."""
        if self._lock.acquire(blocking=False):
            return True
        self.waited.set()
        return self._lock.acquire(blocking, timeout)

    def release(self) -> None:
        """Give the lock back."""
        self._lock.release()

    def __enter__(self) -> bool:
        return self.acquire()

    def __exit__(self, *exc: object) -> None:
        self.release()


def _waiting_lock() -> _WaitingLock:
    """Return the lock a test hands the anonymizer, watching who has to wait for it."""
    return _WaitingLock()


def test_cached_anonymizer_enters_the_model_once_at_a_time() -> None:
    """
    Given  a cached anonymizer holding a lock, and four callers asking at once
    When   the first caller's model call is held until another has to wait for the lock
    Then   a caller does wait for it, and the model is entered by one thread only
    """
    lock = _waiting_lock()
    inside = {"now": 0, "most": 0}
    entered, release = threading.Event(), threading.Event()

    def _held(text: str):
        inside["now"] += 1
        inside["most"] = max(inside["most"], inside["now"])
        entered.set()
        release.wait(5)  # the model stays inside until the test has seen who waits
        inside["now"] -= 1
        return text, {}

    inner = MagicMock(spec=NameHider)
    inner.anonymize.side_effect = _held
    anon = CachedAnonymizer(
        inner, AnonymizationResultCache(), ("English",), cast("threading.RLock", lock)
    )
    threads = [threading.Thread(target=anon.anonymize, args=(f"text {n}",)) for n in range(4)]
    for thread in threads:
        thread.start()
    assert entered.wait(5), "the model was never entered"
    try:
        assert lock.waited.wait(5), "no caller had to wait for the model to be left"
        assert inside["most"] == 1, f"{inside['most']} threads were inside the model at once"
    finally:
        release.set()
        for thread in threads:
            thread.join(5)


def test_a_caller_waiting_for_the_lock_uses_what_the_first_one_stored() -> None:
    """
    Given  a cached anonymizer whose model is held in the middle of one text
    When   a second caller asks for that text and has to wait for the lock
    Then   the model runs once, because the second finds the entry the first stored
    """
    lock = _waiting_lock()
    entered, release = threading.Event(), threading.Event()
    calls: list[str] = []

    def _held(text: str):
        calls.append(text)
        entered.set()
        release.wait(5)  # the model stays inside until the second caller waits for the lock
        return "hidden", {}

    inner = MagicMock(spec=NameHider)
    inner.anonymize.side_effect = _held
    anon = CachedAnonymizer(
        inner, AnonymizationResultCache(), ("English",), cast("threading.RLock", lock)
    )
    answers: list[tuple[str, dict[str, str]]] = []
    first = threading.Thread(target=lambda: answers.append(anon.anonymize("text")))
    first.start()
    assert entered.wait(5), "the model was never entered"
    second = threading.Thread(target=lambda: answers.append(anon.anonymize("text")))
    second.start()
    assert lock.waited.wait(5), "the second caller did not have to wait for the lock"
    release.set()
    first.join(5)
    second.join(5)

    assert calls == ["text"]
    assert answers == [("hidden", {}), ("hidden", {})]


def test_warm_up_builds_the_anonymizer_with_the_settings_it_was_given() -> None:
    """
    Given  a service warmed up for a language with an anonymizer config of its own
    When   the same text is anonymized with that config
    Then   the model was loaded once, with that language and config, and the text came from it
    """
    names = FakeNameModels()
    svc = _service_over(names)
    config = AnonymizerConfig(patterns=(("ID", r"\d+"),))

    svc.warm_up_anonymizer("English", config)
    svc.anonymize_text("text", "English", config)

    assert names.loads == [("English", config)]
    assert cast("FakeNameHider", names.hider).texts == ["text"]


def test_a_run_asks_for_the_model_of_its_own_language_and_settings(tmp_path: Path) -> None:
    """
    Given  a config whose anonymizer a run asks the service for
    When   the anonymizer is built
    Then   the name models are asked for that document's language and the resolved settings
    """
    names = FakeNameModels()

    _service_over(names).anonymizer_for(make_config(tmp_path, language="German"))

    [(language, anon_config)] = names.loads
    assert language == "German"
    assert isinstance(anon_config, AnonymizerConfig)


def test_a_missing_add_on_is_reported_with_what_went_wrong(tmp_path: Path) -> None:
    """
    Given  an add-on that cannot be loaded
    When   a run asks for the anonymizer of its config
    Then   the error carries the reason, so the sentence about it can name it
    """
    svc = _service_over(FakeNameModels(error=ImportError("no spacy")))

    with pytest.raises(ProviderNotAvailableError) as raised:
        svc.anonymizer_for(make_config(tmp_path))

    assert raised.value.args[0] == personal_info_setup_failed(detail("no spacy"))


def test_the_anonymizer_a_run_gets_shares_the_services_lock(tmp_path: Path) -> None:
    """
    Given  a service whose anonymizer, handed to a run, is inside the model with one text
    When   another caller asks the service to load a model while that text is being hidden
    Then   it waits until the text is done, so a run and an export never enter spaCy at once
    """
    entered, release = threading.Event(), threading.Event()
    loaded_while_inside: list[bool] = []
    inside = threading.Event()

    class _HeldHider(FakeNameHider):
        def anonymize(self, text: str) -> tuple[str, dict[str, str]]:
            inside.set()
            entered.set()
            release.wait(5)  # the model stays inside until the test has seen who waits
            inside.clear()
            return super().anonymize(text)

    class _Names(FakeNameModels):
        def anonymizer(self, language: str, config: AnonymizerConfig | None = None) -> NameHider:
            loaded_while_inside.append(inside.is_set())
            return super().anonymizer(language, config)

    svc = _service_over(_Names(hider=_HeldHider()))
    built, _notice = svc.anonymizer_for(make_config(tmp_path))
    hiding = threading.Thread(target=built.anonymize, args=("text",))
    hiding.start()
    assert entered.wait(5), "the model was never entered"
    loading = threading.Thread(target=svc.warm_up_anonymizer, args=("French",))
    loading.start()
    try:
        loading.join(0.5)
        assert loading.is_alive(), "a model was loaded while a text was being hidden"
    finally:
        release.set()
        hiding.join(5)
        loading.join(5)

    assert loaded_while_inside == [False, False]


def test_hide_this_puts_the_text_on_the_hidden_list() -> None:
    """
    Given  a config that keeps a name as written
    When   the teacher hides it from now on
    Then   it is on the hide list and no longer on the keep list
    """
    hidden = _service().with_hiding(AnonymizerConfig(keep=("Anna",)), "Anna", hide=True)

    assert hidden.hide == ("Anna",)
    assert hidden.keep == ()


def test_dont_hide_this_leaves_the_text_as_written() -> None:
    """
    Given  a config that hides a word
    When   the teacher keeps it as written instead
    Then   it is on the keep list and no longer on the hide list
    """
    kept = _service().with_hiding(AnonymizerConfig(hide=("Montag",)), "Montag", hide=False)

    assert kept.keep == ("Montag",)
    assert kept.hide == ()


def test_a_notice_is_logged_once_and_a_different_one_on_its_own(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """
    Given  a service whose system model and document models are all missing
    When   the settings are resolved twice for one document language, then for another
    Then   the first language is logged once and the second one adds its own line
    """
    svc = _service_over(FakeNameModels(), "English")
    config = AnonymizerConfig(secondary_model="auto:system")

    with caplog.at_level(logging.WARNING):
        svc.resolve_anonymizer_config("German", config)
        svc.resolve_anonymizer_config("German", config)
        once = len(caplog.records)
        svc.resolve_anonymizer_config("French", config)

    assert (once, len(caplog.records)) == (1, 2)


def test_the_warning_names_the_model_that_was_left_out(caplog: pytest.LogCaptureFixture) -> None:
    """
    Given  a German document whose automatic English model is not downloaded
    When   the settings are resolved
    Then   the one line says so, worded by the detail the run would show a teacher
    """
    svc = _service_over(FakeNameModels(), "English")

    with caplog.at_level(logging.WARNING):
        resolved = svc.resolve_anonymizer_config(
            "German", AnonymizerConfig(secondary_model="auto:system")
        )

    notice = AnonymizerNotice(
        AnonymizerNoticeKind.MODEL_MISSING,
        document_language="German",
        system_language="English",
        missing_model="en_core_web_sm",
        primary_model="de_core_news_sm",
    )
    assert resolved.secondary_model is None
    assert [record.getMessage() for record in caplog.records] == [
        f"Name detection model not used as asked: {notice}"
    ]


def test_without_spacy_nothing_can_be_hidden(monkeypatch) -> None:
    """
    Given  a computer without spaCy and a downloaded model
    When   the service is asked whether names can be hidden
    Then   it says no, because no model can run without the add-on
    """
    svc = _service_over(FakeNameModels(installed=["en_core_web_sm"]))
    monkeypatch.setattr("teachers_teammate.application.anonymization.find_spec", lambda _name: None)

    assert not svc.anonymizer_available("English")


def test_the_system_language_names_the_model_of_its_own() -> None:
    """
    Given  a computer set to German, and one whose language is not known
    When   the model of the system language is asked for
    Then   the German model is named, and nothing at all for the unknown language
    """
    assert _service(lambda: "German").system_spacy_model() == "de_core_news_sm"
    assert _service().system_spacy_model() is None


def test_the_extra_models_leave_out_the_documents_own() -> None:
    """
    Given  a service asked for the models that can be the extra one next to German
    When   the list comes back
    Then   it holds the other languages' models and the multilingual one, not the German model
    """
    models = _service().extra_name_models("German")

    assert "de_core_news_sm" not in models
    assert {"en_core_web_sm", "xx_ent_wiki_sm"} <= set(models)
