"""Personal-info removal: the anonymizer, its settings, and the caches behind them.

One instance per process.  A run, a privacy preview and a text export share the anonymizer
cache, the cache of anonymized texts and the list of installed models, so the same text costs
one spaCy pass per session and a download is seen by every window.

The settings are resolved into the models an anonymizer loads here and nowhere else: a run, a
comparison and an export ask :meth:`AnonymizationService.anonymizer_for` and are told what was
left out.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
import hashlib
from importlib.util import find_spec
import logging
from pathlib import Path
import threading

from ..config import Config
from ..domain.anonymization import (
    AnonymizationMap,
    AnonymizerConfig,
    AnonymizerNotice,
    config_hiding,
    config_keeping,
    resolve_anonymizer_config,
)
from ..domain.name_models import FALLBACK_SPACY_MODEL, SPACY_MODELS, spacy_model_for
from ..exceptions import ProviderNotAvailableError
from ..messages import message_of, personal_info_setup_failed
from .ports import NameHider, NameModels

_logger = logging.getLogger(__name__)

#: Identifies one cached result: language and settings of the anonymizer, then the text hash.
CacheKey = tuple[object, ...]

#: How many anonymized texts one cache keeps before the oldest one is dropped.
DEFAULT_CACHE_CAPACITY = 256


class AnonymizationResultCache:
    """Remembers anonymized texts so spaCy runs once per text and settings.

    Kept in memory only, and it is only a speed-up: it is not where a result's sent text
    lives.  The text a proofreading was really made from (and its placeholder map) is stored
    with that result (``DocumentState``, see ``SentRecord``), so a lost entry here costs one
    more spaCy pass, never a different answer.  Every access takes the cache's own lock: a run, a preview
    and a dialog share one cache, and a lookup (which reorders the entries) must not meet an
    eviction half-way.  The spaCy pass itself is serialized separately by the callers.
    """

    def __init__(self, capacity: int = DEFAULT_CACHE_CAPACITY) -> None:
        self._capacity = max(1, capacity)
        self._guard = threading.Lock()
        self._entries: OrderedDict[CacheKey, tuple[str, AnonymizationMap]] = OrderedDict()

    def get(self, key: CacheKey) -> tuple[str, AnonymizationMap] | None:
        """Return the cached ``(text, mapping)`` of *key*, or ``None`` when it is not cached."""
        with self._guard:
            value = self._entries.get(key)
            if value is None:
                return None
            self._entries.move_to_end(key)
            return value

    def put(self, key: CacheKey, value: tuple[str, AnonymizationMap]) -> None:
        """Store *value* under *key*, dropping the least recently used entry when full."""
        with self._guard:
            self._entries[key] = value
            self._entries.move_to_end(key)
            while len(self._entries) > self._capacity:
                self._entries.popitem(last=False)

    def clear(self) -> None:
        """Forget every cached text."""
        with self._guard:
            self._entries.clear()

    def __len__(self) -> int:
        with self._guard:
            return len(self._entries)


class CachedAnonymizer(NameHider):
    """:class:`NameHider` that answers from :class:`AnonymizationResultCache` first.

    The key combines the language and settings the wrapped anonymizer was built for with the
    hash of the text, so the same text is analysed once per session — no matter whether a run,
    a preview or an export asks for it.  ``restore`` is passed straight through: it does not
    depend on the text.

    Args:
        inner: The anonymizer that actually runs spaCy.
        cache: The shared result cache.
        key_prefix: Language and resolved settings, identifying *inner*.
        lock: Optional lock held while the wrapped anonymizer runs.
    """

    def __init__(
        self,
        inner: NameHider,
        cache: AnonymizationResultCache,
        key_prefix: tuple[object, ...],
        lock: threading.RLock | None = None,
    ) -> None:
        self._inner = inner
        self._cache = cache
        self._key_prefix = key_prefix
        self._lock = lock

    def anonymize(self, text: str) -> tuple[str, AnonymizationMap]:
        """Return ``(anonymized_text, mapping)``, from the cache when the text was seen."""
        key = (*self._key_prefix, hashlib.sha256(text.encode("utf-8")).hexdigest())
        result = self._cache.get(key)
        if result is not None:
            return result[0], dict(result[1])
        if self._lock is None:
            return self._store(key, self._inner.anonymize(text))
        with self._lock:
            # Another caller may have filled the entry while this one waited for the lock.
            result = self._cache.get(key)
            if result is None:
                result = self._store(key, self._inner.anonymize(text))
        return result[0], dict(result[1])

    def _store(
        self, key: CacheKey, result: tuple[str, AnonymizationMap]
    ) -> tuple[str, AnonymizationMap]:
        """Cache *result* under *key* and return it."""
        self._cache.put(key, result)
        return result

    def restore(self, text: str, mapping: AnonymizationMap) -> str:
        """Put the placeholders of *text* back; delegated, results are not cached."""
        return self._inner.restore(text, mapping)


class AnonymizationService:
    """What personal-info removal loads and the caches it answers from."""

    def __init__(self, *, names: NameModels, system_language: Callable[[], str | None]) -> None:
        # The spaCy models name detection loads: which are installed, loading one, installing one.
        self._names = names
        # The language this computer is set to, for the "auto:system" model of the settings.
        self._system_language = system_language
        self._anonymizer_cache: dict[tuple, NameHider] = {}
        # Anonymized texts of this session, so a run, a preview and an export analyse the same
        # text once.  In memory only: nothing that was hidden is written to disk.
        self._anonymization_cache = AnonymizationResultCache()
        # A spaCy pipeline is not safe to share between threads (a privacy preview and a
        # background text export may run at once), so building and running are serialized.
        self._anonymizer_lock = threading.RLock()
        # Listing the installed spaCy models imports spaCy; the answer only changes when the
        # user downloads one, so it is remembered until forget_installed_models().
        self._installed_models: list[str] | None = None
        # Warnings already shown: resolving the settings happens on every preview.
        self._warned: set[str] = set()

    # ── The anonymizer ────────────────────────────────────────────────────

    def warm_up_anonymizer(self, language: str, config: AnonymizerConfig | None = None) -> None:
        """Load (and cache) the anonymizer for *language* so a missing model shows up early.

        Raises:
            ImportError: spacy is not installed.
            OSError: a required spacy language model is not downloaded.
        """
        with self._anonymizer_lock:
            self._anonymizer(language, config)

    def anonymizer_for(self, config: Config) -> tuple[NameHider, AnonymizerNotice | None]:
        """Return the anonymizer of *config*'s language and settings, and what was left out.

        The one place a run, a comparison and a text export resolve their settings into the
        models an anonymizer loads; the notice says when a secondary model could not be used,
        and worded it is the presentation's.  The installed models are asked anew, so one
        installed outside the app since the last look is used.

        Raises:
            ProviderNotAvailableError: spacy or one of its language models is missing; a run,
                a comparison and an export meet the same error, worded the same.
        """
        language = config.language
        try:
            with self._anonymizer_lock:
                self.reread_installed_models()
                anon_config, notice = self._resolved(language, config.anonymizer_config)
                inner = self._cached_inner(language, anon_config)
        except (ImportError, OSError) as exc:
            # A missing add-on or model: the teacher can install it, so the message says which.
            raise ProviderNotAvailableError(personal_info_setup_failed(message_of(exc))) from exc
        return self._wrapped(inner, language, anon_config), notice

    def _anonymizer(
        self, language: str, config: AnonymizerConfig | None
    ) -> tuple[NameHider, AnonymizerConfig]:
        """Return the cached anonymizer and its resolved settings; callers hold the lock."""
        anon_config = self.resolve_anonymizer_config(language, config)
        return self._cached_inner(language, anon_config), anon_config

    def _cached_inner(self, language: str, anon_config: AnonymizerConfig) -> NameHider:
        """Return the anonymizer of *language* and resolved *anon_config*, loading it once."""
        cache_key = (language, anon_config)
        cached = self._anonymizer_cache.get(cache_key)
        if cached is None:
            cached = self._names.anonymizer(language, anon_config)
            self._anonymizer_cache[cache_key] = cached
        return cached

    def _wrapped(self, inner: NameHider, language: str, anon_config: AnonymizerConfig) -> NameHider:
        """Return *inner* behind this service's result cache."""
        return CachedAnonymizer(
            inner,
            self._anonymization_cache,
            (language, anon_config),
            self._anonymizer_lock,
        )

    def anonymize_text(
        self,
        text: str,
        language: str,
        config: AnonymizerConfig | None = None,
    ) -> tuple[str, dict[str, str]]:
        """Anonymize *text* using NER + configured regex patterns.

        What the privacy preview, the Copy menu and a saved text export all use, so they can
        never hide different things in the same document.

        Args:
            text: The text to anonymize.
            language: Document language — selects the primary spaCy model.
            config: :class:`AnonymizerConfig` controlling the optional secondary
                NER model and regex patterns.  ``None`` uses the default config.

        Raises:
            ImportError: spacy is not installed.
            OSError: a required spaCy language model is not downloaded.
        """
        with self._anonymizer_lock:
            inner, anon_config = self._anonymizer(language, config)
            return self._wrapped(inner, language, anon_config).anonymize(text)

    def with_hiding(
        self, config: AnonymizerConfig, literal: str, *, hide: bool
    ) -> AnonymizerConfig:
        """Return *config* with *literal* hidden from now on, or with *literal* left as written.

        *Hide this* and *Don't hide this* of the Check tab change no text and no plan: they
        write one rule of the anonymizer's settings, so the next send obeys them.
        """
        return config_hiding(config, literal) if hide else config_keeping(config, literal)

    def clear_anonymizer_cache(self) -> None:
        """Evict the cached anonymizers and with them every anonymized text."""
        with self._anonymizer_lock:
            self._anonymizer_cache.clear()
            self._anonymization_cache.clear()
        self.forget_installed_models()

    def forget_results(self) -> None:
        """Drop every anonymized text this session holds; the loaded anonymizers stay.

        What *Delete stored results* clears: a hidden text is the student's own words, worked out
        again in one spaCy pass.  An anonymizer is a loaded model, no document's content, and
        loading it again costs seconds, so only the results go.
        """
        with self._anonymizer_lock:
            self._anonymization_cache.clear()

    # ── The spaCy models ──────────────────────────────────────────────────

    def spacy_model_for_language(self, language: str) -> str:
        """Return the spaCy model name for *language*, falling back to the multilingual model."""
        return spacy_model_for(language)

    def list_installed_spacy_models(self) -> list[str]:
        """Return sorted names of installed spaCy model packages, or ``[]`` if spaCy is absent."""
        return self._names.installed()

    def _remembered_installed_models(self) -> list[str]:
        """Return the installed spaCy models, asking spaCy only once until it is forgotten."""
        if self._installed_models is None:
            self._installed_models = self.list_installed_spacy_models()
        return list(self._installed_models)

    def _warn_once(self, notice: AnonymizerNotice) -> None:
        """Log *notice* unless the same settings were reported before.

        One diagnostic line, said once: the sentence a teacher reads for it is worded in
        ``texts/addons.py`` by the run, which has a reporter.
        """
        key = repr(notice)
        if key not in self._warned:
            self._warned.add(key)
            _logger.warning("Extra detection model not used: %s", notice)

    def anonymizer_available(self, language: str, config: AnonymizerConfig | None = None) -> bool:
        """Return whether personal information can be hidden for *language* right now.

        The models are resolved the way a run resolves them, so a chosen primary model counts:
        the answer is "yes" exactly when a run would find every model it loads.  Cheap enough
        for the GUI to ask whenever it builds a panel: spaCy must be importable and the models
        downloaded.  The GUI uses this to disable "Hide personal information in texts" instead
        of failing when it is used.
        """
        if find_spec("spacy") is None:
            return False
        installed = self._remembered_installed_models()
        return all(model in installed for model in self.anonymizer_models(language, config))

    def extra_name_models(self, language: str) -> list[str]:
        """Return the spaCy models that can be the extra language next to *language*'s own.

        The model of the document language itself is left out: a second pass with it would only
        repeat the first.
        """
        own = spacy_model_for(language)
        models = dict.fromkeys([*SPACY_MODELS.values(), FALLBACK_SPACY_MODEL])
        return [model for model in models if model != own]

    def system_spacy_model(self) -> str | None:
        """Return the spaCy model for the language this computer is set to, if it is known."""
        language = self._system_language()
        return spacy_model_for(language) if language else None

    def resolve_anonymizer_config(
        self, language: str, config: AnonymizerConfig | None = None
    ) -> AnonymizerConfig:
        """Return *config* with the spaCy models that will actually be loaded.

        ``"auto:system"`` becomes the model of the system language — unless that is the same
        model as the primary pass or the model is not downloaded (then a warning says so and
        no extra pass runs).  An explicitly chosen model is kept as it is: if it is missing,
        building the anonymizer fails as before.
        """
        resolved, notice = self._resolved(language, config)
        if notice is not None:
            self._warn_once(notice)
        return resolved

    def _resolved(
        self, language: str, config: AnonymizerConfig | None
    ) -> tuple[AnonymizerConfig, AnonymizerNotice | None]:
        """Return *config* resolved against the downloaded models, and what was left out."""
        return resolve_anonymizer_config(
            config if config is not None else AnonymizerConfig(),
            document_language=language,
            system_language=self._system_language(),
            installed_models=self._remembered_installed_models(),
        )

    def anonymizer_models(self, language: str, config: AnonymizerConfig | None = None) -> list[str]:
        """Return the spaCy models personal-info removal loads for *language* and *config*.

        Resolved the same way a run resolves them, so a chosen primary model counts and an
        automatic extra model that is not downloaded is left out.  No warning: this answers
        "would it work?", and the run itself warns when a model is missing.
        """
        resolved, _notice = self._resolved(language, config)
        models = [resolved.primary_model or spacy_model_for(language)]
        if resolved.secondary_model:
            models.append(resolved.secondary_model)
        return models

    def describe_anonymizer_models(self, config: Config) -> list[str]:
        """Return the spaCy models personal-info removal loads for *config*, or ``[]`` when off.

        Resolved the same way a run resolves them, so the status box names the models a run
        would really use.  A missing automatic model is not reported here: the box only
        says what runs, and the run itself warns.
        """
        if not config.anonymization_enabled:
            return []
        return self.anonymizer_models(config.language, config.anonymizer_config)

    def reread_installed_models(self) -> None:
        """Ask spaCy again which models are installed, without forgetting what was warned."""
        self._installed_models = None

    def forget_installed_models(self) -> None:
        """Ask spaCy again which models are installed (after a download or an install).

        Also lets a warning be printed again: what it said may have changed with the install.
        """
        self.reread_installed_models()
        self._warned.clear()

    def download_spacy_model(
        self,
        model: str,
        target: Path,
        progress_cb: Callable[[str], None],
    ) -> None:
        """Download a spaCy model into *target* using spaCy's own download mechanism."""
        self._names.install(model, target, progress_cb)
