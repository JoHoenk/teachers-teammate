"""The models a comparison can ask about one text, and what this computer makes of each.

:meth:`ComparisonCandidates.candidates` reads the model lists, the ratings and the measured times
the app already holds, so the window can show them at once on the GUI thread.  The lists expire,
so :meth:`ComparisonCandidates.refresh` asks for them again, off that thread, whenever the window
opens on a document.  A model counts as done when it answered the text already: a stored answer of
its settings, or the document's own proofreading.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import dataclasses
from typing import Protocol

from ..config import Config
from ..domain.data_location import StageLocation
from ..domain.hardware_profile import HardwareDetection, HardwareProfileSetting
from ..domain.model_catalog import ModelCategory, ModelUses
from ..domain.model_fit import ModelRating, Suitability, suitability_rank
from ..domain.performance_estimate import TimeRange
from ..domain.providers import OLLAMA_PROVIDER, is_self_hosted
from .model_comparison import Candidate, CompareSource
from .ports import CompareResults

__all__ = ["ComparisonCandidates"]


class ModelAdvice(Protocol):
    """What this computer makes of a model: the profile it is rated against, and the rating.

    ``ModelRecommendationService`` implements it.  A comparison reads the ratings it already
    worked out on the GUI thread, and classifies the models it lists only off that thread.
    """

    def cached_hardware_profile(
        self, setting: HardwareProfileSetting, ollama_url: str
    ) -> HardwareDetection | None:
        """Resolve *setting* without probing this computer, or ``None`` while it is unknown."""
        ...

    def classify_ollama_models(
        self, tags: Sequence[str], ollama_url: str, *, cached_only: bool = False
    ) -> dict[str, ModelUses | None]:
        """Return what each Ollama model tag may be used for, ``None`` when it is unknown."""
        ...

    def rate_for(
        self,
        tags: Sequence[str],
        task: ModelCategory,
        detection: HardwareDetection | None,
        setting: HardwareProfileSetting,
        ollama_url: str,
        *,
        cached_only: bool = False,
    ) -> list[ModelRating]:
        """Return a :class:`~teachers_teammate.domain.model_fit.ModelRating` per tag."""
        ...


class PageTimes(Protocol):
    """What this computer measured on a server: the seconds a page takes with a model.

    ``SpeedEstimateService`` implements it.  A comparison asks it for the models it lists, so a
    row says how long a text will take before the teacher starts it.
    """

    def page_times(
        self,
        tags: Sequence[str],
        category: ModelCategory,
        ollama_url: str,
        *,
        hardware: HardwareDetection | None = None,
        words: int = ...,
    ) -> dict[str, TimeRange]:
        """Return the measured seconds of *words* words of *tags*, keyed by tag.

        A model that was never measured is left out.
        """
        ...


class ProviderFacts(Protocol):
    """What a comparison needs to know about one provider, beside the models it offers.

    ``ProviderService`` implements it.
    """

    def list_providers(self) -> list[str]:
        """Return the available LLM providers."""
        ...

    def provider_key_missing(self, provider: str) -> bool:
        """Return whether *provider* needs an API key the app has none of."""
        ...

    def missing_provider_package(self, provider: str) -> str | None:
        """Return the package *provider* needs but the app cannot import, else ``None``."""
        ...


class ProviderCatalogue(Protocol):
    """The models to choose from.

    ``ProviderModels`` implements it.  ``get_cached_models`` is the list the app already holds,
    which a window reads; ``list_provider_models`` may ask the provider, off the GUI thread.
    """

    def list_provider_models(self, provider: str, *, base_url: str = "") -> list[str]:
        """Return the models of *provider*, asking for them when the held list has expired."""
        ...

    def get_cached_models(self, provider: str, *, base_url: str = "") -> list[str] | None:
        """Return the model list of *provider* the app holds, or ``None`` when it holds none."""
        ...


class ComparisonCandidates:
    """The installed and the online writing models, the best fitting first."""

    def __init__(
        self,
        *,
        store: CompareResults,
        key_of: Callable[[Config], str],
        advice: ModelAdvice,
        providers: ProviderFacts,
        models: ProviderCatalogue,
        speeds: PageTimes,
        describe_location: Callable[[str, str, str], StageLocation],
    ) -> None:
        self._store = store
        self._key = key_of
        self._advice = advice
        self._providers = providers
        self._models = models
        self._speeds = speeds
        self._describe_location = describe_location

    def candidates(self, config: Config, source: CompareSource) -> tuple[Candidate, ...]:
        """Return the models that can answer about *source*, the best fitting first."""
        found = [*self._local(config, source), *self._online(config, source)]
        return tuple(
            sorted(found, key=lambda item: (suitability_rank(item.suitability), item.model))
        )

    def refresh(self, config: Config) -> None:
        """Ask again for the model lists :meth:`candidates` reads, where they have expired.

        Contacts the Ollama server of *config*, which also says what each of its models can do,
        and the online providers whose key and package are there; a list that is still fresh
        costs no request.  Never call it on the GUI thread.
        """
        url = config.ollama_url
        installed = self._models.list_provider_models(OLLAMA_PROVIDER, base_url=url)
        if installed:
            self._advice.classify_ollama_models(installed, url)
        for provider in self._online_providers():
            self._models.list_provider_models(provider)

    def _local(self, config: Config, source: CompareSource) -> list[Candidate]:
        """Return the installed Ollama models that can write, with their ratings and times."""
        url = config.ollama_url
        installed = list(self._models.get_cached_models(OLLAMA_PROVIDER, base_url=url) or ())
        if not installed:
            return []
        detection = self._advice.cached_hardware_profile(config.hardware_profile, url)
        ratings = self._advice.rate_for(
            installed, "general", detection, config.hardware_profile, url, cached_only=True
        )
        # A model the app never classified may still write; hiding it would hide a model the
        # teacher downloaded for this.  Only a model it knows reads alone is left out.
        writing = [rating for rating in ratings if rating.suitability is not Suitability.WRONG_KIND]
        times = self._speeds.page_times(
            [rating.tag for rating in writing],
            "general",
            url,
            hardware=detection,
            words=source.words,
        )
        return [
            dataclasses.replace(
                self._candidate(config, source, OLLAMA_PROVIDER, rating.tag),
                suitability=rating.suitability,
                very_slow=rating.very_slow,
                estimated=times.get(rating.tag),
            )
            for rating in writing
        ]

    def _online(self, config: Config, source: CompareSource) -> list[Candidate]:
        """Return the online models the app can ask: its key is there and its list is held."""
        return [
            self._candidate(config, source, provider, model)
            for provider in self._online_providers()
            for model in self._models.get_cached_models(provider) or ()
        ]

    def _online_providers(self) -> list[str]:
        """Return the online providers the app can ask: their key and their package are there."""
        return [
            provider
            for provider in self._providers.list_providers()
            if not is_self_hosted(provider)
            and not self._providers.provider_key_missing(provider)
            and not self._providers.missing_provider_package(provider)
        ]

    def _candidate(
        self,
        config: Config,
        source: CompareSource,
        provider: str,
        model: str,
    ) -> Candidate:
        """Return *model* of *provider* as an unrated row: its key, where it answers, if it is done.

        A service elsewhere stays unrated: it has no memory of this computer to fit.
        """
        key = self._key(
            dataclasses.replace(
                config,
                proofreading=dataclasses.replace(
                    config.proofreading, provider=provider, model=model
                ),
            )
        )
        own = source.own(key)
        return Candidate(
            provider=provider,
            model=model,
            key=key,
            location=self._describe_location(provider, model, config.ollama_url),
            suitability=Suitability.UNKNOWN,
            done=own or self._store.load(source.text_sha, key) is not None,
            own=own,
        )
