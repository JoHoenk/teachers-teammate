"""The LLM providers: what each one is, what it needs, and the models it offers.

One place answers "which providers are there, has this one its package and its key, which
models does it offer, and where does it process the text".  The model lists are cached here,
per provider and address, so the pickers of the whole process see one answer.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import importlib
import importlib.util
import threading
import time

from ..domain.data_location import StageLocation
from ..domain.model_listing import ModelListing
from ..domain.ollama_address import ServerLocator
from ..domain.ollama_snapshot import SNAPSHOT_TTL_S
from ..domain.providers import (
    PROVIDERS,
    ProviderInfo,
    default_model,
    display_name_of,
    is_self_hosted,
    provider_info,
)
from ..messages import detail
from .data_flow import data_region_of, llm_location, text_goes_online
from .ollama_server import OllamaServerService
from .ports import Credentials, ProviderPlugins


def importable(module: str) -> bool:
    """Return whether *module* can be imported (its package is installed).

    The import caches are refreshed first: a package installed while the app runs (Add-ons) is
    otherwise reported missing until the next start.
    """
    importlib.invalidate_caches()
    return importlib.util.find_spec(module) is not None


class ProviderService:
    """Answers what each LLM provider is, needs and offers, and caches the model lists."""

    _MODEL_CACHE_TTL_S: float = 300.0
    """How long an online service's list is used; Ollama's lives as long as its snapshot."""

    def __init__(
        self,
        *,
        ollama: OllamaServerService,
        credentials: Credentials,
        online: ProviderPlugins,
        locate: ServerLocator,
        importable_module: Callable[[str], bool] | None = None,
    ) -> None:
        # The servers' own service, not the port: a provider's models are the answer it holds,
        # and a pull or a restart has to change what the pickers list.
        self._ollama = ollama
        self._locate = locate
        self._credentials = credentials
        self._online = online
        self._importable = importable_module or importable
        # The lists are read from a background thread and written from the window's; one lock
        # covers the dict.
        self._cache_lock = threading.RLock()
        self._model_cache: dict[str, tuple[float, ModelListing]] = {}

    # ── the providers ─────────────────────────────────────────────────────────

    def list_providers(self) -> list[str]:
        """Return the available LLM providers: the domain's table, sorted."""
        return sorted(PROVIDERS)

    def get_provider_info(self, provider: str) -> ProviderInfo | None:
        """Return what *provider* declares, or ``None`` when the name is no provider."""
        return provider_info(provider)

    def display_name(self, provider: str) -> str:
        """Return the name a teacher reads for *provider* (its id when it declares none)."""
        return display_name_of(provider, self.get_provider_info(provider))

    def env_key(self, provider: str) -> str:
        """Return the environment variable *provider* reads its key from (``""`` = none)."""
        info = self.get_provider_info(provider)
        return info.env_key if info is not None else ""

    def provider_needs_key(self, provider: str) -> bool:
        """Return whether *provider* cannot answer without an API key."""
        info = self.get_provider_info(provider)
        return info is not None and info.needs_api_key

    def key_page(self, env_key: str) -> str:
        """Return the page where a key for *env_key* is created (``""`` when nobody says)."""
        for provider in self.list_providers():
            if self.env_key(provider) == env_key:
                info = self.get_provider_info(provider)
                if info is not None and info.key_url:
                    return info.key_url
        return ""

    def package_services(self, pip: str) -> list[str]:
        """Return the names of the services that need the package *pip* (Mistral and EU share one)."""
        return [
            self.display_name(provider)
            for provider in self.list_providers()
            if (info := self.get_provider_info(provider)) is not None
            and info.package is not None
            and info.package.pip == pip
        ]

    def provider_key_missing(self, provider: str) -> bool:
        """Return whether *provider* needs an API key the app has none of.

        Without it the service cannot be asked for its models, so the GUI says "no key"
        instead of starting a request that is certain to fail.
        """
        return self.provider_needs_key(provider) and not self._credentials.key_for(provider)

    def default_model(self, provider: str) -> str:
        """Return the model a run uses for *provider* when the teacher names none."""
        return default_model(provider)

    def effective_model(self, provider: str, model: str) -> str:
        """Return the model a run uses: an empty *model* means the provider's default."""
        return model.strip() or self.default_model(provider)

    def get_provider_data_region(self, provider: str) -> str:
        """Return where *provider* processes the data: ``"eu"``, ``"non_eu"`` or ``"unknown"``."""
        return data_region_of(self.get_provider_info(provider)).value

    def describe_llm_location(self, provider: str, model: str, ollama_url: str) -> StageLocation:
        """Return where proofreading / content review with *provider* and *model* runs."""
        return llm_location(provider, model, ollama_url, self.get_provider_info, self._locate)

    def sends_text_online(self, settings: Mapping[str, object]) -> bool:
        """Return whether a run with *settings* sends text to an online service.

        Only the steps that run count (proofreading on, and the content review on top of it),
        each with the model it really uses; the same steps and the same classification as the
        data-flow box (:meth:`~teachers_teammate.application.data_flow.describe_data_flow`),
        but from settings, so a page can ask before anything is saved.
        """
        return text_goes_online(settings, self.describe_llm_location, self.effective_model)

    def list_provider_packages(self) -> dict[str, tuple[str, str]]:
        """Return ``{provider: (importable module, pip name)}`` for every provider package.

        Providers that share one package (Mistral global and EU) appear once, under the
        first of them, so an install list does not offer the same package twice.
        """
        packages: dict[str, tuple[str, str]] = {}
        seen: set[str] = set()
        for provider in self.list_providers():
            info = self.get_provider_info(provider)
            if info is None or info.package is None or info.package.pip in seen:
                continue
            seen.add(info.package.pip)
            packages[provider] = (info.package.module, info.package.pip)
        return packages

    def missing_provider_package(self, provider: str) -> str | None:
        """Return the pip name of the package *provider* needs but is not installed, else ``None``."""
        info = self.get_provider_info(provider)
        if info is None or info.package is None:
            return None
        if self._importable(info.package.module):
            return None
        return info.package.pip

    # ── the model lists ───────────────────────────────────────────────────────

    # *base_url* below is the address of the teacher's Ollama server.  Only a self-hosted
    # provider's list depends on it; an online provider's is one list, whatever is passed, so a
    # caller hands over the address it has and never decides which provider needs it.

    def list_provider_models(self, provider: str, *, base_url: str = "") -> list[str]:
        """Return available models for a provider (result is TTL-cached per instance)."""
        return self.list_provider_models_checked(provider, base_url=base_url).models

    def list_provider_models_checked(self, provider: str, *, base_url: str = "") -> ModelListing:
        """Return the models of a provider and whether the list is live (TTL-cached).

        Only a live or by-design built-in answer is remembered; a failed one (no key, key
        refused, no connection) is asked again next time, so a key entered a moment later
        is noticed.  A self-hosted provider is not cached here: the service that owns the server
        keeps its answer, and a server that cannot be asked says why instead of showing an empty
        list.
        """
        if is_self_hosted(provider):
            answer = self._ollama.snapshot(base_url)
            if answer.unreachable:
                return ModelListing([], "failed", detail(answer.reason))
            return ModelListing(answer.tags)
        cached = self.get_cached_listing(provider, base_url=base_url)
        if cached is not None:
            return cached
        listing = self._online.models(provider, api_key=self._credentials.key_for(provider) or "")
        self.remember_listing(provider, listing)
        return listing

    def remember_listing(self, provider: str, listing: ModelListing) -> None:
        """Cache the online *provider*'s *listing* when it is :attr:`ModelListing.cacheable`.

        An empty list means "unreachable" (or nothing downloaded yet): never cache it, or a
        server that was started a moment later would keep being reported as down.
        """
        if listing.cacheable:
            with self._cache_lock:
                self._model_cache[provider] = (
                    time.monotonic(),
                    listing,
                )

    def get_cached_listing(self, provider: str, *, base_url: str = "") -> ModelListing | None:
        """Return the cached listing for *provider* if still within TTL, else ``None``."""
        if is_self_hosted(provider):
            # Within the server's own lifetime, and only an answer that lists models, as for
            # an online list (``ModelListing.cacheable``).
            answer = self._ollama.cached_snapshot(base_url, max_age=SNAPSHOT_TTL_S)
            return None if answer is None or not answer.models else ModelListing(answer.tags)
        with self._cache_lock:
            entry = self._model_cache.get(provider)
        if entry and (time.monotonic() - entry[0]) < self._MODEL_CACHE_TTL_S:
            return entry[1]
        return None

    def get_cached_models(self, provider: str, *, base_url: str = "") -> list[str] | None:
        """Return cached model list for *provider* if still within TTL, else ``None``."""
        listing = self.get_cached_listing(provider, base_url=base_url)
        return listing.models if listing is not None else None

    def invalidate_model_cache(self, provider: str, base_url: str = "") -> None:
        """Evict the cached model list for *provider* (forces re-fetch on next call).

        For a self-hosted provider this forgets what the server answered: the service that owns
        the server fetches it again when it is asked.
        """
        if is_self_hosted(provider):
            self._ollama.forget(base_url)
            return
        with self._cache_lock:
            self._model_cache.pop(provider, None)
