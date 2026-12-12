"""The models a provider offers, and the lists kept for the whole process.

A picker asks which models it may offer; this is where the answer is cached, per provider and
address, so every window of the process sees one list.  What a provider *is* — its name, its key,
its package — is :class:`~teachers_teammate.application.ai_resources._providers.ProviderService`.
"""

from __future__ import annotations

from concurrent.futures import Future
import threading
import time

from ...domain.model_listing import KeyCheck, ModelListing
from ...domain.ollama_snapshot import SNAPSHOT_TTL_S
from ...domain.providers import is_self_hosted
from ..ports import Credentials, ProviderPlugins
from ._servers import OllamaServerService


class ProviderModels:
    """The models each provider offers, and the list kept for an online one."""

    _MODEL_CACHE_TTL_S: float = 300.0
    """How long an online service's list is used; Ollama's lives as long as its snapshot."""

    def __init__(
        self,
        *,
        ollama: OllamaServerService,
        credentials: Credentials,
        online: ProviderPlugins,
    ) -> None:
        # The servers' own service, not the port: a provider's models are the answer it holds,
        # and a pull or a restart has to change what the pickers list.
        self._ollama = ollama
        self._credentials = credentials
        self._online = online
        # The lists are read from a background thread and written from the window's; one lock
        # covers the dict.
        self._cache_lock = threading.RLock()
        self._model_cache: dict[str, tuple[float, ModelListing]] = {}
        #: The requests under way, by provider and key.
        self._asking: dict[tuple[str, str], Future[ModelListing]] = {}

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
            if answer.unreachable is not None:
                return ModelListing([], "failed", answer.unreachable)
            return ModelListing(answer.tags)
        cached = self.get_cached_listing(provider, base_url=base_url)
        if cached is not None:
            return cached
        return self._ask(provider)

    def check_key(self, provider: str) -> KeyCheck:
        """Ask the online *provider* for its models with the key the app holds, and say what that
        says about the key.

        Never answered from the cache: a list fetched with the key before must not vouch for this
        one.
        """
        return KeyCheck.of(self._ask(provider))

    def _ask(self, provider: str) -> ModelListing:
        """Ask the online *provider* with the key the app holds.

        Callers that ask with the same key at the same time share one request.  The answer is
        remembered only while the app still holds that key.
        """
        key = self._credentials.key_for(provider) or ""
        with self._cache_lock:
            under_way = self._asking.get((provider, key))
            if under_way is None:
                answer: Future[ModelListing] = Future()
                self._asking[(provider, key)] = answer
        if under_way is not None:
            return under_way.result()
        try:
            listing = self._online.models(provider, api_key=key)
            with self._cache_lock:
                if (self._credentials.key_for(provider) or "") == key:
                    self.remember_listing(provider, listing)
        except BaseException as exc:
            answer.set_exception(exc)
            raise
        else:
            answer.set_result(listing)
            return listing
        finally:
            with self._cache_lock:
                del self._asking[(provider, key)]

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
