"""Unit tests for teachers_teammate.application.providers."""

from __future__ import annotations

from collections.abc import Callable
import pytest

from .._places import locate
from teachers_teammate.application.composition import build_app_services
from teachers_teammate.application.ports import ProviderPlugins
from teachers_teammate.application.providers import ProviderService
from teachers_teammate.domain.model_listing import ModelListing
from teachers_teammate.domain.ollama_snapshot import InstalledModel, ServerSnapshot
from teachers_teammate.infrastructure.llm_factory import LlmFactoryProviders
from teachers_teammate.messages import detail, model_list_no_key

from tests.conftest import make_api_keys

from ..fakes.fake_ollama_server import FakeOllamaServer, service_over
from ..fakes.fake_secret_store import FakeSecretStore


def _as_listing(fake):
    """Wrap a fake that returns model names as the checked listing the service asks for."""
    return lambda provider, **kwargs: ModelListing(list(fake(provider, **kwargs)))


class _FakeOnline(LlmFactoryProviders):
    """The shipped providers' declarations, with scripted answers instead of asking a service."""

    def __init__(self, *, listing: Callable[..., ModelListing] | None = None) -> None:
        self._listing = listing or (lambda *_args, **_kwargs: ModelListing([], "builtin"))

    def models(self, provider: str, *, api_key: str) -> ModelListing:
        """Return the scripted listing for *provider*."""
        return self._listing(provider, api_key=api_key)


class _NoServer(FakeOllamaServer):
    """An Ollama server nothing here asks: these tests are about the providers and their keys."""

    def snapshot(self, url: str, *, timeout: float | None = None) -> ServerSnapshot:
        """Fail loudly: a test that reaches the server needs the fake below instead."""
        raise AssertionError(f"the server at {url} was asked")


def _service(online: ProviderPlugins | None = None, **kwargs) -> ProviderService:
    """Return the service over a server that is never asked and scripted online services."""
    return ProviderService(
        ollama=service_over(_NoServer()),
        credentials=make_api_keys(FakeSecretStore()),
        online=online or _FakeOnline(),
        locate=locate,
        **kwargs,
    )


def _service_with(server: FakeOllamaServer) -> ProviderService:
    """Return the service over the fake Ollama server port *server*."""
    return ProviderService(
        ollama=service_over(server),
        credentials=make_api_keys(FakeSecretStore()),
        online=_FakeOnline(),
        locate=locate,
    )


# ── the model lists ───────────────────────────────────────────────────────


def test_list_provider_models_uses_ttl_cache() -> None:
    """
    Given  a ProviderService whose list_provider_models is called once
    When   list_provider_models() is called a second time within the TTL window
    Then   the underlying infrastructure function is called only once (cache hit)
    """
    call_count = 0

    def _fake_list(provider, **_kwargs):
        nonlocal call_count
        call_count += 1
        return ["model-a", "model-b"]

    providers = _service(_FakeOnline(listing=_as_listing(_fake_list)))

    first = providers.list_provider_models("openai")
    second = providers.list_provider_models("openai")

    assert first == ["model-a", "model-b"]
    assert second == ["model-a", "model-b"]
    assert call_count == 1


def test_invalidate_model_cache_forces_refetch() -> None:
    """
    Given  a ProviderService with a cached model list for 'openai'
    When   invalidate_model_cache('openai') is called and then list_provider_models again
    Then   the underlying infrastructure function is called a second time
    """
    call_count = 0

    def _fake_list(provider, **_kwargs):
        nonlocal call_count
        call_count += 1
        return ["model-a"]

    providers = _service(_FakeOnline(listing=_as_listing(_fake_list)))

    providers.list_provider_models("openai")
    providers.invalidate_model_cache("openai")
    providers.list_provider_models("openai")

    assert call_count == 2


def test_one_ollama_server_is_shared_by_every_service_that_reads_it() -> None:
    """
    Given  the built services
    When   the services that read the Ollama server are looked at
    Then   they all hold the one instance, so a pull seen by one is seen by all and no second
           cache can drift away from it
    """
    services = build_app_services()

    assert services.providers._ollama is services.ollama
    assert services.recommendations._ollama is services.ollama
    assert services.speeds._ollama is services.ollama
    assert services.run_checks._ollama is services.ollama
    assert services.comparison._ollama is services.ollama


@pytest.mark.use_case("Model_Category_Guidance")
def test_an_ollama_list_comes_from_the_service_that_owns_the_server() -> None:
    """
    Given  an Ollama server that answered which models it has installed
    When   the models are listed twice and the list is then forgotten
    Then   every look goes to the service that keeps that answer, not through the provider
           module, and forgetting is handed to it
    """
    server = FakeOllamaServer(answer=ServerSnapshot(models=(InstalledModel("a:latest"),)))
    servers = service_over(server)
    providers = ProviderService(
        ollama=servers,
        credentials=make_api_keys(FakeSecretStore()),
        online=_FakeOnline(),
        locate=locate,
    )

    first = providers.list_provider_models("ollama", base_url="http://host:11434/")
    second = providers.list_provider_models("ollama", base_url="http://host:11434")
    providers.invalidate_model_cache("ollama", "http://host:11434")

    assert first == second == ["a:latest"]
    # The second look is the answer the server kept, asked for under the same address.
    assert server.calls == 1
    # Forgetting is the service's, so the next look asks the server again.
    assert servers.cached_snapshot("http://host:11434") is None


def test_an_unreachable_ollama_says_why_instead_of_listing_nothing() -> None:
    """
    Given  an Ollama server that cannot be asked
    When   the models are listed
    Then   the listing is a failed one that carries the reason without the check line's
           mark, so a picker can say why in its own line instead of showing an empty list
    """
    server = FakeOllamaServer(answer=ServerSnapshot(unreachable="✗ Cannot connect to Ollama"))
    providers = _service_with(server)

    listing = providers.list_provider_models_checked("ollama", base_url="http://127.0.0.1:11434")

    assert listing.models == []
    assert listing.source == "failed"
    assert listing.reason == detail("Cannot connect to Ollama")


def test_failed_listing_is_asked_again_while_a_live_one_is_remembered() -> None:
    """
    Given  a provider whose first answer is a failed listing (no key) and then a live one
    When   the models are listed three times
    Then   the failed answer is not remembered (the second call asks again, and so notices a
           key entered meanwhile), the live one is, and the cache reports its source
    """
    answers = [
        ModelListing(["built-in"], "failed", model_list_no_key("Mistral")),
        ModelListing(["glm-live"], "live"),
    ]
    calls = 0

    def fake(_provider: str, **_kw: str) -> ModelListing:
        nonlocal calls
        calls += 1
        return answers.pop(0)

    providers = _service(_FakeOnline(listing=fake))

    first = providers.list_provider_models_checked("mistral")
    second = providers.list_provider_models_checked("mistral")
    third = providers.list_provider_models_checked("mistral")

    assert (first.source, second.source, third.source) == ("failed", "live", "live")
    assert calls == 2
    cached = providers.get_cached_listing("mistral")
    assert cached is not None and cached.models == ["glm-live"]


# ── what a provider needs ─────────────────────────────────────────────────


def test_missing_provider_package_names_the_pip_package_only_when_absent() -> None:
    """
    Given  a service where langchain_mistralai is absent but langchain_openai is installed
    When   missing_provider_package() is asked for each, and for Ollama
    Then   Mistral (global and EU) names its pip package, and the installed one and Ollama
           (which needs no package at all) name none
    """
    absent = {"langchain_mistralai"}
    providers = _service(importable_module=lambda module: module not in absent)

    assert providers.missing_provider_package("mistral") == "langchain-mistralai"
    assert providers.missing_provider_package("mistral_eu") == "langchain-mistralai"
    assert providers.missing_provider_package("openai") is None
    assert providers.missing_provider_package("ollama") is None


def test_provider_packages_list_a_shared_package_once() -> None:
    """
    Given  Mistral global and EU, which use one package
    When   list_provider_packages() is read
    Then   the package appears once, and every other provider has its own entry
    """
    packages = _service().list_provider_packages()

    pip_names = [pip for _module, pip in packages.values()]
    assert pip_names.count("langchain-mistralai") == 1
    assert len(pip_names) == len(set(pip_names))
    assert {"openai", "anthropic", "google", "cohere"} <= set(packages)
    # The local server is reached by the app itself, so it needs no package and gets no row.
    assert "ollama" not in packages


@pytest.mark.parametrize(
    ("provider", "key_held", "missing"),
    [
        ("mistral", False, True),
        ("mistral", True, False),
        ("ollama", False, False),
        ("nonexistent", False, False),
    ],
)
def test_provider_key_missing_follows_the_provider_and_environment(
    monkeypatch: pytest.MonkeyPatch, provider: str, key_held: bool, missing: bool
) -> None:
    """
    Given  an online service that needs a key, the local server and a name nobody declares
    When   the service is asked whether the key is missing, with the app holding one or not
    Then   it is missing only for a provider that needs a key while the app holds none
    """
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
    keys = make_api_keys(FakeSecretStore())
    if key_held:
        keys.remember("MISTRAL_API_KEY", "k")

    service = ProviderService(
        ollama=service_over(_NoServer()),
        credentials=keys,
        online=_FakeOnline(),
        locate=locate,
    )

    assert service.provider_key_missing(provider) is missing


# ── what a provider declares ──────────────────────────────────────────────


def test_names_and_key_answers_come_from_the_declaration() -> None:
    """
    Given  the shipped providers and a name nobody declares
    When   the service is asked for a display name, a key variable and a key page
    Then   each answer is what the provider declares, and an unknown name has none
    """
    service = _service()

    assert service.display_name("mistral_eu") == "Mistral (EU)"
    assert service.env_key("mistral_eu") == "MISTRAL_API_KEY"
    assert service.key_page("MISTRAL_API_KEY") == "https://console.mistral.ai/api-keys"
    assert service.display_name("nonexistent") == "nonexistent"
    assert service.env_key("nonexistent") == ""
    assert service.key_page("NOT_A_KEY") == ""


def test_a_shared_package_names_every_service_that_needs_it() -> None:
    """
    Given  the shipped providers, two of which share one package
    When   the service is asked which services need that package
    Then   both are named, and a package nobody declares has none
    """
    service = _service()

    assert service.package_services("langchain-mistralai") == ["Mistral", "Mistral (EU)"]
    assert service.package_services("langchain-openai") == ["OpenAI (ChatGPT)"]
    assert service.package_services("no-such-package") == []


def test_provider_needs_key_follows_the_declaration() -> None:
    """
    Given  a service talked to directly, an online service and a name nobody declares
    When   the service is asked whether the provider needs an API key
    Then   only the online service does
    """
    service = _service()

    assert service.provider_needs_key("ollama") is False
    assert service.provider_needs_key("openai") is True
    assert service.provider_needs_key("nonexistent") is False


# ── list_supported_suffixes
