"""Unit tests for teachers_teammate.application.ai_resources._models."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import threading

import pytest

from teachers_teammate.application.ai_resources import ProviderModels
from teachers_teammate.application.api_keys import ApiKeys
from teachers_teammate.composition import build_app_services
from teachers_teammate.domain.model_listing import KeyCheck, KeyState, ModelListing
from teachers_teammate.domain.ollama_snapshot import InstalledModel, ServerSnapshot
from teachers_teammate.messages import (
    check_cannot_connect,
    model_list_key_refused,
    model_list_no_key,
)

from tests.conftest import make_api_keys

from ..fakes.fake_ollama_server import FakeOllamaServer, service_over
from ..fakes.fake_provider_plugins import FakeProviderPlugins
from ..fakes.fake_secret_store import FakeSecretStore


def _as_listing(fake):
    """Wrap a fake that returns model names as the checked listing the service asks for."""
    return lambda provider, **kwargs: ModelListing(list(fake(provider, **kwargs)))


class _NoServer(FakeOllamaServer):
    """An Ollama server nothing here asks: these tests are about the online lists."""

    def snapshot(self, url: str, *, timeout: float | None = None) -> ServerSnapshot:
        """Fail loudly: a test that reaches the server uses :func:`_models_with`."""
        raise AssertionError(f"the server at {url} was asked")


def _models(online: FakeProviderPlugins | None = None) -> ProviderModels:
    """Return the model lists over scripted online services and a server that is never asked."""
    return ProviderModels(
        ollama=service_over(_NoServer()),
        credentials=make_api_keys(FakeSecretStore()),
        online=online or FakeProviderPlugins(),
    )


def _models_with(server: FakeOllamaServer) -> ProviderModels:
    """Return the model lists over the fake Ollama server port *server*."""
    return ProviderModels(
        ollama=service_over(server),
        credentials=make_api_keys(FakeSecretStore()),
        online=FakeProviderPlugins(),
    )


def test_list_provider_models_uses_ttl_cache() -> None:
    """
    Given  a catalog whose list_provider_models is called once
    When   list_provider_models() is called a second time within the TTL window
    Then   the underlying infrastructure function is called only once (cache hit)
    """
    call_count = 0

    def _fake_list(provider, **_kwargs):
        nonlocal call_count
        call_count += 1
        return ["model-a", "model-b"]

    models = _models(FakeProviderPlugins(_as_listing(_fake_list)))

    first = models.list_provider_models("openai")
    second = models.list_provider_models("openai")

    assert first == ["model-a", "model-b"]
    assert second == ["model-a", "model-b"]
    assert call_count == 1


def test_invalidate_model_cache_forces_refetch() -> None:
    """
    Given  a catalog with a cached model list for 'openai'
    When   invalidate_model_cache('openai') is called and then list_provider_models again
    Then   the underlying infrastructure function is called a second time
    """
    call_count = 0

    def _fake_list(provider, **_kwargs):
        nonlocal call_count
        call_count += 1
        return ["model-a"]

    models = _models(FakeProviderPlugins(_as_listing(_fake_list)))

    models.list_provider_models("openai")
    models.invalidate_model_cache("openai")
    models.list_provider_models("openai")

    assert call_count == 2


def test_one_ollama_server_is_shared_by_every_service_that_reads_it() -> None:
    """
    Given  the built services
    When   the services that read the Ollama server are looked at
    Then   they all hold the one instance, so a pull seen by one is seen by all and no second
           cache can drift away from it
    """
    services = build_app_services()

    assert services.models._ollama is services.ollama
    assert services.recommendations._ollama is services.ollama
    assert services.speeds._ollama is services.ollama
    assert services.run_checks._ollama is services.ollama
    assert services.comparison._ollama is services.ollama


def test_an_ollama_list_comes_from_the_service_that_owns_the_server() -> None:
    """
    Given  an Ollama server that answered which models it has installed
    When   the models are listed twice and the list is then forgotten
    Then   every look goes to the service that keeps that answer, not through the provider
           module, and forgetting is handed to it
    """
    server = FakeOllamaServer(answer=ServerSnapshot(models=(InstalledModel("a:latest"),)))
    servers = service_over(server)
    models = _models_with(server)

    first = models.list_provider_models("ollama", base_url="http://host:11434/")
    second = models.list_provider_models("ollama", base_url="http://host:11434")
    models.invalidate_model_cache("ollama", "http://host:11434")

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
    server = FakeOllamaServer(
        answer=ServerSnapshot(unreachable=check_cannot_connect("http://127.0.0.1:11434"))
    )
    models = _models_with(server)

    listing = models.list_provider_models_checked("ollama", base_url="http://127.0.0.1:11434")

    assert listing.models == []
    assert listing.source == "failed"
    assert listing.reason == check_cannot_connect("http://127.0.0.1:11434")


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

    models = _models(FakeProviderPlugins(fake))

    first = models.list_provider_models_checked("mistral")
    second = models.list_provider_models_checked("mistral")
    third = models.list_provider_models_checked("mistral")

    assert (first.source, second.source, third.source) == ("failed", "live", "live")
    assert calls == 2
    cached = models.get_cached_listing("mistral")
    assert cached is not None and cached.models == ["glm-live"]


def test_a_key_is_checked_with_a_fresh_list_and_a_working_one_is_kept() -> None:
    """
    Given  a service whose list was fetched a moment ago, and a key entered since
    When   the key is checked twice
    Then   the service is asked each time with the key the app holds, the live answer says the
           key works, and the list it brought is what the picker takes from the cache
    """
    plugins = FakeProviderPlugins(lambda _p, **_kw: ModelListing(["mistral-small"], "live"))
    models = _models(plugins)
    models.list_provider_models_checked("mistral")

    first = models.check_key("mistral")
    second = models.check_key("mistral")

    assert (first, second) == (KeyCheck(KeyState.WORKS), KeyCheck(KeyState.WORKS))
    assert len(plugins.asked) == 3
    cached = models.get_cached_listing("mistral")
    assert cached is not None and cached.models == ["mistral-small"]


def test_a_refused_key_is_reported_with_the_reason_and_nothing_is_kept() -> None:
    """
    Given  a service that does not accept the key
    When   the key is checked
    Then   the check fails with the service's reason, and no list is cached for the picker
    """
    refused = model_list_key_refused("Mistral")
    models = _models(
        FakeProviderPlugins(lambda _p, **_kw: ModelListing(["built-in"], "failed", refused))
    )

    assert models.check_key("mistral") == KeyCheck(KeyState.FAILED, refused)
    assert models.get_cached_listing("mistral") is None


def _keyed_models(plugins: FakeProviderPlugins) -> tuple[ProviderModels, ApiKeys]:
    """Return the model lists over *plugins* and the keys they read."""
    keys = make_api_keys(FakeSecretStore(), environment=lambda _name: None)
    models = ProviderModels(ollama=service_over(_NoServer()), credentials=keys, online=plugins)
    return models, keys


def test_a_list_fetched_with_a_key_that_is_gone_is_not_kept() -> None:
    """
    Given  a key that is put back while the service is still being asked with it
    When   the answer arrives
    Then   the list is not kept for the picker
    """

    def _answer_late(_provider: str, **_kwargs: str) -> ModelListing:
        keys.remember("MISTRAL_API_KEY", "the-old-key")
        return ModelListing(["mistral-small"], "live")

    models, keys = _keyed_models(FakeProviderPlugins(_answer_late))
    keys.remember("MISTRAL_API_KEY", "a-new-key")

    assert models.check_key("mistral") == KeyCheck(KeyState.WORKS)

    assert models.get_cached_listing("mistral") is None


def test_the_picker_and_the_check_of_a_key_share_one_request() -> None:
    """
    Given  a key check that is waiting for the service
    When   the picker asks for the same list with the same key
    Then   the service is asked once and both get its answer
    """
    asked, release = threading.Event(), threading.Event()

    def _slow(_provider: str, **_kwargs: str) -> ModelListing:
        asked.set()
        release.wait(5)
        return ModelListing(["mistral-small"], "live")

    plugins = FakeProviderPlugins(_slow)
    models, keys = _keyed_models(plugins)
    keys.remember("MISTRAL_API_KEY", "k-test")

    with ThreadPoolExecutor(max_workers=2) as pool:
        check = pool.submit(models.check_key, "mistral")
        assert asked.wait(5)
        picker = pool.submit(models.list_provider_models, "mistral")
        with pytest.raises(TimeoutError):
            picker.result(timeout=0.2)
        release.set()

        assert check.result(5) == KeyCheck(KeyState.WORKS)
        assert picker.result(5) == ["mistral-small"]

    assert plugins.asked == [("mistral", "k-test")]


def test_a_request_that_raises_is_asked_again_next_time() -> None:
    """
    Given  a service whose first answer is an error
    When   its models are asked for twice
    Then   the first ask raises and the second asks the service again
    """
    answers = [OSError("no route"), ModelListing(["mistral-small"], "live")]

    def _fail_once(_provider: str, **_kwargs: str) -> ModelListing:
        answer = answers.pop(0)
        if isinstance(answer, OSError):
            raise answer
        return answer

    models, _keys = _keyed_models(FakeProviderPlugins(_fail_once))

    with pytest.raises(OSError, match="no route"):
        models.list_provider_models("mistral")

    assert models.list_provider_models("mistral") == ["mistral-small"]
