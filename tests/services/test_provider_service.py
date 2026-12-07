"""Unit tests for teachers_teammate.application.ai_resources._providers."""

from __future__ import annotations

from collections.abc import Callable, Iterable

import pytest

from teachers_teammate.application.ai_resources import ProviderService
from teachers_teammate.application.api_keys import ApiKeys

from tests.conftest import make_api_keys

from ..fakes.fake_secret_store import FakeSecretStore


def _service(
    *,
    credentials: ApiKeys | None = None,
    importable: Callable[[Iterable[str]], frozenset[str]] = frozenset,
) -> ProviderService:
    """Return the service over the app's keys and the packages this test calls absent."""
    return ProviderService(
        credentials=credentials or make_api_keys(FakeSecretStore()),
        importable=importable,
    )


# ── what a provider needs ─────────────────────────────────────────────────


def test_missing_provider_package_names_the_pip_package_only_when_absent() -> None:
    """
    Given  a service where langchain_mistralai is absent but langchain_openai is installed
    When   missing_provider_package() is asked for each, and for Ollama
    Then   Mistral (global and EU) names its pip package, and the installed one and Ollama
           (which needs no package at all) name none
    """
    absent = {"langchain_mistralai"}
    providers = _service(importable=lambda modules: frozenset(modules) - absent)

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

    service = _service(credentials=keys)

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
