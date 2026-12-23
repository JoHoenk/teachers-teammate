"""Unit tests for teachers_teammate.application.ai_resources._providers."""

from __future__ import annotations

import pytest

from teachers_teammate.application.ai_resources import ProviderService
from teachers_teammate.application.api_keys import ApiKeys

from tests.conftest import make_api_keys

from ..fakes.fake_secret_store import FakeSecretStore


def _service(*, credentials: ApiKeys | None = None) -> ProviderService:
    """Return the service over the app's keys."""
    return ProviderService(credentials=credentials or make_api_keys(FakeSecretStore()))


# ── what a provider needs ─────────────────────────────────────────────────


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
