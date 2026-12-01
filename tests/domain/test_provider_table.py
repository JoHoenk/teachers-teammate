"""Guard tests for the providers' declarations (``domain/providers.py``).

The table is the one place a provider's facts live: which providers there are, what each one
needs, where it processes data and which model a run uses by default.
"""

from __future__ import annotations

import pytest

from teachers_teammate.domain.data_location import DataRegion
from teachers_teammate.domain.providers import (
    PROVIDERS,
    OLLAMA_PROVIDER,
    default_model,
    is_self_hosted,
    provider_info,
)


def test_the_table_is_keyed_by_the_id_each_declaration_carries() -> None:
    """
    Given  the providers' declarations
    When   the table's keys are compared with the ids inside the declarations
    Then   they are the same, so a lookup can never answer with another provider's facts
    """
    assert {key: info.name for key, info in PROVIDERS.items()} == {key: key for key in PROVIDERS}


@pytest.mark.parametrize("provider", sorted(PROVIDERS))
def test_every_provider_declares_the_model_a_run_uses_by_default(provider: str) -> None:
    """
    Given  a provider the app declares
    When   its default model is read
    Then   it names one, and asking for it gives that same model
    """
    assert PROVIDERS[provider].default_model
    assert default_model(provider) == PROVIDERS[provider].default_model


@pytest.mark.parametrize(
    "provider", sorted(key for key, info in PROVIDERS.items() if not info.self_hosted)
)
def test_an_online_providers_default_is_one_of_its_built_in_models(provider: str) -> None:
    """
    Given  a provider that runs at a vendor
    When   its default model and its built-in list are compared
    Then   the default is in the list, so the picker's first offer is a model the app would
           really send to
    """
    info = PROVIDERS[provider]

    assert info.default_model in info.models


@pytest.mark.parametrize(
    ("provider", "region"),
    [
        ("mistral_eu", "eu"),
        ("mistral", "unknown"),
        ("openai", "non_eu"),
        ("anthropic", "non_eu"),
        ("google", "non_eu"),
        ("cohere", "non_eu"),
        ("ollama", "unknown"),
    ],
)
def test_every_shipped_provider_declares_its_data_region(provider: str, region: str) -> None:
    """
    Given  a provider that ships with the app
    When   its declared data region is read
    Then   it matches the vendor's declared processing location (unknown when undeclared)
    """
    info = PROVIDERS[provider]

    assert isinstance(info.data_region, DataRegion)
    assert info.data_region.value == region


def test_the_vendor_country_is_available_for_the_tooltip() -> None:
    """
    Given  providers that declare where the vendor is at home
    When   their PROVIDER is read
    Then   the country is there for the tooltip (and absent where it is not declared)
    """
    mistral_eu, openai = provider_info("mistral_eu"), provider_info("openai")
    assert mistral_eu is not None and mistral_eu.vendor_country == "France"
    assert openai is not None and openai.vendor_country == "USA"
    ollama = provider_info("ollama")
    assert ollama is not None and not ollama.vendor_country


def test_a_name_that_is_no_provider_declares_nothing() -> None:
    """
    Given  a name the app does not declare
    When   its declaration is asked for
    Then   nothing comes back, so no rule has to guess at a vendor's region
    """
    assert provider_info("completely_nonexistent_provider_xyz") is None


def test_a_name_that_is_no_provider_has_no_default_model() -> None:
    """
    Given  a name the app does not declare
    When   its default model is asked for
    Then   the lookup refuses instead of answering with another service's model
    """
    with pytest.raises(ValueError, match="no default model"):
        default_model("completely_nonexistent_provider_xyz")


def test_exactly_one_provider_runs_on_the_teachers_own_server() -> None:
    """
    Given  the providers' declarations
    When   the self-hosted ones are counted
    Then   there is one, and it is the id the settings default and the setup plan name
    """
    servers = [key for key, info in PROVIDERS.items() if info.self_hosted]

    assert servers == [OLLAMA_PROVIDER]


@pytest.mark.parametrize(
    ("provider", "is_the_server"), [("ollama", True), ("mistral", False), ("Mistral", False)]
)
def test_only_the_servers_own_id_is_the_local_server(provider: str, is_the_server: bool) -> None:
    """
    Given  the id of the self-hosted provider, an online service and the same name in capitals
    When   the provider's kind is judged
    Then   only the server's own id counts, so no vendor can be taken for the local one
    """
    assert is_self_hosted(provider) is is_the_server


def test_a_name_that_is_no_provider_is_not_self_hosted() -> None:
    """
    Given  a name the app does not declare, and no name at all
    When   the provider's kind is judged
    Then   neither counts as the teacher's own server, so an unknown name is never local
    """
    assert is_self_hosted("completely_nonexistent_provider_xyz") is False
    assert is_self_hosted(None) is False
