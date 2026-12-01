"""Unit tests for teachers_teammate.infrastructure.llm_factory."""

from __future__ import annotations

from langchain_core.language_models.fake_chat_models import FakeListChatModel
import pytest

from teachers_teammate.domain.model_listing import ModelListing
from teachers_teammate.domain.providers import (
    OLLAMA_PROVIDER,
    PROVIDERS,
    ProviderInfo,
    online_providers,
    provider_info,
)
from teachers_teammate.infrastructure.llm_factory import (
    LlmFactoryProviders,
    build_llm,
    listing_of,
)
from teachers_teammate.messages import Message, MessageKey


def test_the_online_providers_are_the_tables_vendors_sorted() -> None:
    """
    Given  the domain's table of providers
    When   the online providers are listed
    Then   they are the vendors, sorted, and the self-hosted provider is not among them
    """
    providers = online_providers()

    for expected in ("openai", "anthropic", "google", "mistral", "mistral_eu", "cohere"):
        assert expected in providers
    assert OLLAMA_PROVIDER not in providers
    assert providers == sorted(providers)


def test_every_provider_has_its_declaration() -> None:
    """
    Given  every provider id of the table
    When   provider_info() is called for each
    Then   each one answers with the ProviderInfo of that id
    """
    for name in PROVIDERS:
        info = provider_info(name)
        assert isinstance(info, ProviderInfo), f"{name}: no ProviderInfo"
        assert info.name == name


def test_get_provider_info_returns_correct_types() -> None:
    """
    Given  all discovered provider names
    When   provider_info() is called for each
    Then   the switches are bool and the model list is a tuple of str
    """
    for name in PROVIDERS:
        info = provider_info(name)
        assert info is not None
        assert isinstance(info.needs_api_key, bool), f"{name}: needs_api_key not bool"
        assert isinstance(info.needs_base_url, bool), f"{name}: needs_base_url not bool"
        assert isinstance(info.can_list_models, bool), f"{name}: can_list_models not bool"
        assert isinstance(info.models, tuple), f"{name}: models not tuple"
        assert all(isinstance(model, str) for model in info.models), f"{name}: models not str"


def test_build_llm_calls_provider_create(mocker) -> None:
    """
    Given  _load_provider patched to return a mock provider module
    When   build_llm() is called with a provider name and model
    Then   the mock module's create() is called and its return value is returned
    """
    fake = FakeListChatModel(responses=["ok"])
    mock_provider = mocker.Mock()
    mock_provider.create.return_value = fake
    mocker.patch(
        "teachers_teammate.infrastructure.llm_factory._load_provider", return_value=mock_provider
    )
    result = build_llm("openai", "gpt-4o-mini", temperature=0.7, api_key="")
    assert result is fake
    mock_provider.create.assert_called_once()


def test_build_llm_hands_the_key_it_was_given_to_the_provider(mocker, monkeypatch) -> None:
    """
    Given  the environment holds one key for the provider and the app passes another
    When   build_llm() is called with that key
    Then   the provider is built with the key it was given, and the environment is not written
    """
    import os  # noqa: PLC0415

    monkeypatch.setenv("OPENAI_API_KEY", "sk-from-the-environment")
    mock_provider = mocker.Mock()
    mock_provider.PROVIDER = provider_info("openai")
    mock_provider.create.return_value = FakeListChatModel(responses=["ok"])
    mocker.patch(
        "teachers_teammate.infrastructure.llm_factory._load_provider", return_value=mock_provider
    )

    build_llm("openai", "gpt-4o-mini", api_key="sk-from-the-app", temperature=0.7)

    mock_provider.create.assert_called_once_with(
        "gpt-4o-mini", temperature=0.7, api_key="sk-from-the-app"
    )
    assert os.environ["OPENAI_API_KEY"] == "sk-from-the-environment"


def test_build_llm_with_an_empty_key_does_not_fall_back_on_the_environment(
    mocker, monkeypatch
) -> None:
    """
    Given  a key exported in the environment and the app holding none (an empty key)
    When   build_llm() is called with that empty key
    Then   the provider is built with the empty key, not the environment's
    """
    monkeypatch.setenv("OPENAI_API_KEY", "sk-from-the-environment")
    mock_provider = mocker.Mock()
    mock_provider.PROVIDER = provider_info("openai")
    mock_provider.create.return_value = FakeListChatModel(responses=["ok"])
    mocker.patch(
        "teachers_teammate.infrastructure.llm_factory._load_provider", return_value=mock_provider
    )

    build_llm("openai", "gpt-4o-mini", api_key="", temperature=0.7)

    mock_provider.create.assert_called_once_with("gpt-4o-mini", temperature=0.7, api_key="")


def test_the_self_hosted_provider_has_no_plug_in() -> None:
    """
    Given  the Ollama provider, which the app talks to through its own server port
    When   a chat model is built for it, or its models are asked for here
    Then   building is refused as no online provider, and the listing is a failed empty one
    """
    with pytest.raises(ValueError, match=OLLAMA_PROVIDER) as raised:
        build_llm(OLLAMA_PROVIDER, "gemma4:e4b", temperature=0.2, api_key="")

    assert raised.value.args[0].key is MessageKey.UNKNOWN_PROVIDER_ERROR
    assert listing_of(OLLAMA_PROVIDER, api_key="").models == []


@pytest.mark.parametrize("name", ["_helpers", "_mistral_common", "..config", "no_such_provider"])
def test_a_name_that_is_no_provider_imports_nothing(name: str) -> None:
    """
    Given  a name that is a private module of the package, a path or no provider at all
    When   its metadata and its models are asked for
    Then   nothing is imported and nothing is promised
    """
    assert provider_info(name) is None
    assert listing_of(name, api_key="sk-held").models == []


def test_build_llm_raises_value_error_for_unknown_provider() -> None:
    """
    Given  a provider name that does not match any module
    When   build_llm() is called
    Then   a ValueError naming the unknown provider and the known ones is raised
    """
    with pytest.raises(ValueError, match="nonexistent_provider_xyz") as raised:
        build_llm("nonexistent_provider_xyz", "some-model", temperature=0.7, api_key="")

    assert raised.value.args[0].key is MessageKey.UNKNOWN_PROVIDER_ERROR
    assert raised.value.args[0].args["provider"] == "nonexistent_provider_xyz"


def test_build_llm_says_so_when_a_listed_provider_cannot_be_imported(mocker) -> None:
    """
    Given  a provider that is listed but whose module fails to import (a package is missing)
    When   build_llm() is called
    Then   it is not called an unknown provider: the error says the provider could not be loaded
    """
    mocker.patch("teachers_teammate.infrastructure.llm_factory._load_provider", return_value=None)

    with pytest.raises(RuntimeError) as raised:
        build_llm("openai", "gpt-4o", temperature=0.7, api_key="")

    assert raised.value.args[0].key is MessageKey.PROVIDER_NOT_LOADED


def test_build_llm_catches_system_exit_from_provider(mocker) -> None:
    """
    Given  a provider's create() calls sys.exit(1) (e.g. missing dependency)
    When   build_llm() is called
    Then   a RuntimeError is raised instead of SystemExit propagating to the caller
    """
    mock_provider = mocker.Mock()
    mock_provider.PROVIDER = ProviderInfo(name="acme", display_name="Acme", default_model="model-a")
    mock_provider.create.side_effect = SystemExit(1)
    mocker.patch(
        "teachers_teammate.infrastructure.llm_factory._load_provider", return_value=mock_provider
    )

    with pytest.raises(RuntimeError) as raised:
        build_llm("openai", "gpt-4o", temperature=0.7, api_key="")

    assert raised.value.args[0].key is MessageKey.PROVIDER_NOT_LOADED


def test_get_provider_info_returns_none_for_nonexistent_provider() -> None:
    """
    Given  a provider name that has no corresponding module in the providers package
    When   provider_info() is called
    Then   None is returned (ImportError is handled internally)
    """
    result = provider_info("completely_nonexistent_provider_xyz")
    assert result is None


def test_build_llm_forwards_temperature_to_provider_create(mocker) -> None:
    """
    Given  a provider module with PROVIDER needs_base_url=False
    When   build_llm() is called with temperature=0.3
    Then   create() receives temperature=0.3
    """
    fake = FakeListChatModel(responses=["ok"])
    mock_provider = mocker.Mock()
    mock_provider.PROVIDER = ProviderInfo(name="acme", display_name="Acme", default_model="model-a")
    mock_provider.create.return_value = fake
    mocker.patch(
        "teachers_teammate.infrastructure.llm_factory._load_provider", return_value=mock_provider
    )

    build_llm("openai", "gpt-4o", temperature=0.3, api_key="sk-held")

    mock_provider.create.assert_called_once_with("gpt-4o", temperature=0.3, api_key="sk-held")


def test_a_listing_is_the_plug_ins_own_answer(mocker) -> None:
    """
    Given  a provider module whose models() answers with its own listing
    When   listing_of() is asked
    Then   that answer comes back unchanged, live or not
    """
    expected = ModelListing(["m-1"], "failed", _message())
    mock_provider = mocker.Mock()
    mock_provider.models.return_value = expected
    mocker.patch(
        "teachers_teammate.infrastructure.llm_factory._load_provider", return_value=mock_provider
    )

    assert listing_of("mistral", api_key="sk-held") is expected
    mock_provider.models.assert_called_once_with(api_key="sk-held")


def test_a_listing_that_raises_keeps_the_built_in_models(mocker, caplog) -> None:
    """
    Given  a provider whose models() raises
    When   listing_of() is asked
    Then   the listing is failed with the built-in models and the one reason for a list that
           could not be read, so the dialog still has names to offer, and the error is written
           down as a bug, without its own words
    """
    mock_provider = mocker.Mock()
    mock_provider.models.side_effect = RuntimeError("boom")
    mocker.patch(
        "teachers_teammate.infrastructure.llm_factory._load_provider", return_value=mock_provider
    )

    listing = listing_of("mistral", api_key="sk-held")

    assert (listing.source, listing.models) == ("failed", list(PROVIDERS["mistral"].models))
    assert listing.reason is not None
    assert listing.reason.key is MessageKey.MODEL_LIST_UNREADABLE
    [record] = [r for r in caplog.records if r.name.endswith("llm_factory")]
    assert record.levelname == "ERROR"
    assert "RuntimeError" in record.getMessage()
    assert "boom" not in record.getMessage()


def test_a_provider_that_cannot_be_imported_is_a_failed_empty_listing(mocker) -> None:
    """
    Given  a provider whose module is not installed
    When   listing_of() is asked
    Then   no name is offered and the reason is the one for a list that could not be read
    """
    mocker.patch("teachers_teammate.infrastructure.llm_factory._load_provider", return_value=None)

    listing = listing_of("mistral", api_key="sk-held")

    assert (listing.source, listing.models) == ("failed", [])
    assert listing.reason is not None
    assert listing.reason.key is MessageKey.MODEL_LIST_UNREADABLE


def test_the_adapter_hands_the_key_to_the_plug_in(mocker) -> None:
    """
    Given  a provider module that says which models it offers
    When   the online providers adapter asks it
    Then   the key the app holds reaches the module, and its answer comes back
    """
    listed = mocker.patch(
        "teachers_teammate.infrastructure.llm_factory.listing_of",
        return_value=ModelListing(["glm-live"], "live"),
    )
    online = LlmFactoryProviders()

    listing = online.models("mistral", api_key="sk-held")

    assert listing.models == ["glm-live"]
    listed.assert_called_once_with("mistral", api_key="sk-held")


def _message() -> Message:
    """Return one message, for a listing that carries a reason."""
    return Message(MessageKey.MODEL_LIST_UNEXPECTED, {"service": "Mistral"})
