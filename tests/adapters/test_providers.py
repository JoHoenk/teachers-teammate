"""Unit tests for each provider module in teachers_teammate.infrastructure.providers.*

Tests are parametrized over the names the factory offers, so a newly added provider is
covered without any changes here.
"""

from __future__ import annotations

import importlib
import inspect
import io
import json
from pathlib import Path
from types import ModuleType
import urllib.error
from unittest.mock import MagicMock, patch

from teachers_teammate.domain.data_location import DataRegion
from teachers_teammate.domain.model_listing import NameStatus
from teachers_teammate.domain.providers import (
    PROVIDERS,
    AddonPackage,
    ProviderInfo,
    default_model,
    online_providers,
)
from teachers_teammate.domain.addon_packages import addon_requirements
from teachers_teammate.infrastructure import providers as providers_package
from teachers_teammate.messages import (
    Message,
    MessageKey,
    model_list_empty,
    model_list_error,
    model_list_key_refused,
    model_list_no_connection,
    model_list_no_key,
    model_list_unexpected,
)

import pytest

_PROVIDER_NAMES = online_providers()
PROVIDERS_DIR = Path(providers_package.__file__).parent
"""The folder of plug-in modules, one per provider."""


def _load(name: str) -> ModuleType:
    return importlib.import_module(f"teachers_teammate.infrastructure.providers.{name}")


@pytest.mark.parametrize("name", _PROVIDER_NAMES)
def test_provider_declares_a_provider_info(name: str) -> None:
    """
    Given  a provider module identified by name
    When   its PROVIDER attribute is inspected
    Then   it is the ProviderInfo every reader of a provider fact goes through
    """
    assert isinstance(_load(name).PROVIDER, ProviderInfo)


@pytest.mark.parametrize("name", _PROVIDER_NAMES)
def test_provider_info_names_the_module_and_the_teacher_sees(name: str) -> None:
    """
    Given  a provider module identified by name
    When   its PROVIDER is read
    Then   its name is the module name and it has a display name to show
    """
    info = _load(name).PROVIDER
    assert info.name == name
    assert info.display_name


@pytest.mark.parametrize("name", _PROVIDER_NAMES)
def test_provider_info_value_types(name: str) -> None:
    """
    Given  a provider module identified by name
    When   the types of the PROVIDER fields are checked
    Then   the switches are bool, the region a DataRegion and the model list a tuple
    """
    info = _load(name).PROVIDER
    assert isinstance(info.needs_api_key, bool)
    assert isinstance(info.needs_base_url, bool)
    assert isinstance(info.can_list_models, bool)
    assert isinstance(info.self_hosted, bool)
    assert isinstance(info.data_region, DataRegion)
    assert isinstance(info.vendor_country, str)
    assert all(isinstance(model, str) for model in info.models)


# ── a provider is one file ────────────────────────────────────────────────


@pytest.mark.parametrize("name", _PROVIDER_NAMES)
def test_the_app_installs_the_package_the_provider_declares(name: str) -> None:
    """
    Given  a provider module
    When   the add-on requirements are read
    Then   the package the provider declares is one the app installs, so a provider module
           brings its add-on with it and no table repeats it
    """
    package = _load(name).PROVIDER.package
    if package is None:
        return
    installed = {
        requirement
        for requirements in addon_requirements().values()
        for requirement in requirements
    }
    assert package.requirement in installed


@pytest.mark.parametrize("name", _PROVIDER_NAMES)
def test_every_provider_declares_the_model_a_run_uses_by_default(name: str) -> None:
    """
    Given  a provider the app offers
    When   its default model is read
    Then   it is the declaration's, so a model picker never falls back to another service's
    """
    assert default_model(name) == PROVIDERS[name].default_model


@pytest.mark.parametrize("name", _PROVIDER_NAMES)
def test_a_plug_in_offers_the_two_functions_and_nothing_else(name: str) -> None:
    """
    Given  a plug-in module of the providers folder
    When   the functions it defines itself are read
    Then   they are exactly create() and models(): nothing is looked up with getattr, and a
           module cannot hide half its contract behind a missing function
    """
    module = _load(name)
    own = {
        member
        for member, value in vars(module).items()
        if inspect.isfunction(value)
        and value.__module__ == module.__name__
        and not member.startswith("_")
    }
    assert own == {"create", "models"}


@pytest.mark.parametrize("name", _PROVIDER_NAMES)
def test_a_plug_in_is_called_the_way_the_contract_says(name: str) -> None:
    """
    Given  the plug-in of an online provider
    When   the signatures of create() and models() are read
    Then   create() takes the model and, as keywords, the temperature and the key; models()
           takes the key — so no caller guesses a parameter name
    """
    module = _load(name)

    create = inspect.signature(module.create)
    assert list(create.parameters) == ["model", "temperature", "api_key"]
    assert create.parameters["temperature"].kind is inspect.Parameter.KEYWORD_ONLY

    assert list(inspect.signature(module.models).parameters) == ["api_key"]


def test_the_table_and_the_plug_in_folder_name_the_same_ids() -> None:
    """
    Given  the domain's table of providers and the folder of plug-in modules
    When   their ids are compared
    Then   the folder holds exactly the online ones, so a declaration without a module (or the
           other way round) is caught here rather than by a missing package at run time; the
           self-hosted provider has none, because the app talks to its server itself
    """
    folder = {path.stem for path in (PROVIDERS_DIR.glob("*.py")) if not path.stem.startswith("_")}

    assert folder == set(online_providers())
    assert all(PROVIDERS[name].self_hosted for name in set(PROVIDERS) - folder)


@pytest.mark.parametrize("name", _PROVIDER_NAMES)
def test_each_plug_in_module_names_its_entry_in_the_table(name: str) -> None:
    """
    Given  a plug-in module of the providers folder
    When   the declaration it names is compared with the table's entry
    Then   it is that entry, so the facts a module works with are the app's facts
    """
    assert _load(name).PROVIDER is PROVIDERS[name]


def test_all_expected_providers_are_present() -> None:
    """
    Given  the providers directory
    When   all .py module names are collected
    Then   the expected provider modules (openai, anthropic, google, mistral, mistral_eu,
           cohere) are all present
    """
    for expected in (
        "openai",
        "anthropic",
        "google",
        "mistral",
        "mistral_eu",
        "cohere",
    ):
        assert expected in _PROVIDER_NAMES, f"Provider module '{expected}.py' not found"


# ── models() — the built-in list, and the one it stands in for ─────────────


@pytest.mark.parametrize(
    ("name", "service", "urlopen"),
    [
        ("anthropic", "Anthropic", "teachers_teammate.infrastructure.providers.anthropic"),
        ("cohere", "Cohere", "teachers_teammate.infrastructure.providers.cohere"),
    ],
)
def test_without_a_key_anthropic_and_cohere_are_not_asked(
    name: str, service: str, urlopen: str
) -> None:
    """
    Given  Anthropic or Cohere, and the app holding no key
    When   models() is called
    Then   its built-in list comes back as failed, saying no key is set, and nothing is asked
    """
    with patch(f"{urlopen}.urllib.request.urlopen") as asked:
        listing = _load(name).models(api_key="")

    assert (listing.source, listing.reason) == ("failed", model_list_no_key(service))
    assert listing.models
    asked.assert_not_called()


def test_openai_listing_that_fails_keeps_the_built_in_models() -> None:
    """
    Given  the OpenAI API is unavailable (the import works but client.models.list raises)
    When   openai.models() is called with a key
    Then   the built-in list comes back as a failed listing, with the reason the teacher reads
    """
    import sys  # noqa: PLC0415

    mock_openai_mod = MagicMock()
    mock_client = MagicMock()
    mock_client.models.list.side_effect = ConnectionError("no network")
    mock_openai_mod.OpenAI.return_value = mock_client

    with patch.dict(sys.modules, {"openai": mock_openai_mod}):
        listing = _load("openai").models(api_key="sk-test")

    assert (listing.source, listing.models) == ("failed", list(PROVIDERS["openai"].models))
    assert listing.reason == model_list_no_connection("OpenAI")


# ── create() — installed providers (langchain_openai) ─────────────────────


def test_openai_create_returns_base_chat_model() -> None:
    """
    Given  langchain-openai is installed
    When   openai.create('gpt-4o-mini', temperature=0.2) is called
    Then   create() calls ChatOpenAI with that model name and temperature
    """
    import sys  # noqa: PLC0415

    from langchain_core.language_models import BaseChatModel  # noqa: PLC0415

    mock_instance = MagicMock(spec=BaseChatModel)
    fake_mod = MagicMock()
    fake_mod.ChatOpenAI = MagicMock(return_value=mock_instance)
    # ChatOpenAI is imported lazily inside create(); inject a fake module.
    with patch.dict(sys.modules, {"langchain_openai": fake_mod}):
        mod = _load("openai")
        result = mod.create("gpt-4o-mini", temperature=0.2, api_key="sk-held")

    fake_mod.ChatOpenAI.assert_called_once_with(
        model="gpt-4o-mini", temperature=0.2, api_key="sk-held"
    )
    assert result is mock_instance


# ── create() — uninstalled providers exit with error ──────────────────────


@pytest.mark.parametrize(
    ("provider_name", "package_name"),
    [
        ("anthropic", "langchain_anthropic"),
        ("google", "langchain_google_genai"),
        ("mistral", "langchain_mistralai"),
        ("mistral_eu", "langchain_mistralai"),
        ("cohere", "langchain_cohere"),
    ],
)
def test_uninstalled_provider_create_raises_runtime_error(
    provider_name: str,
    package_name: str,
) -> None:
    """
    Given  the provider's LangChain package is not installed
    When   create() is called
    Then   RuntimeError is raised (not ImportError or SystemExit propagating to the caller)
    """
    import sys  # noqa: PLC0415

    with patch.dict(sys.modules, {package_name: None}):
        mod = _load(provider_name)
        with pytest.raises(RuntimeError) as raised:
            mod.create("some-model", temperature=0.7, api_key="")

    assert raised.value.args[0].key is MessageKey.PACKAGE_NOT_INSTALLED


@pytest.mark.parametrize(("installed_app", "expected"), [(True, "Add-ons"), (False, "pip")])
def test_the_install_hint_fits_the_kind_of_app(
    monkeypatch, installed_app: bool, expected: str
) -> None:
    """
    Given  a bundled app, then a source checkout, with langchain-anthropic missing
    When   create() fails and the failure is worded
    Then   the installed app points at the Add-ons page and only the checkout says pip, because a
           teacher of the installed app cannot run one
    """
    import sys  # noqa: PLC0415

    from teachers_teammate.texts import messages as wording  # noqa: PLC0415

    monkeypatch.setattr(sys, "frozen", installed_app, raising=False)
    with patch.dict(sys.modules, {"langchain_anthropic": None}):
        mod = _load("anthropic")
        with pytest.raises(RuntimeError) as raised:
            mod.create("some-model", temperature=0.7, api_key="")

    sentence = wording.render(raised.value.args[0])

    assert expected in sentence
    assert ("pip" in sentence) is not installed_app


# ── models() / create() — mistral (global + EU) ───────────────────────────

_MISTRAL_PROVIDERS = [
    ("mistral", "https://api.mistral.ai/v1"),
    ("mistral_eu", "https://api.eu.mistral.ai/v1"),
]

_URLOPEN = "teachers_teammate.infrastructure.providers._mistral_common.urllib.request.urlopen"


def _models_response(payload: object) -> MagicMock:
    """A urlopen() result (context manager) whose body is *payload* as JSON."""
    body = io.BytesIO(json.dumps(payload).encode())
    response = MagicMock()
    response.__enter__.return_value = body
    return response


@pytest.mark.parametrize(("name", "base_url"), _MISTRAL_PROVIDERS)
def test_mistral_models_queries_own_endpoint_and_keeps_chat_models(
    name: str, base_url: str
) -> None:
    """
    Given  an API key and an endpoint answering with chat, embedding, archived and code models
    When   models() of the global or the EU provider is called
    Then   that provider's own /models URL is asked, with the key as bearer token, and only
           the usable chat models are returned, marked as the service's own answer
    """
    response = _models_response(
        {
            "data": [
                {"id": "mistral-small-latest"},
                {"id": "ministral-8b-2410", "capabilities": {"completion_chat": True}},
                {"id": "mistral-embed", "capabilities": {"completion_chat": False}},
                {"id": "old-model", "archived": True, "capabilities": {"completion_chat": True}},
                {"id": "codestral-latest"},
            ]
        }
    )
    with patch(_URLOPEN, return_value=response) as urlopen:
        listing = _load(name).models(api_key="k-test")

    request = urlopen.call_args.args[0]
    assert (listing.source, listing.models) == (
        "live",
        ["mistral-small-latest", "ministral-8b-2410"],
    )
    assert request.full_url == f"{base_url}/models"
    assert request.get_header("Authorization") == "Bearer k-test"


@pytest.mark.parametrize("name", [n for n, _ in _MISTRAL_PROVIDERS])
def test_mistral_models_with_an_empty_key_ignores_the_environment(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Given  MISTRAL_API_KEY exported, and the app holding no key (an empty one)
    When   models() is called with that empty key
    Then   the built-in list comes back as failed, saying no key is set, and nothing is asked
    """
    monkeypatch.setenv("MISTRAL_API_KEY", "k-exported")
    with patch(_URLOPEN) as urlopen:
        listing = _load(name).models(api_key="")

    assert listing.source == "failed"
    assert listing.reason == model_list_no_key("Mistral")
    urlopen.assert_not_called()


@pytest.mark.parametrize("name", [n for n, _ in _MISTRAL_PROVIDERS])
@pytest.mark.parametrize("failure", ["http_error", "bad_json", "wrong_shape", "empty"])
def test_mistral_models_falls_back_to_the_built_in_list_on_failure(name: str, failure: str) -> None:
    """
    Given  an API key, and the models request fails, returns invalid JSON, an unexpected
           shape or lists no models
    When   models() is called
    Then   the provider's built-in list is offered as failed
    """
    kwargs: dict = {}
    if failure == "http_error":
        kwargs["side_effect"] = urllib.error.HTTPError("u", 401, "Unauthorized", None, None)  # ty: ignore[invalid-argument-type]
    elif failure == "bad_json":
        response = MagicMock()
        response.__enter__.return_value = io.BytesIO(b"<html>")
        kwargs["return_value"] = response
    elif failure == "wrong_shape":
        kwargs["return_value"] = _models_response(["not", "a", "dict"])
    else:
        kwargs["return_value"] = _models_response({"data": []})
    with patch(_URLOPEN, **kwargs):
        listing = _load(name).models(api_key="k-test")

    assert listing.source == "failed"
    assert listing.models == list(_load(name).PROVIDER.models)


@pytest.mark.parametrize("name", [n for n, _ in _MISTRAL_PROVIDERS])
def test_mistral_listing_of_a_live_answer_is_marked_live(name: str) -> None:
    """
    Given  an API key and an endpoint that answers with chat models
    When   models() is called
    Then   the listing is live and carries no reason
    """
    with patch(_URLOPEN, return_value=_models_response({"data": [{"id": "glm-test"}]})):
        listing = _load(name).models(api_key="k-test")

    assert (listing.source, listing.models, listing.reason) == ("live", ["glm-test"], None)


@pytest.mark.parametrize("name", [n for n, _ in _MISTRAL_PROVIDERS])
@pytest.mark.parametrize(
    ("failure", "reason"),
    [
        ("no_key", model_list_no_key("Mistral")),
        ("refused", model_list_key_refused("Mistral")),
        ("bad_request", model_list_error("Mistral", 400)),
        ("server_error", model_list_error("Mistral", 500)),
        ("offline", model_list_no_connection("Mistral")),
        ("bad_json", model_list_unexpected("Mistral")),
        ("empty", model_list_empty("Mistral")),
    ],
)
def test_mistral_listing_after_a_failure_says_why_and_is_not_live(
    name: str, failure: str, reason: Message
) -> None:
    """
    Given  a key that is missing, refused, a bad request, a server error, no connection, an
           invalid answer or an answer without chat models
    When   models() is called
    Then   the built-in list comes back marked as failed, with the reason the teacher reads
           (an HTTP error names its status), so the dialog cannot present it as the service's
           own answer
    """
    key = "" if failure == "no_key" else "k-test"
    kwargs: dict = {}
    if failure == "refused":
        kwargs["side_effect"] = urllib.error.HTTPError("u", 401, "Unauthorized", None, None)  # ty: ignore[invalid-argument-type]
    elif failure == "bad_request":
        kwargs["side_effect"] = urllib.error.HTTPError("u", 400, "Bad Request", None, None)  # ty: ignore[invalid-argument-type]
    elif failure == "server_error":
        kwargs["side_effect"] = urllib.error.HTTPError("u", 500, "Server", None, None)  # ty: ignore[invalid-argument-type]
    elif failure == "offline":
        kwargs["side_effect"] = urllib.error.URLError("unreachable")
    elif failure == "bad_json":
        response = MagicMock()
        response.__enter__.return_value = io.BytesIO(b"<html>")
        kwargs["return_value"] = response
    elif failure == "empty":
        kwargs["return_value"] = _models_response({"data": []})
    with patch(_URLOPEN, **kwargs):
        listing = _load(name).models(api_key=key)

    assert listing.source == "failed"
    assert listing.reason == reason
    assert listing.models == list(_load(name).PROVIDER.models)


@pytest.mark.parametrize(("name", "service"), [("openai", "OpenAI"), ("google", "Google")])
def test_listing_of_keyed_providers_without_key_is_failed_without_network(
    name: str, service: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Given  the app holds no key for the provider, and one is exported in the environment
    When   models() is called with the empty key
    Then   the built-in list comes back as failed, saying no key is set, and nothing is asked:
           the plug-in reads no key of its own
    """
    mod = _load(name)
    monkeypatch.setenv(mod.PROVIDER.env_key, "k-exported")

    listing = mod.models(api_key="")

    assert listing.source == "failed"
    assert listing.reason == model_list_no_key(service)
    assert listing.models == list(mod.PROVIDER.models)


@pytest.mark.parametrize(
    ("status", "reason"),
    [
        (401, model_list_key_refused("Acme")),
        (403, model_list_key_refused("Acme")),
        (429, model_list_error("Acme", 429)),
        (None, model_list_unexpected("Acme")),
    ],
)
def test_problem_of_reads_the_http_status(status: int | None, reason: Message) -> None:
    """
    Given  an SDK error carrying an HTTP status (or none)
    When   problem_of() describes it
    Then   a refused key is named as such, another status is named by its number, and anything
           unknown is "answered unexpectedly"
    """
    from teachers_teammate.infrastructure.providers._helpers import problem_of  # noqa: PLC0415

    exc = RuntimeError("boom")
    exc.status_code = status

    assert problem_of(exc, "Acme") == reason


@pytest.mark.parametrize(
    ("code", "reason"),
    [
        (400, model_list_error("Acme", 400)),
        (401, model_list_key_refused("Acme")),
        (403, model_list_key_refused("Acme")),
        (404, model_list_error("Acme", 404)),
        (500, model_list_error("Acme", 500)),
    ],
)
def test_problem_of_reads_the_status_of_a_plain_http_error(code: int, reason: Message) -> None:
    """
    Given  an error from a plain HTTP request (urllib), which is an OSError too
    When   problem_of() describes it
    Then   its status decides (a refused key, or the status by its number) and it is not
           reported as a missing connection
    """
    from teachers_teammate.infrastructure.providers._helpers import problem_of  # noqa: PLC0415

    exc = urllib.error.HTTPError("u", code, "x", None, None)  # ty: ignore[invalid-argument-type]

    assert problem_of(exc, "Acme") == reason


def test_a_bad_request_is_a_refused_key_only_where_the_service_answers_so() -> None:
    """
    Given  a plain HTTP 400
    When   problem_of() describes it for a service that answers a wrong key with 400 (Google)
    Then   it is a refused key there, and the status elsewhere
    """
    from teachers_teammate.infrastructure.providers._helpers import problem_of  # noqa: PLC0415

    exc = urllib.error.HTTPError("u", 400, "x", None, None)  # ty: ignore[invalid-argument-type]

    assert problem_of(exc, "Acme", bad_request_is_key=True) == model_list_key_refused("Acme")
    assert problem_of(exc, "Acme") == model_list_error("Acme", 400)


def test_problem_of_names_a_missing_connection() -> None:
    """
    Given  a connection error
    When   problem_of() describes it
    Then   it says there is no connection to the service
    """
    from teachers_teammate.infrastructure.providers._helpers import problem_of  # noqa: PLC0415

    assert problem_of(ConnectionError("down"), "Acme") == model_list_no_connection("Acme")


@pytest.mark.parametrize("name", _PROVIDER_NAMES)
def test_provider_declares_the_package_it_needs(name: str) -> None:
    """
    Given  a provider module
    When   its PROVIDER is read
    Then   it names the importable module and the pip package it needs, so the dialogs and
           the run check need no list of their own
    """
    package = _load(name).PROVIDER.package

    assert isinstance(package, AddonPackage)
    assert package.module.startswith("langchain_")
    assert package.pip.startswith("langchain-")
    assert package.requirement == f"{package.pip}{package.version_spec}"


@pytest.mark.parametrize(("name", "base_url"), _MISTRAL_PROVIDERS)
def test_mistral_create_passes_explicit_endpoint_and_seed(
    name: str, base_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Given  langchain_mistralai is installed (mocked) and MISTRAL_BASE_URL points elsewhere
    When   create() of the global or the EU provider is called
    Then   ChatMistralAI gets the provider's own endpoint (never the environment's), the
           model, the temperature and a fixed random_seed
    """
    import sys  # noqa: PLC0415

    monkeypatch.setenv("MISTRAL_BASE_URL", "https://elsewhere.example/v1")
    fake_mod = MagicMock()
    with patch.dict(sys.modules, {"langchain_mistralai": fake_mod}):
        _load(name).create("mistral-small-latest", temperature=0.2, api_key="")

    kwargs = fake_mod.ChatMistralAI.call_args.kwargs
    assert kwargs["endpoint"] == base_url
    assert kwargs["model"] == "mistral-small-latest"
    assert kwargs["temperature"] == 0.2
    assert isinstance(kwargs["random_seed"], int)


def test_mistral_providers_share_key_and_differ_in_display_name() -> None:
    """
    Given  the global and the EU Mistral providers
    When   their PROVIDER is compared
    Then   they use the same API key variable and models, are both online services, and the
           EU one is named so the region is visible wherever the app says where data goes
    """
    glob, eu = _load("mistral").PROVIDER, _load("mistral_eu").PROVIDER

    assert glob.env_key == eu.env_key == "MISTRAL_API_KEY"
    assert glob.models == eu.models
    assert not glob.self_hosted
    assert not eu.self_hosted
    assert "EU" in eu.display_name
    assert "EU" not in glob.display_name


# ── models() — google ─────────────────────────────────────────────────────

_GOOGLE_URLOPEN = "teachers_teammate.infrastructure.providers.google.urllib.request.urlopen"


def test_google_models_asks_the_rest_api_and_keeps_text_generating_gemini_models() -> None:
    """
    Given  a Google key and an answer in two pages with Gemini, embedding and non-Gemini models
    When   google.models() is called
    Then   every page is read with the key in a header (not the URL), and only the Gemini
           models that can generate text come back, sorted and without the 'models/' prefix,
           marked as live
    """
    pages = [
        _models_response(
            {
                "models": [
                    {
                        "name": "models/gemini-2.0-flash",
                        "supportedGenerationMethods": ["generateContent"],
                    },
                    {
                        "name": "models/embedding-001",
                        "supportedGenerationMethods": ["embedContent"],
                    },
                    {
                        "name": "models/text-bison-001",
                        "supportedGenerationMethods": ["generateContent"],
                    },
                ],
                "nextPageToken": "page2",
            }
        ),
        _models_response(
            {
                "models": [
                    {
                        "name": "models/gemini-1.5-pro",
                        "supportedGenerationMethods": ["generateContent", "countTokens"],
                    },
                    {
                        "name": "models/gemini-embedding",
                        "supportedGenerationMethods": ["embedContent"],
                    },
                ]
            }
        ),
    ]
    with patch(_GOOGLE_URLOPEN, side_effect=pages) as urlopen:
        listing = _load("google").models(api_key="k-test")

    first, second = (call.args[0] for call in urlopen.call_args_list)
    assert (listing.source, listing.models) == ("live", ["gemini-1.5-pro", "gemini-2.0-flash"])
    assert first.get_header("X-goog-api-key") == "k-test"
    assert "k-test" not in first.full_url
    assert "pageToken=page2" in second.full_url


@pytest.mark.parametrize(
    ("failure", "reason"),
    [
        ("bad_key", model_list_key_refused("Google")),
        ("server_error", model_list_error("Google", 500)),
        ("offline", model_list_no_connection("Google")),
        ("empty", model_list_empty("Google")),
    ],
)
def test_google_listing_after_a_failure_says_why_and_falls_back_to_the_built_in_list(
    failure: str, reason: Message
) -> None:
    """
    Given  a Google key and an answer that is a wrong key (400), a server error, no connection
           or a list without Gemini models
    When   google.models() is called
    Then   the built-in list comes back as a failed listing with the reason the teacher reads
    """
    kwargs: dict = {}
    if failure == "bad_key":
        kwargs["side_effect"] = urllib.error.HTTPError("u", 400, "Bad Request", None, None)  # ty: ignore[invalid-argument-type]
    elif failure == "server_error":
        kwargs["side_effect"] = urllib.error.HTTPError("u", 500, "Server", None, None)  # ty: ignore[invalid-argument-type]
    elif failure == "offline":
        kwargs["side_effect"] = urllib.error.URLError("unreachable")
    else:
        kwargs["return_value"] = _models_response({"models": []})
    mod = _load("google")
    with patch(_GOOGLE_URLOPEN, **kwargs):
        listing = mod.models(api_key="k-test")

    assert (listing.source, listing.reason) == ("failed", reason)
    assert listing.models == list(mod.PROVIDER.models)


# ── models() — anthropic and cohere ──────────────────────────────────────

_ANTHROPIC_URLOPEN = "teachers_teammate.infrastructure.providers.anthropic.urllib.request.urlopen"
_COHERE_URLOPEN = "teachers_teammate.infrastructure.providers.cohere.urllib.request.urlopen"


def test_anthropic_models_reads_every_page_with_the_key_in_a_header() -> None:
    """
    Given  an Anthropic key and an answer in two pages
    When   anthropic.models() is called
    Then   the second page is asked after the first one's last id, the key and the API version
           travel in headers (not the URL), and the Claude models come back in the service's
           order, marked as live
    """
    pages = [
        _models_response(
            {
                "data": [{"id": "claude-sonnet-4-5"}, {"id": "claude-haiku-4-5"}],
                "has_more": True,
                "last_id": "claude-haiku-4-5",
            }
        ),
        _models_response({"data": [{"id": "claude-opus-4-1"}], "has_more": False}),
    ]
    with patch(_ANTHROPIC_URLOPEN, side_effect=pages) as urlopen:
        listing = _load("anthropic").models(api_key="k-test")

    first, second = (call.args[0] for call in urlopen.call_args_list)
    assert (listing.source, listing.models) == (
        "live",
        ["claude-sonnet-4-5", "claude-haiku-4-5", "claude-opus-4-1"],
    )
    assert first.get_header("X-api-key") == "k-test"
    assert first.get_header("Anthropic-version")
    assert "k-test" not in first.full_url
    assert "after_id=claude-haiku-4-5" in second.full_url


def test_anthropic_takes_the_short_name_of_a_dated_model_it_lists() -> None:
    """
    Given  an answer that lists dated model ids, as Anthropic does
    When   anthropic.models() is called
    Then   the short names of those models count as served, and a name it has no model for not
    """
    response = _models_response(
        {"data": [{"id": "claude-haiku-4-5-20251001"}, {"id": "claude-opus-4-6"}]}
    )
    with patch(_ANTHROPIC_URLOPEN, return_value=response):
        listing = _load("anthropic").models(api_key="k-test")

    statuses = [
        listing.name_status(name)
        for name in ("claude-haiku-4-5", "claude-haiku-4-5-latest", "claude-sonnet-4-5")
    ]
    assert statuses == [NameStatus.ALSO_SERVED, NameStatus.ALSO_SERVED, NameStatus.NOT_SERVED]


def test_cohere_models_asks_for_the_chat_models_with_the_key_as_bearer_token() -> None:
    """
    Given  a Cohere key and an answer with two chat models
    When   cohere.models() is called
    Then   the chat endpoint's models are asked for with the key as bearer token, and they come
           back sorted, marked as live
    """
    response = _models_response({"models": [{"name": "command-r"}, {"name": "command-a-03-2025"}]})
    with patch(_COHERE_URLOPEN, return_value=response) as urlopen:
        listing = _load("cohere").models(api_key="k-test")

    request = urlopen.call_args.args[0]
    assert (listing.source, listing.models) == ("live", ["command-a-03-2025", "command-r"])
    assert "endpoint=chat" in request.full_url
    assert request.get_header("Authorization") == "Bearer k-test"


@pytest.mark.parametrize(
    ("name", "urlopen", "service"),
    [("anthropic", _ANTHROPIC_URLOPEN, "Anthropic"), ("cohere", _COHERE_URLOPEN, "Cohere")],
)
def test_a_refused_key_gives_the_built_in_list_with_the_reason(
    name: str, urlopen: str, service: str
) -> None:
    """
    Given  an Anthropic or Cohere key the service refuses (401)
    When   models() is called
    Then   the built-in list comes back as failed, saying the service did not accept the key
    """
    refused = urllib.error.HTTPError("u", 401, "Unauthorized", None, None)  # ty: ignore[invalid-argument-type]
    mod = _load(name)
    with patch(urlopen, side_effect=refused):
        listing = mod.models(api_key="k-wrong")

    assert (listing.source, listing.reason) == ("failed", model_list_key_refused(service))
    assert listing.models == list(mod.PROVIDER.models)


# ── models() — openai success path ───────────────────────────────────────


def test_openai_models_returns_chat_models_from_api() -> None:
    """
    Given  the OpenAI API returns a list including both chat and non-chat model IDs
    When   openai.models() is called with a key
    Then   only models matching chat prefixes come back, marked as the service's own answer
    """
    import sys  # noqa: PLC0415

    gpt4 = MagicMock()
    gpt4.id = "gpt-4o"
    gpt35 = MagicMock()
    gpt35.id = "gpt-3.5-turbo"
    non_chat = MagicMock()
    non_chat.id = "dall-e-3"

    mock_client = MagicMock()
    mock_client.models.list.return_value = [gpt4, gpt35, non_chat]
    mock_openai_mod = MagicMock()
    mock_openai_mod.OpenAI.return_value = mock_client

    with patch.dict(sys.modules, {"openai": mock_openai_mod}):
        listing = _load("openai").models(api_key="sk-test")

    assert listing.source == "live"
    assert "gpt-4o" in listing.models
    assert "gpt-3.5-turbo" in listing.models
    assert "dall-e-3" not in listing.models


# ── create() — installed providers (mocked langchain packages) ────────────


@pytest.mark.parametrize(
    ("provider_name", "package_name", "class_name"),
    [
        ("anthropic", "langchain_anthropic", "ChatAnthropic"),
        ("google", "langchain_google_genai", "ChatGoogleGenerativeAI"),
        ("cohere", "langchain_cohere", "ChatCohere"),
    ],
)
def test_installed_provider_create_returns_model_instance(
    provider_name: str,
    package_name: str,
    class_name: str,
) -> None:
    """
    Given  the provider's LangChain package is installed (mocked)
    When   create('some-model', temperature=0.2) is called
    Then   the provider-specific Chat class is instantiated with that model and temperature
    """
    import sys  # noqa: PLC0415
    from langchain_core.language_models import BaseChatModel  # noqa: PLC0415

    fake_instance = MagicMock(spec=BaseChatModel)
    fake_mod = MagicMock()
    setattr(fake_mod, class_name, MagicMock(return_value=fake_instance))

    with patch.dict(sys.modules, {package_name: fake_mod}):
        mod = _load(provider_name)
        result = mod.create("some-model", temperature=0.2, api_key="")

    chat_cls = getattr(fake_mod, class_name)
    assert chat_cls.call_args.kwargs["model"] == "some-model"
    assert chat_cls.call_args.kwargs["temperature"] == 0.2
    assert result is fake_instance


def test_anthropic_answers_keep_the_librarys_per_model_limit() -> None:
    """
    Given  Anthropic's LangChain package is installed (mocked)
    When   create('some-model', temperature=0.7) is called
    Then   no max_tokens is passed, so ChatAnthropic uses the output limit of the model
    """
    import sys  # noqa: PLC0415
    from langchain_core.language_models import BaseChatModel  # noqa: PLC0415

    fake_mod = MagicMock()
    fake_mod.ChatAnthropic = MagicMock(return_value=MagicMock(spec=BaseChatModel))

    with patch.dict(sys.modules, {"langchain_anthropic": fake_mod}):
        mod = _load("anthropic")
        mod.create("some-model", temperature=0.7, api_key="")

    assert "max_tokens" not in fake_mod.ChatAnthropic.call_args.kwargs


def test_uninstalled_openai_provider_create_raises_runtime_error() -> None:
    """
    Given  langchain-openai is not installed
    When   create() is called
    Then   RuntimeError is raised (not ImportError or SystemExit)
    """
    import sys  # noqa: PLC0415

    with patch.dict(sys.modules, {"langchain_openai": None}):
        mod = _load("openai")
        with pytest.raises(RuntimeError) as raised:
            mod.create("some-model", temperature=0.7, api_key="")

    assert raised.value.args[0].key is MessageKey.PACKAGE_NOT_INSTALLED
