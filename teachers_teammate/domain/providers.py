"""What the app knows about each LLM provider: one table, in one place.

The domain needs provider facts it cannot import from a plug-in module: the settings schema
accepts a provider name, ``Config`` resolves the model of a step that names none, and the rules
that decide where a step runs read the declaration.  So the facts live here, and a module in
``infrastructure/providers/`` keeps what is about talking to the vendor — the client and the
curation of its answers.
"""

from __future__ import annotations

from dataclasses import dataclass

from .data_location import DataRegion


@dataclass(frozen=True)
class AddonPackage:
    """The pip package a provider needs, and how the app finds it again."""

    #: Top-level module name the package is imported by (``langchain_openai``).
    module: str
    #: pip name without a version (``langchain-openai``).
    pip: str
    #: Version range this release was tested with (``">=0.2"``), appended to :attr:`pip`.
    version_spec: str = ""

    @property
    def requirement(self) -> str:
        """The pip requirement: the package with its version range."""
        return f"{self.pip}{self.version_spec}"


@dataclass(frozen=True)
class ProviderInfo:
    """What the app knows about one provider besides how to build its client."""

    #: Provider id: the module name in ``infrastructure/providers/`` and the value in a `Config`.
    name: str
    #: The name a teacher reads.
    display_name: str
    #: The model a run uses when the teacher names none, for every step that sends text.
    default_model: str
    #: Where the vendor says requests are processed.
    data_region: DataRegion = DataRegion.UNKNOWN
    #: Home country of the vendor, for the privacy tooltip.
    vendor_country: str = ""
    #: The provider needs an API key before it can be asked anything.
    needs_api_key: bool = False
    #: The vendor's page where a key is created.
    key_url: str = ""
    #: The environment variable the provider reads its key from.
    env_key: str = ""
    #: The provider talks to an address the teacher names (an Ollama server).
    needs_base_url: bool = False
    #: The service can be asked which models it serves.
    can_list_models: bool = False
    #: The provider runs on a server the teacher names, not at a vendor.
    self_hosted: bool = False
    #: Only its strict mode answers the review JSON schema.
    strict_json_schema: bool = False
    #: The pip package the provider needs; ``None`` when none is needed (it is self-hosted).
    package: AddonPackage | None = None
    #: Models to offer when the service cannot be asked; empty when the list is always live.
    models: tuple[str, ...] = ()


#: The model the self-hosted provider answers with when the teacher names none: the model for
#: every step that sends text, not a pick, because it runs on every computer type.  It must pass
#: the structured-output check — proofreading explains every change, which needs an answer the
#: model can be constrained to (see the ``catalog-roles`` gate record).
DEFAULT_WRITING_MODEL = "gemma4:e4b"

#: The Ollama provider's id.  Where a name is needed as a value — the settings default, the
#: setup plan's offer, an add-on's kind — it is this name; whether a provider runs on the
#: teacher's own server is asked of its declaration (:func:`is_self_hosted`), never of this name.
OLLAMA_PROVIDER = "ollama"

#: Every provider, by id; the app offers and accepts exactly these.  Adding an online one is an
#: entry here and a module of the same name in ``infrastructure/providers/``; the self-hosted
#: one has no module, because the app talks to its server itself.
PROVIDERS: dict[str, ProviderInfo] = {
    OLLAMA_PROVIDER: ProviderInfo(
        name=OLLAMA_PROVIDER,
        display_name="Ollama",
        default_model=DEFAULT_WRITING_MODEL,
        # Runs on the server at base_url (usually this computer), not at a vendor.
        self_hosted=True,
        # Cloud models run at Ollama, which does not declare where; local ones never leave.
        data_region=DataRegion.UNKNOWN,
        needs_base_url=True,
        can_list_models=True,
    ),
    "openai": ProviderInfo(
        name="openai",
        display_name="OpenAI (ChatGPT)",
        default_model="gpt-4o-mini",
        data_region=DataRegion.NON_EU,
        vendor_country="USA",
        needs_api_key=True,
        key_url="https://platform.openai.com/api-keys",
        env_key="OPENAI_API_KEY",
        can_list_models=True,
        strict_json_schema=True,
        package=AddonPackage(
            module="langchain_openai", pip="langchain-openai", version_spec=">=0.2"
        ),
        models=("gpt-4o", "gpt-4o-mini", "gpt-4-turbo", "gpt-3.5-turbo"),
    ),
    "anthropic": ProviderInfo(
        name="anthropic",
        display_name="Anthropic (Claude)",
        default_model="claude-haiku-4-5",
        data_region=DataRegion.NON_EU,
        vendor_country="USA",
        needs_api_key=True,
        key_url="https://console.anthropic.com/settings/keys",
        env_key="ANTHROPIC_API_KEY",
        can_list_models=True,
        package=AddonPackage(
            module="langchain_anthropic", pip="langchain-anthropic", version_spec=">=0.1"
        ),
        models=(
            "claude-opus-4-5",
            "claude-sonnet-4-5",
            "claude-haiku-4-5",
            "claude-3-5-sonnet-20241022",
            "claude-3-opus-20240229",
        ),
    ),
    "google": ProviderInfo(
        name="google",
        display_name="Google (Gemini)",
        default_model="gemini-2.0-flash",
        data_region=DataRegion.NON_EU,
        vendor_country="USA",
        needs_api_key=True,  # key is read from $GOOGLE_API_KEY by LangChain
        key_url="https://aistudio.google.com/apikey",
        env_key="GOOGLE_API_KEY",
        can_list_models=True,
        package=AddonPackage(
            module="langchain_google_genai", pip="langchain-google-genai", version_spec=">=2.0"
        ),
        models=(
            "gemini-2.5-pro",
            "gemini-2.5-flash",
            "gemini-2.0-flash",
            "gemini-1.5-pro",
            "gemini-1.5-flash",
        ),
    ),
    "mistral": ProviderInfo(
        name="mistral",
        display_name="Mistral",
        default_model="mistral-small-latest",
        # The global endpoint does not say where requests are processed; use "mistral_eu".
        data_region=DataRegion.UNKNOWN,
        vendor_country="France",
        needs_api_key=True,
        key_url="https://console.mistral.ai/api-keys",
        env_key="MISTRAL_API_KEY",
        can_list_models=True,
        package=AddonPackage(
            module="langchain_mistralai", pip="langchain-mistralai", version_spec=">=1.1"
        ),
        models=("mistral-large-latest", "mistral-medium-latest", "mistral-small-latest"),
    ),
    "mistral_eu": ProviderInfo(
        name="mistral_eu",
        display_name="Mistral (EU)",
        default_model="mistral-small-latest",
        # This endpoint processes requests in EU/EFTA data centres.
        data_region=DataRegion.EU,
        vendor_country="France",
        needs_api_key=True,
        key_url="https://console.mistral.ai/api-keys",
        env_key="MISTRAL_API_KEY",
        can_list_models=True,
        package=AddonPackage(
            module="langchain_mistralai", pip="langchain-mistralai", version_spec=">=1.1"
        ),
        models=("mistral-large-latest", "mistral-medium-latest", "mistral-small-latest"),
    ),
    "cohere": ProviderInfo(
        name="cohere",
        display_name="Cohere",
        default_model="command-r-plus",
        data_region=DataRegion.NON_EU,
        vendor_country="Canada",
        needs_api_key=True,
        key_url="https://dashboard.cohere.com/api-keys",
        env_key="COHERE_API_KEY",
        can_list_models=True,
        package=AddonPackage(
            module="langchain_cohere", pip="langchain-cohere", version_spec=">=0.1"
        ),
        models=(
            "command-r-plus",
            "command-r",
            "command",
            "command-light",
            "command-nightly",
        ),
    ),
}


def provider_info(provider: str) -> ProviderInfo | None:
    """Return what *provider* declares, or ``None`` when the name is no provider."""
    return PROVIDERS.get(provider)


def online_providers() -> list[str]:
    """Return the ids of the providers at a vendor, sorted: the ones with a plug-in module."""
    return sorted(name for name, info in PROVIDERS.items() if not info.self_hosted)


def is_self_hosted(provider: object) -> bool:
    """Return whether *provider* runs on a server the teacher names, not at a vendor.

    The one question the rules ask about a provider's kind: where a step's data is processed,
    which server answers for its models, whether a run waits for that server.
    """
    info = PROVIDERS.get(provider) if isinstance(provider, str) else None
    return info is not None and info.self_hosted


def default_model(provider: str) -> str:
    """Return the model a run uses for *provider* when the teacher names none.

    Raises:
        ValueError: *provider* is none of the providers.  A fallback here would answer for a
            typo with another service's model.
    """
    info = provider_info(provider)
    if info is None:
        raise ValueError(f"no default model for provider {provider!r}")
    return info.default_model


def display_name_of(provider: str, info: ProviderInfo | None) -> str:
    """Return the name a teacher reads for *provider*: what it declares, else its id."""
    return (info.display_name if info is not None else "") or provider
