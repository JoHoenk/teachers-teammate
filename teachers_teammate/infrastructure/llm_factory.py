"""LLM factory: reach an online provider's plug-in to build a chat model or to ask for its models.

Provider modules live in :mod:`teachers_teammate.infrastructure.providers` — one file per online
provider, named by its id.  Each module satisfies :class:`ProviderPlugin`: it names its
declaration (``PROVIDER = PROVIDERS["openai"]``, from :mod:`teachers_teammate.domain.providers`),
builds the vendor's chat model and answers with the models it serves.

Which providers there are is the domain's table, not this folder: adding an online one is an
entry there and a module of the same name here.  The self-hosted provider has no module; the
app talks to its server itself.
"""

from __future__ import annotations

import importlib
import logging
import re
from types import ModuleType
from typing import TYPE_CHECKING, Protocol, cast, runtime_checkable

if TYPE_CHECKING:
    from langchain_core.language_models import BaseChatModel

from ..domain.model_listing import ModelListing
from ..domain.providers import PROVIDERS, ProviderInfo, online_providers
from ..exceptions import ProviderNotAvailableError
from ..messages import (
    log_failure,
    model_list_unreadable,
    provider_not_loaded,
    unknown_provider_error,
)

_logger = logging.getLogger(__name__)

#: What a provider name may look like: it is the file name in the providers folder.
_PROVIDER_NAME = re.compile(r"[a-z][a-z0-9_]*")


@runtime_checkable
class ProviderPlugin(Protocol):
    """What one module of ``infrastructure/providers/`` offers for an online provider.

    Three members, no more: a test holds every module of the folder to this, so nothing is
    looked up with ``getattr`` and a plug-in cannot hide half its contract behind a missing
    function.  *api_key* is always the key the app holds (``""`` when it holds none).
    """

    PROVIDER: ProviderInfo
    """What the provider is and needs (:class:`~teachers_teammate.domain.providers.ProviderInfo`)."""

    def create(self, model: str, *, temperature: float, api_key: str) -> BaseChatModel:
        """Return the vendor's chat model for *model*, built at *temperature*."""
        ...

    def models(self, *, api_key: str) -> ModelListing:
        """Return the models the service serves, and whether the list is live or built in."""
        ...


def _load_provider(provider: str) -> ModuleType | None:
    """Import the module of the online *provider*, or return ``None`` when there is none.

    The one place a provider is imported.  Only an online provider's id gets here: a name with
    a dot, a slash or a leading underscore would import something that is no provider.  A
    provider whose package is not installed gives ``None`` instead of an error.
    """
    if not _PROVIDER_NAME.fullmatch(provider) or provider not in online_providers():
        return None
    try:
        return importlib.import_module(f".providers.{provider}", package=__package__)
    except ImportError:
        _logger.debug("provider '%s' is not installed", provider)
        return None


def _provider_module(provider: str) -> ProviderPlugin:
    """Return the plug-in of the online *provider*.

    Raises:
        ValueError: *provider* is no online provider (unknown, or the self-hosted one, which
            has no plug-in).
        ProviderNotAvailableError: the provider is listed, but its module cannot be imported
            (a package it needs is not installed).
    """
    available = online_providers()
    if provider not in available:
        raise ValueError(unknown_provider_error(provider, ", ".join(available)))
    module = _load_provider(provider)
    if module is None:
        raise ProviderNotAvailableError(provider_not_loaded(provider))
    return cast(ProviderPlugin, module)


def listing_of(provider: str, *, api_key: str) -> ModelListing:
    """Return the models the online *provider* serves, and where the list came from.

    A plug-in that cannot be read gives an empty failed listing; one that fails in a way it
    does not report is a bug, written down as one, and gives the provider's built-in list.
    """
    module = _load_provider(provider)
    if module is None:
        return ModelListing([], "failed", model_list_unreadable())
    try:
        return cast(ProviderPlugin, module).models(api_key=api_key)
    except Exception as exc:  # noqa: BLE001  # a plug-in may raise anything; report it as a failed listing
        log_failure(_logger, f"Could not list models for provider '{provider}'", exc)
        return ModelListing(list(PROVIDERS[provider].models), "failed", model_list_unreadable())


def build_llm(provider: str, model: str, *, temperature: float, api_key: str) -> BaseChatModel:
    """Instantiate and return a LangChain chat model via the online provider's plug-in.

    Args:
        provider:    Online provider id — a module in
                     :mod:`teachers_teammate.infrastructure.providers`.
        model:       Model name forwarded to the provider.
        temperature: Sampling temperature forwarded to the model constructor (0.0 = deterministic).
        api_key:     The key the app holds for the provider (``""`` when it holds none).

    Returns:
        A :class:`~langchain_core.language_models.BaseChatModel` ready to invoke.

    Raises:
        ValueError: *provider* is no online provider.
        ProviderNotAvailableError: The provider's package is not installed.
    """
    module = _provider_module(provider.lower())
    try:
        return module.create(model, temperature=temperature, api_key=api_key)
    except SystemExit as exc:
        raise ProviderNotAvailableError(provider_not_loaded(provider)) from exc


class LlmFactoryProviders:
    """The online services, asked through the provider modules of this folder."""

    def models(self, provider: str, *, api_key: str) -> ModelListing:
        """Return the models of *provider*, and whether the list is live or built in."""
        return listing_of(provider, api_key=api_key)
