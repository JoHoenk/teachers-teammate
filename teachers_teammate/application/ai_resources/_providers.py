"""The LLM providers: what each one is and what it needs.

One place answers "which providers are there, has this one its package and its key".  The models a
provider offers are :mod:`._models`; where a provider processes the text is Privacy's answer.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

from ...domain.providers import (
    PROVIDERS,
    ProviderInfo,
    default_model,
    display_name_of,
    provider_info,
)
from ..ports import Credentials


class ProviderService:
    """Answers what each LLM provider is and needs, and which of its packages is installed."""

    def __init__(
        self,
        *,
        credentials: Credentials,
        importable: Callable[[Iterable[str]], frozenset[str]],
    ) -> None:
        self._credentials = credentials
        # Which of these modules can be imported: the add-ons folder answers, so a package
        # installed while the app runs is found at once.
        self._importable = importable

    # ── the providers ─────────────────────────────────────────────────────────

    def list_providers(self) -> list[str]:
        """Return the available LLM providers: the domain's table, sorted."""
        return sorted(PROVIDERS)

    def get_provider_info(self, provider: str) -> ProviderInfo | None:
        """Return what *provider* declares, or ``None`` when the name is no provider."""
        return provider_info(provider)

    def display_name(self, provider: str) -> str:
        """Return the name a teacher reads for *provider* (its id when it declares none)."""
        return display_name_of(provider, self.get_provider_info(provider))

    def env_key(self, provider: str) -> str:
        """Return the environment variable *provider* reads its key from (``""`` = none)."""
        info = self.get_provider_info(provider)
        return info.env_key if info is not None else ""

    def provider_needs_key(self, provider: str) -> bool:
        """Return whether *provider* cannot answer without an API key."""
        info = self.get_provider_info(provider)
        return info is not None and info.needs_api_key

    def key_page(self, env_key: str) -> str:
        """Return the page where a key for *env_key* is created (``""`` when nobody says)."""
        for provider in self.list_providers():
            if self.env_key(provider) == env_key:
                info = self.get_provider_info(provider)
                if info is not None and info.key_url:
                    return info.key_url
        return ""

    def package_services(self, pip: str) -> list[str]:
        """Return the names of the services that need the package *pip* (Mistral and EU share one)."""
        return [
            self.display_name(provider)
            for provider in self.list_providers()
            if (info := self.get_provider_info(provider)) is not None
            and info.package is not None
            and info.package.pip == pip
        ]

    def provider_key_missing(self, provider: str) -> bool:
        """Return whether *provider* needs an API key the app has none of.

        Without it the service cannot be asked for its models, so the GUI says "no key"
        instead of starting a request that is certain to fail.
        """
        return self.provider_needs_key(provider) and not self._credentials.key_for(provider)

    def default_model(self, provider: str) -> str:
        """Return the model a run uses for *provider* when the teacher names none."""
        return default_model(provider)

    def effective_model(self, provider: str, model: str) -> str:
        """Return the model a run uses: an empty *model* means the provider's default."""
        return model.strip() or self.default_model(provider)

    def list_provider_packages(self) -> dict[str, tuple[str, str]]:
        """Return ``{provider: (importable module, pip name)}`` for every provider package.

        Providers that share one package (Mistral global and EU) appear once, under the
        first of them, so an install list does not offer the same package twice.
        """
        packages: dict[str, tuple[str, str]] = {}
        seen: set[str] = set()
        for provider in self.list_providers():
            info = self.get_provider_info(provider)
            if info is None or info.package is None or info.package.pip in seen:
                continue
            seen.add(info.package.pip)
            packages[provider] = (info.package.module, info.package.pip)
        return packages

    def missing_provider_package(self, provider: str) -> str | None:
        """Return the pip name of the package *provider* needs but is not installed, else ``None``."""
        info = self.get_provider_info(provider)
        if info is None or info.package is None:
            return None
        if info.package.module in self._importable((info.package.module,)):
            return None
        return info.package.pip
