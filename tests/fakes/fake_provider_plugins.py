"""The online AI services, answering a scripted model list instead of asking a vendor."""

from __future__ import annotations

from collections.abc import Callable

from teachers_teammate.application.ports import ProviderPlugins
from teachers_teammate.domain.model_listing import ModelListing


class FakeProviderPlugins:
    """Answers each provider with *listing*, and records ``(provider, api_key)`` per ask."""

    def __init__(self, listing: Callable[..., ModelListing] | None = None) -> None:
        self._listing = listing or (lambda *_args, **_kwargs: ModelListing([], "builtin"))
        self.asked: list[tuple[str, str]] = []

    def models(self, provider: str, *, api_key: str) -> ModelListing:
        """Return the scripted listing for *provider*."""
        self.asked.append((provider, api_key))
        return self._listing(provider, api_key=api_key)


def as_provider_plugins(plugins: FakeProviderPlugins) -> ProviderPlugins:
    """Return *plugins* as the port, so the type checker holds it to it."""
    return plugins
