"""Anthropic provider: create a ``ChatAnthropic`` BaseChatModel."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from langchain_core.language_models import BaseChatModel

from teachers_teammate.domain.model_listing import ModelListing
from teachers_teammate.domain.providers import PROVIDERS
from teachers_teammate.infrastructure.providers._helpers import import_guard

PROVIDER = PROVIDERS["anthropic"]


def models(*, api_key: str) -> ModelListing:  # noqa: ARG001  # no list to ask
    """Return the models the app offers: Anthropic has no public listing API."""
    return ModelListing(list(PROVIDER.models), "builtin")


def create(
    model: str,
    *,
    temperature: float,
    api_key: str,
) -> BaseChatModel:
    """Return a ``ChatAnthropic`` instance for *model*.

    *api_key* is the key the app holds (``""`` when it holds none).

    No ``max_tokens`` is passed: ``ChatAnthropic`` takes each model's own output limit.
    """
    with import_guard("langchain-anthropic"):
        from langchain_anthropic import ChatAnthropic  # noqa: PLC0415
    return ChatAnthropic(
        model=model,
        temperature=temperature,
        api_key=api_key,
    )
