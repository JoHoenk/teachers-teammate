"""OpenAI provider: create a ``ChatOpenAI`` BaseChatModel."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from langchain_core.language_models import BaseChatModel

from teachers_teammate.domain.model_listing import ModelListing
from teachers_teammate.domain.providers import PROVIDERS
from teachers_teammate.infrastructure.providers._helpers import (
    checked_listing,
    import_guard,
)

PROVIDER = PROVIDERS["openai"]

#: The model ids the vendor serves for chat, not for embeddings or images.
_CHAT_PREFIXES = ("gpt-", "o1", "o3", "o4", "chatgpt-")


def _fetch_chat_ids(api_key: str) -> list[str]:
    # optional dep; lazy import to avoid startup ImportError when not installed
    from openai import OpenAI  # noqa: PLC0415

    all_ids = [m.id for m in OpenAI(api_key=api_key).models.list()]
    return sorted(m for m in all_ids if any(m.startswith(p) for p in _CHAT_PREFIXES))


def models(*, api_key: str) -> ModelListing:
    """Return chat-capable model IDs from the OpenAI API and whether the list is live."""
    return checked_listing(_fetch_chat_ids, PROVIDER, service="OpenAI", api_key=api_key)


def create(
    model: str,
    *,
    temperature: float,
    api_key: str,
) -> BaseChatModel:
    """Return a ``ChatOpenAI`` instance for *model*.

    *api_key* is the key the app holds (``""`` when it holds none).
    """
    with import_guard("langchain-openai"):
        from langchain_openai import ChatOpenAI  # noqa: PLC0415
    return ChatOpenAI(model=model, temperature=temperature, api_key=api_key)
