"""Mistral AI provider (global endpoint): create a ``ChatMistralAI`` BaseChatModel.

Mistral does not say where requests to this endpoint are processed.  To keep processing in
the EU use the ``mistral_eu`` provider, which uses the same key and models.

Installation
------------
pip install langchain-mistralai

Authentication
--------------
The key is the one the app holds, passed in as ``api_key``: saved in Settings, or
``MISTRAL_API_KEY`` set before the app starts.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from langchain_core.language_models import BaseChatModel

from teachers_teammate.domain.model_listing import ModelListing
from teachers_teammate.domain.providers import PROVIDERS
from teachers_teammate.infrastructure.providers import _mistral_common as common

PROVIDER = PROVIDERS["mistral"]


def models(*, api_key: str) -> ModelListing:
    """Return the chat models this endpoint serves and whether the list is live."""
    return common.chat_models(common.GLOBAL_BASE_URL, PROVIDER, api_key=api_key)


def create(
    model: str,
    *,
    temperature: float,
    api_key: str,
) -> BaseChatModel:
    """Return a ``ChatMistralAI`` instance for *model* using the global endpoint.

    Args:
        model:       Mistral model name (e.g. ``"mistral-small-latest"``).
        temperature: Sampling temperature (0.0 = deterministic).
        api_key:     The key the app holds (``""`` when it holds none).
    """
    return common.create_chat_model(model, temperature, common.GLOBAL_BASE_URL, api_key)
