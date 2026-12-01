"""Mistral AI provider (EU endpoint): requests are processed in EU/EFTA data centres.

Same package, API key and model names as the ``mistral`` provider; only the endpoint
differs.  Mistral bills the regional endpoint at a surcharge, and only some models and
features are served there (no Batch, Agents or Files API).  Account and billing metadata
may still be handled outside the EU; only the processing of requests is regional.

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

PROVIDER = PROVIDERS["mistral_eu"]


def models(*, api_key: str) -> ModelListing:
    """Return the chat models this endpoint serves and whether the list is live."""
    return common.chat_models(common.EU_BASE_URL, PROVIDER, api_key=api_key)


def create(
    model: str,
    *,
    temperature: float,
    api_key: str,
) -> BaseChatModel:
    """Return a ``ChatMistralAI`` instance for *model* using the EU endpoint.

    Args:
        model:       Mistral model name (e.g. ``"mistral-small-latest"``).
        temperature: Sampling temperature (0.0 = deterministic).
        api_key:     The key the app holds (``""`` when it holds none).
    """
    return common.create_chat_model(model, temperature, common.EU_BASE_URL, api_key)
