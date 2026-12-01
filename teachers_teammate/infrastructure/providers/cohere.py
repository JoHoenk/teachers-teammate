"""Cohere provider: create a ``ChatCohere`` BaseChatModel.

Installation
------------
pip install langchain-cohere

Authentication
--------------
The key is the one the app holds, passed in as ``api_key``: saved in Settings, or
``COHERE_API_KEY`` set before the app starts.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from langchain_core.language_models import BaseChatModel

from teachers_teammate.domain.model_listing import ModelListing
from teachers_teammate.domain.providers import PROVIDERS
from teachers_teammate.infrastructure.providers._helpers import import_guard

PROVIDER = PROVIDERS["cohere"]


def models(*, api_key: str) -> ModelListing:  # noqa: ARG001  # no list to ask
    """Return the models the app offers: Cohere has no listing the app reads."""
    return ModelListing(list(PROVIDER.models), "builtin")


def create(
    model: str,
    *,
    temperature: float,
    api_key: str,
) -> BaseChatModel:
    """Return a ``ChatCohere`` instance for *model*.

    *api_key* is the key the app holds (``""`` when it holds none).

    Args:
        model:       Cohere model name (e.g. ``"command-r-plus"``).
        temperature: Sampling temperature (0.0 = deterministic).
    """
    with import_guard("langchain-cohere"):
        from langchain_cohere import ChatCohere  # noqa: PLC0415
    return ChatCohere(model=model, temperature=temperature, cohere_api_key=api_key)
