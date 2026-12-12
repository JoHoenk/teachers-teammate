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

import json
from typing import TYPE_CHECKING
import urllib.parse
import urllib.request

if TYPE_CHECKING:
    from langchain_core.language_models import BaseChatModel

from teachers_teammate.domain.model_listing import ModelListing
from teachers_teammate.domain.providers import PROVIDERS
from teachers_teammate.infrastructure.providers._helpers import checked_listing, import_guard

PROVIDER = PROVIDERS["cohere"]

_MODELS_URL = "https://api.cohere.com/v1/models"
_LIST_TIMEOUT_S = 10.0
_MAX_PAGES = 5  # 1000 models a page: far more than Cohere offers; bounds a misbehaving answer


def _fetch_chat_names(api_key: str) -> list[str]:
    """Ask Cohere for the models that answer on its chat endpoint, sorted.

    A plain HTTP request, so listing needs no package beyond the one that runs the model.
    """
    names: set[str] = set()
    token = ""
    for _ in range(_MAX_PAGES):
        query = {
            "endpoint": "chat",
            "page_size": "1000",
            **({"page_token": token} if token else {}),
        }
        request = urllib.request.Request(
            f"{_MODELS_URL}?{urllib.parse.urlencode(query)}",
            headers={"Authorization": f"Bearer {api_key}", "Accept": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=_LIST_TIMEOUT_S) as response:
            page = json.load(response)
        names.update(str(entry["name"]) for entry in page.get("models", []) if entry.get("name"))
        token = str(page.get("next_page_token") or "")
        if not token:
            break
    return sorted(names)


def models(*, api_key: str) -> ModelListing:
    """Return the chat models Cohere serves and whether the list is live."""
    return checked_listing(_fetch_chat_names, PROVIDER, service="Cohere", api_key=api_key)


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
