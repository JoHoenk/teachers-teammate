"""Anthropic provider: create a ``ChatAnthropic`` BaseChatModel."""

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

PROVIDER = PROVIDERS["anthropic"]

_MODELS_URL = "https://api.anthropic.com/v1/models"
_API_VERSION = "2023-06-01"
_LIST_TIMEOUT_S = 10.0
_MAX_PAGES = 5  # 1000 models a page: far more than Anthropic offers; bounds a misbehaving answer


def _fetch_model_ids(api_key: str) -> list[str]:
    """Ask Anthropic for the Claude models it serves, newest first, as it answers them.

    A plain HTTP request, so listing needs no package beyond the one that runs the model.
    """
    ids: list[str] = []
    after = ""
    for _ in range(_MAX_PAGES):
        query = {"limit": "1000", **({"after_id": after} if after else {})}
        request = urllib.request.Request(
            f"{_MODELS_URL}?{urllib.parse.urlencode(query)}",
            headers={
                "x-api-key": api_key,
                "anthropic-version": _API_VERSION,
                "Accept": "application/json",
            },
        )
        with urllib.request.urlopen(request, timeout=_LIST_TIMEOUT_S) as response:
            page = json.load(response)
        ids += [str(entry["id"]) for entry in page.get("data", []) if entry.get("id")]
        after = str(page.get("last_id") or "")
        if not page.get("has_more") or not after:
            break
    return [model for model in dict.fromkeys(ids) if model.startswith("claude-")]


def models(*, api_key: str) -> ModelListing:
    """Return the Claude models Anthropic serves and whether the list is live."""
    return checked_listing(_fetch_model_ids, PROVIDER, service="Anthropic", api_key=api_key)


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
