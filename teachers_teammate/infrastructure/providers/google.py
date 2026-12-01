"""Google Gemini provider: create a ``ChatGoogleGenerativeAI`` BaseChatModel.

Installation
------------
pip install langchain-google-genai

Authentication
--------------
The key is the one the app holds, passed in as ``api_key``: saved in Settings, or
``GOOGLE_API_KEY`` set before the app starts.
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
from teachers_teammate.infrastructure.providers._helpers import (
    checked_listing,
    import_guard,
)

_MODELS_URL = "https://generativelanguage.googleapis.com/v1beta/models"
_LIST_TIMEOUT_S = 10.0
_MAX_PAGES = 5  # 1000 models a page: far more than Google offers; bounds a misbehaving answer

PROVIDER = PROVIDERS["google"]


def _fetch_gemini_names(api_key: str) -> list[str]:
    """Ask Google for the Gemini models that can generate text (all pages, sorted).

    A plain HTTP request: the LangChain package has no "list models" call, and the SDK it
    installs differs from version to version (``google-generativeai``, then
    ``google-ai-generativelanguage``, now ``google-genai``), so none of them can be relied on.
    The key travels in a header, never in the URL.
    """
    names: set[str] = set()
    page_token = ""
    for _ in range(_MAX_PAGES):
        query = {"pageSize": "1000", **({"pageToken": page_token} if page_token else {})}
        request = urllib.request.Request(
            f"{_MODELS_URL}?{urllib.parse.urlencode(query)}",
            headers={"x-goog-api-key": api_key, "Accept": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=_LIST_TIMEOUT_S) as response:
            page = json.load(response)
        for entry in page.get("models", []):
            name = str(entry["name"]).removeprefix("models/")
            if "gemini" in name and "generateContent" in entry.get(
                "supportedGenerationMethods", []
            ):
                names.add(name)
        page_token = str(page.get("nextPageToken") or "")
        if not page_token:
            break
    return sorted(names)


def models(*, api_key: str) -> ModelListing:
    """Return Gemini model names from the Google API and whether the list is live."""
    return checked_listing(
        _fetch_gemini_names, PROVIDER, service="Google", api_key=api_key, bad_request_is_key=True
    )


def create(
    model: str,
    *,
    temperature: float,
    api_key: str,
) -> BaseChatModel:
    """Return a ``ChatGoogleGenerativeAI`` instance for *model*.

    *api_key* is the key the app holds (``""`` when it holds none).

    Args:
        model:       Gemini model name (e.g. ``"gemini-2.0-flash"``).
        temperature: Sampling temperature (0.0 = deterministic).
    """
    with import_guard("langchain-google-genai"):
        from langchain_google_genai import ChatGoogleGenerativeAI  # noqa: PLC0415
    return ChatGoogleGenerativeAI(model=model, temperature=temperature, google_api_key=api_key)
