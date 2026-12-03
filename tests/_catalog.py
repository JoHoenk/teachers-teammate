"""The model catalog with one model's facts changed, for a test of what the app reads from it."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from typing import Any
from unittest.mock import patch

from teachers_teammate.domain import model_catalog


@contextmanager
def catalog_patched(tag: str, **facts: Any) -> Iterator[None]:
    """Give the catalog model *tag* other *facts* for the body's duration."""
    assert model_catalog.find_spec(tag) is not None, tag
    catalog = tuple(
        replace(spec, **facts) if spec.tag == tag else spec for spec in model_catalog.OLLAMA_CATALOG
    )
    with patch.object(model_catalog, "OLLAMA_CATALOG", catalog):
        yield
