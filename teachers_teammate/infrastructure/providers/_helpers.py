"""Shared helpers for provider modules.

Removes the import-guard and the reason-wording boilerplate that every API-key-based provider
would otherwise repeat verbatim.  The key is always the one the app hands over: ``""`` means the
app holds none, and nothing here reads the environment.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
import logging
import sys
import urllib.error

from ...domain.model_listing import ModelListing
from ...domain.providers import ProviderInfo
from ...exceptions import ModelListError, ProviderNotAvailableError
from ...messages import (
    Message,
    log_failure,
    model_list_empty,
    model_list_error,
    model_list_key_refused,
    model_list_no_connection,
    model_list_no_key,
    model_list_unexpected,
    package_not_installed,
)

_logger = logging.getLogger(__name__)


@contextmanager
def import_guard(package_name: str) -> Iterator[None]:
    """Convert an ``ImportError`` inside the block into a standard provider error.

    Wrap a provider's lazy LangChain import so a missing optional dependency
    surfaces as a uniform :exc:`ProviderNotAvailableError` with an install hint.
    """
    try:
        yield
    except ImportError as exc:
        installed_app = bool(getattr(sys, "frozen", False))
        raise ProviderNotAvailableError(
            package_not_installed(package_name, installed_app=installed_app)
        ) from exc


def problem_of(exc: BaseException, service: str, *, bad_request_is_key: bool = False) -> Message:
    """Return the reason for a failed model query, as a sentence the app words later.

    SDKs raise their own exception types, so the reason is read from the HTTP status when
    there is one and from the type name otherwise; anything else is reported as unexpected.
    *bad_request_is_key* reads a 400 as a refused key: asked only for its list, that is how
    Google answers a wrong key.
    """
    status = exc.code if isinstance(exc, urllib.error.HTTPError) else None
    if status is None:
        status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(getattr(exc, "response", None), "status_code", None)
    name = type(exc).__name__
    refused = (401, 403, 400) if bad_request_is_key else (401, 403)
    if status in refused or any(
        word in name for word in ("Authentication", "PermissionDenied", "Unauthenticated")
    ):
        return model_list_key_refused(service)
    if isinstance(status, int):
        return model_list_error(service, status)
    if isinstance(exc, OSError) or any(word in name for word in ("Connection", "Timeout")):
        return model_list_no_connection(service)
    return model_list_unexpected(service)


def failed_listing(
    fallback: Sequence[str], exc: BaseException, service: str, *, bad_request_is_key: bool = False
) -> ModelListing:
    """Return *fallback* as a failed listing that says why, and write the failure down."""
    problem = problem_of(exc, service, bad_request_is_key=bad_request_is_key)
    failure = ModelListError(problem)
    failure.__cause__ = exc
    log_failure(_logger, f"{service} could not list its models", failure)
    return ModelListing(list(fallback), "failed", problem)


def checked_listing(
    fetch: Callable[[str], Sequence[str]],
    provider: ProviderInfo,
    *,
    service: str,
    api_key: str,
    bad_request_is_key: bool = False,
) -> ModelListing:
    """Ask *fetch* for the models with *api_key* and say whether the answer is live.

    The provider's own models are the fallback.  No key, any error, and an empty answer all
    give that list with ``source="failed"`` and the reason, so the settings dialog never
    presents the built-in names as if the service had returned them.
    """
    key = api_key.strip()
    if not key:
        return ModelListing(list(provider.models), "failed", model_list_no_key(service))
    try:
        models = list(fetch(key))
    except Exception as exc:  # noqa: BLE001  # SDKs raise their own auth/network errors; report the reason instead
        return failed_listing(provider.models, exc, service, bad_request_is_key=bad_request_is_key)
    if not models:
        return ModelListing(list(provider.models), "failed", model_list_empty(service))
    return ModelListing(models, "live")
