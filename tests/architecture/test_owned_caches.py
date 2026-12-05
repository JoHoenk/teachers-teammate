"""Every in-memory cache of the app has an owner and a rule: cleared on delete, or no text.

*Delete stored results* means the school's texts are gone from this computer, not only from its
disk (``docs/architecture.md`` → "In memory").  A cache nobody clears keeps them, so a new
``lru_cache``, ``cache`` or ``self._…_cache`` fails here until it says which of the two it is: one
that *Delete stored results* empties, or one that holds nothing of a teacher's, with the reason.
``tests/services/test_stored_results.py`` deletes through the services an entry point builds and
checks that the forgotten ones are empty.
"""

from __future__ import annotations

import ast
from collections.abc import Callable
import importlib
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from teachers_teammate.application import documents
from tests._repo import package_root

#: The caches whose content is student text or personal data: *Delete stored results* empties
#: them through ``application/documents.forget_texts``.
_FORGOTTEN: tuple[str, ...] = (
    "application.check_document._align_cached",
    "application.check_document._offset_map",
    "application.merged_view._warn_dropped",
    "domain.proofreading.edit_agreement.ordered_edits",
    "domain.proofreading.word_diff.text_offsets",
    "domain.proofreading.word_diff.text_opcodes",
    "domain.proofreading.word_diff.word_diff",
    "domain.text.parse",
)

#: The caches that hold nothing of a teacher's, and why they stay.
_NO_TEXT: dict[str, str] = {
    "gui._background._get_pool": "the thread pools, which hold no text of their own",
    "infrastructure.addon_licenses._licenses": "the licence of each component the app ships",
    "infrastructure.ollama_host.own_host_names": "this computer's own host names",
    "infrastructure.subprocess_utils._provider_env_keys": (
        "the names of the variables a provider reads its key from, never a key"
    ),
    "infrastructure.wsl.windows_host_addresses": "the addresses of the Windows host behind WSL",
}

#: The caches an object keeps in an attribute whose content is student text or a document's
#: path: their owner's ``forget_results`` empties them, and the composition root hands that to
#: *Delete stored results*.
_FORGOTTEN_ATTRIBUTES: tuple[str, ...] = (
    "application.anonymization.AnonymizationService._anonymization_cache",
    "application.run._preflight.RunChecks._pdf_text_cache",
)

#: The attribute caches that hold nothing of a teacher's, and why they stay.
#: The reason the service that lists the stored results may keep it: it writes to the disk.
_RESULTS_ON_DISK = "the cache the results are written to: the folders, not a document's text"

_NO_TEXT_ATTRIBUTES: dict[str, str] = {
    "application.anonymization.AnonymizationService._anonymizer_cache": (
        "the loaded name-detection models, no document's content"
    ),
    "application.ai_resources._providers.ProviderService._model_cache": "the models each provider lists",
    "application.anonymization.CachedAnonymizer._cache": (
        "the anonymization service's own result cache, handed in; that service forgets it"
    ),
    "application.stored_results.StoredResults._cache": _RESULTS_ON_DISK,
}

#: The decorators that make a function a cache.
_CACHES = frozenset({"lru_cache", "cache"})


def _is_cache(func: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """Return whether *func* is wrapped in ``lru_cache`` or ``cache``."""
    for decorator in func.decorator_list:
        target = decorator.func if isinstance(decorator, ast.Call) else decorator
        name = target.attr if isinstance(target, ast.Attribute) else getattr(target, "id", "")
        if name in _CACHES:
            return True
    return False


def _cached_names() -> set[str]:
    """Return ``module.function`` of every cached function of the package."""
    names: set[str] = set()
    root = package_root()
    for path in sorted(root.rglob("*.py")):
        parts = path.relative_to(root).parts[:-1]
        module = ".".join((*parts, path.stem) if path.stem != "__init__" else parts)
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and _is_cache(node):
                names.add(f"{module}.{node.name}")
    return names


def _attribute_caches() -> set[str]:
    """Return ``module.Class.attribute`` of every ``self.<name>_cache`` a class of the package sets."""
    names: set[str] = set()
    root = package_root()
    for path in sorted(root.rglob("*.py")):
        parts = path.relative_to(root).parts[:-1]
        module = ".".join((*parts, path.stem) if path.stem != "__init__" else parts)
        for cls in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(cls, ast.ClassDef):
                continue
            for node in ast.walk(cls):
                targets = (
                    node.targets
                    if isinstance(node, ast.Assign)
                    else [node.target]
                    if isinstance(node, ast.AnnAssign)
                    else []
                )
                for target in targets:
                    if (
                        isinstance(target, ast.Attribute)
                        and isinstance(target.value, ast.Name)
                        and target.value.id == "self"
                        and target.attr.endswith("_cache")
                    ):
                        names.add(f"{module}.{cls.name}.{target.attr}")
    return names


def test_every_attribute_cache_is_forgotten_or_holds_no_text() -> None:
    """
    Given  every ``self.<name>_cache`` a class of the package sets
    When   the two attribute lists are compared with them
    Then   each one is either forgotten on delete or carries the reason it holds no text
    """
    found = _attribute_caches()
    listed = set(_FORGOTTEN_ATTRIBUTES) | set(_NO_TEXT_ATTRIBUTES)

    unexplained = sorted(found - listed)
    gone = sorted(listed - found)
    assert not unexplained and not gone, (
        "new attribute caches to place (add to _FORGOTTEN_ATTRIBUTES and clear them in their "
        f"owner's forget_results, or to _NO_TEXT_ATTRIBUTES with a reason): {unexplained}; "
        f"listed but no longer there: {gone}"
    )


def _resolve(name: str) -> Any:
    """Return the cached function *name* stands for, importing its module."""
    module_name, _, function = name.rpartition(".")
    module: ModuleType = importlib.import_module(f"teachers_teammate.{module_name}")
    found = getattr(module, function, None)
    if found is not None:
        return found
    for value in vars(module).values():
        if not isinstance(value, type):
            continue
        attribute = vars(value).get(function)
        if attribute is not None:
            return attribute.__func__ if isinstance(attribute, classmethod) else attribute
    raise AssertionError(f"{module_name} has no cached function {function}")


def test_every_cache_is_forgotten_or_holds_no_text() -> None:
    """
    Given  every ``lru_cache`` and ``cache`` of the package
    When   the two lists are compared with them
    Then   each one is either forgotten on delete or carries the reason it holds no text, so a
           new cache fails here instead of keeping a class's texts after a delete
    """
    found = _cached_names()
    listed = set(_FORGOTTEN) | set(_NO_TEXT)

    unexplained = sorted(found - listed)
    gone = sorted(listed - found)
    assert not unexplained and not gone, (
        f"new caches to place (add to _FORGOTTEN, or to _NO_TEXT with a reason): {unexplained}; "
        f"listed but no longer there: {gone}"
    )


def test_every_forgotten_cache_is_cleared_on_delete(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Given  a recorded call where the ``cache_clear`` of every forgotten cache was
    When   the delete path runs
    Then   exactly those caches were cleared — a listed cache that nothing clears fails here
    """
    cleared: list[str] = []
    for name in _FORGOTTEN:
        cache = _resolve(name)
        original: Callable[[], None] = cache.cache_clear

        def record(*, _name: str = name, _clear: Callable[[], None] = original) -> None:
            """Clear for real, and record that this cache was reached."""
            cleared.append(_name)
            _clear()

        monkeypatch.setattr(cache, "cache_clear", record)

    documents.forget_texts()

    assert sorted(cleared) == sorted(_FORGOTTEN)
