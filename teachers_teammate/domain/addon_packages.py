"""Which add-ons exist, and which packages each one installs."""

from __future__ import annotations

from collections.abc import Mapping
import re
from types import MappingProxyType

from .local_models import PRIVACY_ADDON_ID
from .providers import PROVIDERS, AddonPackage, provider_info

#: The add-on every LangChain provider builds on, which no provider module declares.
ADDON_LLM_CORE = "llm_core"


#: An add-on of a provider package is ``llm_<provider>``, the provider that first needs it.
_LLM_ADDON_PREFIX = "llm_"


def _llm_addons() -> dict[str, AddonPackage]:
    """Return ``{add-on id: package}`` for every provider package, one entry per package.

    Read from the providers themselves: a new provider brings its add-on with it, and the ones
    that share a package (Mistral and Mistral (EU)) are installed once, under the first of them.
    """
    addons: dict[str, AddonPackage] = {}
    seen: set[str] = set()
    for provider in sorted(PROVIDERS):
        info = provider_info(provider)
        if info is None or info.package is None or info.package.pip in seen:
            continue
        seen.add(info.package.pip)
        addons[f"{_LLM_ADDON_PREFIX}{info.name}"] = info.package
    return addons


_LLM_ADDONS: dict[str, AddonPackage] = _llm_addons()


ADDON_PACKAGES: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        PRIVACY_ADDON_ID: ("spacy>=3.7",),
        # LangChain packages — not bundled by PyInstaller; installed at runtime via Add-ons.
        ADDON_LLM_CORE: ("langchain-core>=1.4.7",),
        **{addon: (package.requirement,) for addon, package in _LLM_ADDONS.items()},
    }
)


# Top-level module name used to check importability for each addon — and the prefix of the
# sys.modules entries evicted after an install, so that find_spec() probes the folder again.
ADDON_CHECK_MODULE: Mapping[str, str] = MappingProxyType(
    {
        PRIVACY_ADDON_ID: "spacy",
        ADDON_LLM_CORE: "langchain_core",
        **{addon: package.module for addon, package in _LLM_ADDONS.items()},
    }
)


def addon_requirements() -> dict[str, list[str]]:
    """Return the pip requirements of every add-on, by add-on name (a copy)."""
    return {addon: list(packages) for addon, packages in ADDON_PACKAGES.items()}


def requirement_name(requirement: str) -> str:
    """Return the normalised package name of a pip *requirement* (``spacy>=3.7`` → ``spacy``)."""
    return normalise(re.split(r"[<>=!~\[;,\s]", requirement, maxsplit=1)[0])


def addon_package_names() -> list[str]:
    """Return the normalised name of every package an add-on installs, without its version."""
    return [
        requirement_name(requirement)
        for packages in ADDON_PACKAGES.values()
        for requirement in packages
    ]


def normalise(name: str) -> str:
    """Return *name* in PEP 503 form (``Nvidia_ML.py`` → ``nvidia-ml-py``)."""
    return re.sub(r"[-_.]+", "-", name).lower()


def addon_module(addon: str) -> str:
    """Return the top-level module *addon* provides (``privacy`` → ``spacy``)."""
    return ADDON_CHECK_MODULE[addon]
