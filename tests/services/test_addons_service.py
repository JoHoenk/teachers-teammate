"""Tests for the add-ons: what of them is installed, and what installing one does."""

from __future__ import annotations

from pathlib import Path

import pytest

from teachers_teammate.composition import FileParts, build_app_services
from teachers_teammate.domain.addon_packages import ADDON_LLM_CORE
from teachers_teammate.domain.install_item import InstallItem, InstallKind
from teachers_teammate.domain.local_models import PRIVACY_ADDON_ID
from teachers_teammate.domain.model_listing import ModelListing
from teachers_teammate.domain.name_models import NAME_MODELS
from teachers_teammate.infrastructure.model_files import ModelStore
from tests.conftest import fake_bundle
from tests.fakes.fake_addon_packages import FakeAddonPackages
from tests.fakes.fake_ollama import FakeOllama


def _as_listing(fake):
    """Wrap a fake that returns model names as the checked listing the service asks for."""
    return lambda provider, **kwargs: ModelListing(list(fake(provider, **kwargs)))


# ── What is installed ─────────────────────────────────────────────────────────


def test_get_installation_status_includes_langchain_packages() -> None:
    """
    Given  an add-on folder where langchain_core can be imported and langchain_openai cannot
    When   get_installation_status() is called with a langchain_packages dict
    Then   the result contains 'langchain:{key}' entries matching what the folder says
    """
    addons = build_app_services(
        files=FileParts(addons=FakeAddonPackages(imports={"langchain_core"}))
    ).addons

    status = addons.get_installation_status(
        langchain_packages={"core": "langchain_core", "openai": "langchain_openai"},
    )

    assert status[InstallItem(InstallKind.LANGCHAIN, "core")] is True
    assert status[InstallItem(InstallKind.LANGCHAIN, "openai")] is False


def test_installation_status_compares_normalised_tags() -> None:
    """
    Given  an installed model "llama3.2:latest"
    When   the installation status asks for "llama3.2" (no suffix)
    Then   it counts as installed
    """
    with FakeOllama() as server:
        server.install("llama3.2:latest")
        status = build_app_services().addons.get_installation_status(
            ollama_models=["llama3.2", "other:1b"], ollama_url=server.url
        )

    assert status[InstallItem(InstallKind.OLLAMA, "llama3.2")] is True
    assert status[InstallItem(InstallKind.OLLAMA, "other:1b")] is False


def test_installation_status_asks_the_add_on_folder_once_for_all_packages() -> None:
    """
    Given  provider and LangChain packages to check
    When   get_installation_status() is called
    Then   the folder is asked about all of them in one go, so its import caches are refreshed
           once per status
    """
    packages = FakeAddonPackages(imports={"langchain_core"})

    status = build_app_services(files=FileParts(addons=packages)).addons.get_installation_status(
        provider_modules={"mistral": "langchain_mistralai"},
        langchain_packages={"core": "langchain_core"},
    )

    assert packages.import_checks == [frozenset({"langchain_mistralai", "langchain_core"})]
    assert status[InstallItem(InstallKind.PROVIDER, "mistral")] is False
    assert status[InstallItem(InstallKind.LANGCHAIN, "core")] is True


def test_is_addon_available_asks_for_the_module_of_the_add_on() -> None:
    """
    Given  an add-on folder in which spaCy can be imported and LangChain's core cannot
    When   is_addon_available() is asked for the two add-ons
    Then   each answer is the folder's about the module the add-on provides
    """
    addons = build_app_services(files=FileParts(addons=FakeAddonPackages(imports={"spacy"}))).addons

    assert addons.is_addon_available(PRIVACY_ADDON_ID) is True
    assert addons.is_addon_available(ADDON_LLM_CORE) is False


# ── Installing ────────────────────────────────────────────────────────────────


def test_addon_packages_dir_asks_the_add_on_folder(tmp_path: Path) -> None:
    """
    Given  an add-on folder inside a temporary directory
    When   addon_packages_dir() is called
    Then   it answers with the folder's own answer, so no window builds the path itself
    """
    addons = build_app_services(files=FileParts(addons=FakeAddonPackages(packages_dir=tmp_path)))

    assert addons.addons.addon_packages_dir() == tmp_path


def test_install_addon_hands_the_add_on_to_the_add_on_folder() -> None:
    """
    Given  the add-on folder
    When   an add-on is installed
    Then   the install runs there, with the caller's log callback
    """
    packages = FakeAddonPackages()
    log = lambda _line: None  # noqa: E731

    build_app_services(files=FileParts(addons=packages)).addons.install_addon("llm_core", log)

    assert packages.installs == [("llm_core", log)]


def test_update_addons_hands_the_log_to_the_add_on_folder() -> None:
    """
    Given  the add-on folder
    When   the add-ons are updated
    Then   the install runs there, with the caller's log callback
    """
    packages = FakeAddonPackages()
    log = lambda _line: None  # noqa: E731

    build_app_services(files=FileParts(addons=packages)).addons.update_addons(log)

    assert packages.updates == [log]


def test_the_bundled_name_models_are_the_ones_the_store_carries(tmp_path: Path) -> None:
    """
    Given  an install without a model bundle (a wheel) and one that carries the German model
    When   the service is asked which name models come with the app
    Then   it answers from what is there, not from what a release bundle holds
    """
    bare = build_app_services(
        files=FileParts(models=ModelStore(tmp_path / "a", bundled_root=tmp_path / "none"))
    )
    bundle = fake_bundle(tmp_path / "bundle", [NAME_MODELS["de_core_news_sm"]])
    carrying = build_app_services(
        files=FileParts(models=ModelStore(tmp_path / "b", bundled_root=bundle))
    )

    assert bare.addons.bundled_name_models() == frozenset()
    assert carrying.addons.bundled_name_models() == {"de_core_news_sm"}
