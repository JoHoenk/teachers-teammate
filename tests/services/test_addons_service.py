"""Tests for the add-ons: what of them is installed, and which come with the app."""

from __future__ import annotations

from pathlib import Path

from teachers_teammate.composition import FileParts, build_app_services
from teachers_teammate.domain.install_item import InstallItem, InstallKind
from teachers_teammate.domain.name_models import NAME_MODELS
from teachers_teammate.infrastructure.model_files import ModelStore
from tests.conftest import fake_bundle
from tests.fakes.fake_ollama import FakeOllama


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
