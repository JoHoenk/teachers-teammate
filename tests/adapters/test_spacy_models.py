"""Tests for the name-detection models spaCy loads: which the store holds, and where they load from."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from teachers_teammate.domain.name_models import NAME_MODELS
from teachers_teammate.exceptions import ModelMissingError
from teachers_teammate.infrastructure.model_files import ModelStore
from teachers_teammate.infrastructure.spacy_models import SpacyModels
from teachers_teammate.messages import MessageKey


def _store(tmp_path: Path, *installed: str) -> ModelStore:
    """Return a store whose download folder holds *installed*, in their model folder."""
    root = tmp_path / "models"
    for name in installed:
        folder = root / NAME_MODELS[name].repo / NAME_MODELS[name].revision
        folder.mkdir(parents=True)
        (folder / ".verified").write_text(NAME_MODELS[name].revision, encoding="utf-8")
        (folder / "meta.json").write_text("{}", encoding="utf-8")
    return ModelStore(root=root, bundled_root=tmp_path / "nothing")


def test_the_models_the_store_holds_are_the_installed_ones(tmp_path: Path) -> None:
    """
    Given  a store that holds German and English, and spaCy nowhere
    When   the models are asked which are installed
    Then   exactly those two are named, sorted
    """
    models = SpacyModels(_store(tmp_path, "en_core_web_sm", "de_core_news_sm"))

    assert models.installed() == ["de_core_news_sm", "en_core_web_sm"]


def test_a_model_the_store_lacks_is_not_installed(tmp_path: Path) -> None:
    """
    Given  a store that holds one model
    When   the models are asked which are installed
    Then   the French model is not among them
    """
    models = SpacyModels(_store(tmp_path, "en_core_web_sm"))

    assert "fr_core_news_sm" not in models.installed()


def test_a_pipeline_loads_from_the_folder_the_store_keeps_it_in(tmp_path: Path) -> None:
    """
    Given  a store that holds the English and the multilingual model
    When   the two pipelines are loaded
    Then   spaCy is asked for their folders, not for model names
    """
    store = _store(tmp_path, "en_core_web_sm", "xx_ent_wiki_sm")
    spacy = MagicMock()
    spacy.load.side_effect = lambda folder: f"pipeline of {Path(folder).parent.name}"

    with patch.dict(sys.modules, {"spacy": spacy}):
        primary, secondary = SpacyModels(store).load("en_core_web_sm", "xx_ent_wiki_sm")

    assert primary == "pipeline of en_core_web_sm"
    assert secondary == "pipeline of xx_ent_wiki_sm"
    spacy.load.assert_any_call(store.folder_of(NAME_MODELS["en_core_web_sm"]))


def test_a_model_that_is_not_there_is_a_missing_model(tmp_path: Path) -> None:
    """
    Given  a store without the French model
    When   it is loaded
    Then   a ModelMissingError is raised and spaCy loads nothing
    """
    spacy = MagicMock()

    with patch.dict(sys.modules, {"spacy": spacy}):
        with pytest.raises(ModelMissingError):
            SpacyModels(_store(tmp_path)).load("fr_core_news_sm", None)

    spacy.load.assert_not_called()


def test_no_secondary_model_loads_one_pipeline(tmp_path: Path) -> None:
    """
    Given  a store that holds the English model
    When   only one pipeline is asked for
    Then   the second is None, and spaCy loaded one model
    """
    spacy = MagicMock()

    with patch.dict(sys.modules, {"spacy": spacy}):
        primary, secondary = SpacyModels(_store(tmp_path, "en_core_web_sm")).load(
            "en_core_web_sm", None
        )

    assert primary is spacy.load.return_value
    assert secondary is None
    assert spacy.load.call_count == 1


def _pip_installed(folder: Path, name: str) -> Path:
    """Leave *name* in *folder* as pip unpacked it for an earlier version of the app."""
    model = folder / NAME_MODELS[name].archive_root
    model.mkdir(parents=True)
    (model / "meta.json").write_text("{}", encoding="utf-8")
    return model


def test_a_model_pip_installed_earlier_is_used_without_a_download(tmp_path: Path) -> None:
    """
    Given  a French model in the add-on folder, where an earlier version installed it
    When   the installed models are asked for and it is loaded
    Then   it counts as installed and spaCy loads that folder
    """
    packages = tmp_path / "packages"
    model = _pip_installed(packages, "fr_core_news_sm")
    store = ModelStore(tmp_path / "models", bundled_root=tmp_path / "nothing", pip_root=packages)
    names = SpacyModels(store)
    spacy = MagicMock(spec=["load", "prefer_gpu"])

    with patch.dict(sys.modules, {"spacy": spacy}):
        names.load("fr_core_news_sm", None)

    assert names.installed() == ["fr_core_news_sm"]
    spacy.load.assert_called_once_with(model)


def test_a_missing_model_says_where_to_download_it(tmp_path: Path) -> None:
    """
    Given  a store without the French model
    When   it is loaded
    Then   the message is the missing name model's, not the app's missing files
    """
    with patch.dict(sys.modules, {"spacy": MagicMock(spec=["load", "prefer_gpu"])}):
        with pytest.raises(ModelMissingError) as raised:
            SpacyModels(_store(tmp_path)).load("fr_core_news_sm", None)

    assert raised.value.args[0].key is MessageKey.NAME_MODEL_MISSING
