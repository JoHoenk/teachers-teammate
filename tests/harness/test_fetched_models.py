"""The model files of a run without Bazel: the tests find them in a folder they are pointed at."""

from __future__ import annotations

from pathlib import Path

import pytest

from teachers_teammate.domain.local_models import READER_MODELS
from teachers_teammate.infrastructure.model_files import ModelStore
from tests import conftest


def test_the_files_come_from_the_folder_the_variable_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Given  a folder laid out as the model fetch writes it, named by the variable
    When   the tests look for the reader's files, before and after one of them is gone
    Then   they find every one of them, and then none, so a walk is skipped and not half run
    """
    store = ModelStore(tmp_path)
    for model in READER_MODELS:
        store.folder(model).mkdir(parents=True)
        for file in model.files:
            (store.folder(model) / file.name).touch()
    monkeypatch.setenv(conftest.FETCHED_MODELS_ENV, str(tmp_path))

    found = conftest._model_files(conftest.READER_MODEL_ENV)

    assert set(found) == set(conftest.READER_MODEL_ENV)

    found["PPOCR_SMALL_DET_ONNX"].unlink()

    assert conftest._model_files(conftest.READER_MODEL_ENV) == {}
