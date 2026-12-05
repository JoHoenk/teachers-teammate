"""The one way into the results a run stores: a cache per output folder.

A run asks for the cache of the folder it writes into and gets it created; a reader asks for that
folder's documents and gets nothing created, so a queue refresh never writes.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from teachers_teammate.infrastructure.preview_image_store import PreviewImageStore
from teachers_teammate.infrastructure.result_cache import ResultFolders
from teachers_teammate.infrastructure.state_repository import StateRepository
from teachers_teammate.infrastructure.storage_root import resolve_artifact_dir


@pytest.fixture(autouse=True)
def _under_the_tests_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep every cache this file asks for under the test's folder."""
    monkeypatch.setenv("TEACHERS_TEAMMATE_TMPDIR", str(tmp_path))


def test_a_run_gets_the_cache_of_its_output_folder_created(tmp_path: Path) -> None:
    """
    Given  an output folder nothing has been written to yet
    When   a run asks for that folder's cache
    Then   the folder the intermediate images go to is there, beside the records of documents
    """
    cache = ResultFolders(documents=StateRepository, pages=PreviewImageStore).for_output(
        tmp_path / "out", debug=False
    )

    assert cache.folder == resolve_artifact_dir(tmp_path / "out")
    assert cache.folder.is_dir()


def test_a_read_of_an_output_folder_creates_nothing(tmp_path: Path) -> None:
    """
    Given  a queue refresh over an output folder that does not exist yet
    When   the reader asks for that folder's documents and the state of one file
    Then   no folder is created and the file reads as nothing stored, so a read writes nothing
    """
    source = tmp_path / "essay.txt"
    source.write_text("hello", encoding="utf-8")

    documents = ResultFolders(documents=StateRepository, pages=PreviewImageStore).documents_of(
        tmp_path / "out"
    )

    assert documents.load_valid(source) is None
    assert not (tmp_path / "out").exists()
    assert not resolve_artifact_dir(tmp_path / "out").exists()
