"""The build tool that lays the wheel's model files out, and its refusal of a file off its pin."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from teachers_teammate.domain.local_models import MODEL_MARKER, ModelFile, model_folder
from tools.build import place_models


def _sources(tmp_path: Path) -> list[Path]:
    """Write every bundled file at its pinned size (not its pinned content) and name them."""
    paths = []
    for index, (_, file) in enumerate(place_models.bundled_files()):
        path = tmp_path / "in" / f"{index}-{file.name}"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x" * file.size)
        paths.append(path)
    return paths


def test_a_file_that_is_its_pin_passes_the_check(tmp_path: Path) -> None:
    """
    Given  a file and a pin made from its size and SHA-256
    When   the file is checked
    Then   nothing is raised
    """
    path = tmp_path / "inference.onnx"
    path.write_bytes(b"model")
    pin = ModelFile("inference.onnx", 5, hashlib.sha256(b"model").hexdigest())

    place_models.check(path, pin)


def test_a_wrong_number_of_files_is_refused(tmp_path: Path) -> None:
    """
    Given  one file fewer than the bundled models pin
    When   the files are placed
    Then   the build stops and says how many it expected
    """
    sources = _sources(tmp_path)[:-1]

    with pytest.raises(SystemExit, match=f"expected {len(sources) + 1} model files"):
        place_models.place(tmp_path / "out", sources)


def test_a_file_of_the_wrong_size_is_refused(tmp_path: Path) -> None:
    """
    Given  a download one byte longer than its pin
    When   the files are placed
    Then   the build stops and names the file and both sizes
    """
    sources = _sources(tmp_path)
    sources[0].write_bytes(sources[0].read_bytes() + b"x")
    _, file = place_models.bundled_files()[0]

    with pytest.raises(SystemExit, match=f"{file.size + 1} bytes, the pin says {file.size}"):
        place_models.place(tmp_path / "out", sources)


def test_a_file_with_the_wrong_digest_is_refused(tmp_path: Path) -> None:
    """
    Given  a download of the pinned size whose content is not the pinned file
    When   the files are placed
    Then   the build stops and names the SHA-256 it found and the one pinned
    """
    sources = _sources(tmp_path)
    _, file = place_models.bundled_files()[0]

    with pytest.raises(SystemExit, match=f"the pin says {file.sha256}"):
        place_models.place(tmp_path / "out", sources)


def test_files_that_match_their_pins_are_laid_out_with_a_marker_per_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Given  every file at its pinned size and digest
    When   the files are placed
    Then   each lands under its model's folder and each folder holds the revision as its marker
    """
    sources = _sources(tmp_path)
    monkeypatch.setattr(place_models, "check", lambda path, file: None)

    place_models.place(tmp_path / "out", sources)

    for model in place_models.bundled_models():
        folder = tmp_path / "out" / model_folder(model)
        assert (folder / MODEL_MARKER).read_text(encoding="utf-8") == model.revision
        for file in model.files:
            assert (folder / file.name).is_file()
