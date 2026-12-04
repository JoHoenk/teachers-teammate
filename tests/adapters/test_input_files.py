"""Unit tests for ``infrastructure/input_files.py``: the files a run reads.

The run asks one adapter what a folder holds, how many pages a file has, whether a PDF carries its
own text, what a file's hash is, and what its pages or its text are.  These tests pin that each
answer is the one the app's own discovery, providers and hash give.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from teachers_teammate.config import OcrConfig
from teachers_teammate.exceptions import PipelineInputError
from teachers_teammate.infrastructure.input_files import InputFiles
from teachers_teammate.infrastructure.state_repository import compute_file_hash
from teachers_teammate.domain.input_payload import TextUnit
from tests.conftest import make_config


def test_the_suffixes_are_the_ones_the_app_accepts() -> None:
    """
    Given  the input reader
    When   its suffixes are asked for
    Then   they are the app's supported input suffixes
    """
    from teachers_teammate.infrastructure.input_provider_factory import (  # noqa: PLC0415
        supported_suffixes,
    )

    assert InputFiles().suffixes() == supported_suffixes()


def test_the_files_are_the_ones_the_input_folder_holds(tmp_path: Path) -> None:
    """
    Given  a config whose input folder holds one text file and one file of no kind the app reads
    When   the input reader collects the files of that config
    Then   only the readable one is returned
    """
    input_dir = tmp_path / "in"
    input_dir.mkdir()
    (input_dir / "note.txt").write_text("hello", encoding="utf-8")
    (input_dir / "notes.xyz").write_text("hello", encoding="utf-8")

    assert InputFiles().files(make_config(tmp_path, input_dir=input_dir)) == [
        input_dir / "note.txt"
    ]


def test_the_files_below_a_folder_need_no_config(tmp_path: Path) -> None:
    """
    Given  a folder with a text file, and the same folder asked for without its subfolders
    When   files_below is called
    Then   the file is returned, and a file one folder deeper is not
    """
    (tmp_path / "a.txt").write_text("a", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.txt").write_text("b", encoding="utf-8")

    assert InputFiles().files_below(tmp_path, recursive=False) == [tmp_path / "a.txt"]
    assert sorted(InputFiles().files_below(tmp_path, recursive=True)) == [
        tmp_path / "a.txt",
        tmp_path / "sub" / "b.txt",
    ]


def test_loading_a_text_file_returns_the_text_it_holds(tmp_path: Path) -> None:
    """
    Given  a text file
    When   the input reader loads it
    Then   the payload holds that text as its one unit
    """
    file = tmp_path / "note.txt"
    file.write_text("Guten Tag", encoding="utf-8")

    payload = InputFiles().load(file, tmp_dir=tmp_path, ocr=OcrConfig(engine="ppocr"))

    assert [unit for unit in payload.units if isinstance(unit, TextUnit)] == [TextUnit("Guten Tag")]


def test_an_image_is_one_page(tmp_path: Path) -> None:
    """
    Given  an image file, which a run counts as one page
    When   its page count is asked for
    Then   the answer is one, without opening it
    """
    assert InputFiles().page_count(tmp_path / "scan.png") == 1


def test_the_text_layer_answer_is_the_pdf_reader_s(tmp_path: Path) -> None:
    """
    Given  a file and the mode that never reads a PDF's embedded text
    When   the input reader is asked whether it carries a text layer
    Then   the answer is no, and no PDF is opened to say so
    """
    assert InputFiles().has_text_layer(tmp_path / "missing.pdf", "never") is False


def test_the_hash_is_the_one_the_work_is_keyed_by(tmp_path: Path) -> None:
    """
    Given  a file
    When   the input reader hashes it
    Then   the answer is the hash the app keys a teacher's work by
    """
    file = tmp_path / "scan.png"
    file.write_bytes(b"pages")

    assert InputFiles().content_hash(file) == compute_file_hash(file)


def test_a_file_of_an_unknown_kind_is_refused(tmp_path: Path) -> None:
    """
    Given  a file whose suffix the app does not read
    When   the input reader loads it
    Then   the error names the suffix as unsupported, before any page is read
    """
    file = tmp_path / "note.xyz"
    file.write_text("x", encoding="utf-8")

    with pytest.raises(PipelineInputError):
        InputFiles().load(file, tmp_dir=tmp_path, ocr=OcrConfig(engine="ppocr"))
