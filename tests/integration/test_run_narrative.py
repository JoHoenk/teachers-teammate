"""What a run says: its lines, in the order it says them, held to the byte.

The command line prints these lines and the window's run log writes them, both from the same
wording, so one golden holds what a teacher sees and what a run that stopped can be read as
afterwards.
"""

from __future__ import annotations

import re
from pathlib import Path
from unittest.mock import patch

import pytest

from teachers_teammate.application.documents import source_id_of
from teachers_teammate.application.run import RunBatch
from teachers_teammate.domain.run_events import (
    FileStarted,
    FirstToken,
    QueueReading,
    ReadingDone,
    StepStarted,
    Waiting,
)
from teachers_teammate.domain.setting_values import PreprocessMethod
from teachers_teammate.exceptions import OCRError
from teachers_teammate.messages import detail
from tests.conftest import make_config, pipeline_dependencies
from tests.fakes.fake_reader import mock_reader
from tests.fakes.recorded_events import RecordedEvents


def _place_image(input_dir: Path, name: str) -> Path:
    """Write a test PNG into *input_dir* and return its path."""
    from PIL import Image, ImageDraw, ImageFont  # noqa: PLC0415

    img = Image.new("RGB", (400, 120), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.text((20, 30), "Hello World", fill=(0, 0, 0), font=ImageFont.load_default(size=48))
    path = input_dir / name
    img.save(path)
    return path


def _said(config, files: list[Path], tmp_path: Path) -> tuple[str, ...]:
    """Return the lines a run over *files* says, in order, as ``level: line``.

    A run's folders are this test's own, so the temporary one is spoken as ``<tmp>``.
    """
    events = RecordedEvents()
    RunBatch(
        config,
        files,
        dependencies=pipeline_dependencies(tmp_path, events=events),
    ).run()
    return tuple(f"{line.level}: {_plain(line.text, tmp_path)}" for line in events.lines())


def _plain(line: str, tmp_path: Path) -> str:
    """Return *line* with this test's folders spoken as ``<tmp>`` and ``<root>``."""
    return re.sub(
        r"Storage root: .* \((.*)\)$",
        r"Storage root: <root> (\1)",
        line.replace(str(tmp_path), "<tmp>"),
    )


def _config(tmp_path: Path):
    """Return the settings of the two runs below: one reader, a review that has no proofreading."""
    return make_config(
        tmp_path,
        ocr_engine="ppocr",
        correction_enabled=False,
        evaluation_enabled=True,
        docx_enabled=False,
        preprocess_method=PreprocessMethod.NONE,
    )


@pytest.mark.use_case("Batch_OCR_Processing")
def test_the_narrative_of_a_run_over_two_files(tmp_path: Path) -> None:
    """
    Given  two images, the second of which the reader cannot read
    When   a run over both is made
    Then   it says exactly these lines, in this order
    """
    cfg = _config(tmp_path)
    first = _place_image(cfg.input_dir, "a.png")
    second = _place_image(cfg.input_dir, "b.png")
    reader = mock_reader()
    reader.process_image.side_effect = ["hello world", OCRError(detail("model crashed"))]

    with patch("teachers_teammate.composition.PpOcrProcessor", return_value=reader):
        said = _said(cfg, [first, second], tmp_path)

    assert said == GOLDEN_TWO_FILES


@pytest.mark.use_case("Batch_OCR_Processing")
def test_the_narrative_of_a_run_that_reads_a_stored_step(tmp_path: Path) -> None:
    """
    Given  a file whose reading a run already stored
    When   a run over it is made again
    Then   it says the stored reading instead of reading it, in exactly these lines
    """
    cfg = _config(tmp_path)
    page = _place_image(cfg.input_dir, "a.png")
    reader = mock_reader()
    reader.process_image.side_effect = ["hello world"] * 4

    with patch("teachers_teammate.composition.PpOcrProcessor", return_value=reader):
        _said(cfg, [page], tmp_path)
        said = _said(cfg, [page], tmp_path)

    assert said == GOLDEN_STORED_READING


@pytest.mark.use_case("Batch_OCR_Processing")
def test_the_narrative_names_the_storage_root_it_resolved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Given  the folder the app keeps its results in, named relative to where it is started
    When   a run over one image is made
    Then   its first line names that folder by the absolute path the run writes to
    """
    cfg = _config(tmp_path)
    page = _place_image(cfg.input_dir, "a.png")
    reader = mock_reader()
    reader.process_image.side_effect = ["hello world"]
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TEACHERS_TEAMMATE_TMPDIR", "relative-root")
    events = RecordedEvents()

    with patch("teachers_teammate.composition.PpOcrProcessor", return_value=reader):
        RunBatch(
            cfg,
            [page],
            dependencies=pipeline_dependencies(tmp_path, events=events),
        ).run()

    assert events.lines()[0].text == (
        f"Storage root: {(tmp_path / 'relative-root').resolve()} (override)"
    )


@pytest.mark.use_case("Batch_OCR_Processing")
def test_every_event_about_a_file_carries_the_runs_one_id_for_it(tmp_path: Path) -> None:
    """
    Given  a run over one image
    When   it says what it says about that file
    Then   each event a row is keyed by carries the id the queue and the store key it by
    """
    cfg = _config(tmp_path)
    page = _place_image(cfg.input_dir, "a.png")
    reader = mock_reader()
    reader.process_image.side_effect = ["hello world"]
    events = RecordedEvents()

    with patch("teachers_teammate.composition.PpOcrProcessor", return_value=reader):
        RunBatch(cfg, [page], dependencies=pipeline_dependencies(tmp_path, events=events)).run()

    about_the_file = [
        event
        for event in events.events
        if isinstance(
            event, (QueueReading, FileStarted, StepStarted, ReadingDone, Waiting, FirstToken)
        )
        and event.file is not None
    ]

    assert about_the_file
    assert {event.source_id for event in about_the_file} == {source_id_of(page)}


#: What a run over one saved and one failed file says, line by line, with its level.
GOLDEN_TWO_FILES: tuple[str, ...] = (
    "status: Storage root: <root> (override)",
    "status: ================================================================",
    "status: Teacher's Teammate",
    "status: ================================================================",
    "status:   OCR engine    : Built-in reader (PP-OCRv6 small)",
    "status:   Preprocess    : none",
    "status:   Language      : English",
    "status:   Ollama URL    : http://127.0.0.1:11434",
    "status:   Input         : <tmp>/input",
    "status:   Output        : <tmp>/output",
    "status:   Recursive     : False",
    "status:   Debug         : False",
    "status:   Correction    : disabled",
    "status:   Evaluation    : ollama / gemma4:e4b",
    "status:   DOCX output   : disabled",
    "status:   Text files    : disabled",
    "status: ================================================================",
    "warning: WARNING: Evaluation requires correction; disabling evaluation.",
    "status: Found 2 file(s) to process.\n",
    "status: [1/2] Processing: a.png",
    "status:        → Preprocessing...",
    "status:        → Preprocessing applied no steps",
    "status:        → Running OCR...",
    "status:        → OCR done (1 page(s))",
    "status:        → Saved: results cached (no output files)",
    "status: [2/2] Processing: b.png",
    "status:        → Preprocessing...",
    "status:        → Preprocessing applied no steps",
    "status:        → Running OCR...",
    "status: ",
    "status: ================================================================",
    "status: Done: 1 succeeded, 1 failed.",
    "status: Failed files:",
    "status:   - b.png",
    "status: ================================================================",
)

#: What a run says whose file was read by an earlier run.
GOLDEN_STORED_READING: tuple[str, ...] = (
    "status: Storage root: <root> (override)",
    "status: ================================================================",
    "status: Teacher's Teammate",
    "status: ================================================================",
    "status:   OCR engine    : Built-in reader (PP-OCRv6 small)",
    "status:   Preprocess    : none",
    "status:   Language      : English",
    "status:   Ollama URL    : http://127.0.0.1:11434",
    "status:   Input         : <tmp>/input",
    "status:   Output        : <tmp>/output",
    "status:   Recursive     : False",
    "status:   Debug         : False",
    "status:   Correction    : disabled",
    "status:   Evaluation    : ollama / gemma4:e4b",
    "status:   DOCX output   : disabled",
    "status:   Text files    : disabled",
    "status: ================================================================",
    "warning: WARNING: Evaluation requires correction; disabling evaluation.",
    "status: Found 1 file(s) to process.\n",
    "status: [1/1] Processing: a.png",
    "status:        → Using cached OCR output",
    "status:        → Saved: results cached (no output files)",
    "status: ",
    "status: ================================================================",
    "status: Done: 1 succeeded, 0 failed.",
    "status: ================================================================",
)
