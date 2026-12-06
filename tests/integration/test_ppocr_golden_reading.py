"""Golden reading: one fixed page reads the same until ``READER_VERSION`` is bumped.

The page is drawn here, with Pillow and without a random number, so it is the same picture in
every run; its text is ASCII, because a line with umlauts and a sharp s has its own image
(``fixtures/umlaut_line.png``).  Pinned are the lines and their order, each line's confidence,
and each box's text and corners.  A change in detection, recognition, reading order or joining
fails here, because it is a ``READER_VERSION`` bump: without one, the cache keeps serving pages
read the old way.

The failure message says how to take the golden again.  The numbers belong to the pinned model
files, the pinned OpenCV build on Linux and the pinned Pillow's drawing.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys

import pytest

from teachers_teammate.domain.language import Language
from teachers_teammate.domain.local_models import READER_VERSION
from teachers_teammate.domain.page_layout import Box, PageReading
from teachers_teammate.infrastructure.ppocr.engine import PpOcrProcessor
from tests.conftest import reader_store, skip_no_reader_models

WIDTH, HEIGHT = 2480, 3508
"""An A4 page at 300 DPI: what a flatbed scan gives the reader."""

_TITLE = "Class 7b - Homework"

_BODY = (
    "Read pages 12 to 15, then write a summary.",
    "We met at 7:30 and talked for an hour.",
    "Pack my box with five dozen liquor jugs.",
    "Please bring a pencil, a ruler and your notebook.",
)

_FIELDS = ("Name: Jorg Muller", "Date: 14 November")
"""One row of two boxes: the reader joins them, with a space, into one line."""

_LAST = "Grosse und Lange: 3 Apfel, 2 Birnen."

#: The version the golden below was taken at.
GOLDEN_VERSION = 1

#: What the fixed page reads as, at :data:`GOLDEN_VERSION`: a row per line (text, confidence),
#: under it a row per box (text, the corners in page pixels, clockwise from the top-left one).
GOLDEN = """\
Class 7b - Homework | 0.9881
  Class 7b - Homework | 177 260 979 263 979 335 177 332
Read pages 12 to 15, then write a summary. | 0.9974
  Read pages 12 to 15, then write a summary. | 185 605 1077 605 1077 652 185 652
We met at 7:30 and talked for an hour. | 0.9938
  We met at 7:30 and talked for an hour. | 186 775 966 775 966 817 186 817
Pack my box with five dozen liquor jugs. | 0.9998
  Pack my box with five dozen liquor jugs. | 181 940 1002 945 1002 995 181 990
Please bring a pencil, a ruler and your notebook. | 0.9981
  Please bring a pencil, a ruler and your notebook. | 183 1113 1162 1113 1162 1160 183 1160
Name: Jorg Muller Date: 14 November | 0.9993
  Name: Jorg Muller | 181 1365 579 1362 579 1412 181 1415
  Date: 14 November | 1435 1365 1847 1365 1847 1406 1435 1406
Grosse und Lange: 3 Apfel, 2 Birnen. | 0.9961
  Grosse und Lange: 3 Apfel, 2 Birnen. | 183 1684 927 1684 927 1730 183 1730"""

CORNER_TOLERANCE = 2
"""Page pixels: OpenCV's arithmetic differs slightly between CPUs."""

CONFIDENCE_TOLERANCE = 0.005

needs_linux = pytest.mark.skipif(
    not sys.platform.startswith("linux"),
    reason="the golden's numbers are those of OpenCV on Linux",
)


def drawn_page(folder: Path) -> Path:
    """Return a drawn page: a title, four body lines, a row of two fields and a last line."""
    from PIL import Image, ImageDraw, ImageFont  # noqa: PLC0415

    picture = Image.new("RGB", (WIDTH, HEIGHT), "white")
    draw = ImageDraw.Draw(picture)
    body = ImageFont.load_default(size=44)
    draw.text((200, 250), _TITLE, font=ImageFont.load_default(size=80), fill="black")
    top = 600
    for index, line in enumerate(_BODY):
        draw.text((200, top + index * 170), line, font=body, fill="black")
    row = top + len(_BODY) * 170 + 80
    for text, x in zip(_FIELDS, (200, 1450), strict=True):
        draw.text((x, row), text, font=body, fill="black")
    draw.text((200, row + 320), _LAST, font=body, fill="black")
    path = folder / "page.png"
    picture.save(path)
    return path


def clockwise(box: Box) -> Box:
    """Return the corners from the top-left one: OpenCV's first corner flips on a level box."""
    by_x = sorted(box)
    top_left, bottom_left = sorted(by_x[:2], key=lambda corner: corner[1])
    top_right, bottom_right = sorted(by_x[2:], key=lambda corner: corner[1])
    return top_left, top_right, bottom_right, bottom_left


def rendered(reading: PageReading) -> str:
    """Return the reading in the golden's format."""
    rows = []
    for line in reading.lines:
        rows.append(f"{line.text} | {line.confidence:.4f}")
        for text, box in zip(line.box_texts, line.boxes, strict=True):
            corners = " ".join(f"{x * WIDTH:.0f} {y * HEIGHT:.0f}" for x, y in clockwise(box))
            rows.append(f"  {text} | {corners}")
    return "\n".join(rows)


def same_row(actual: str, golden: str) -> bool:
    """Return whether two rows have the same text and numbers within the tolerance."""
    text, _, numbers = actual.rpartition(" | ")
    golden_text, _, golden_numbers = golden.rpartition(" | ")
    tolerance = CORNER_TOLERANCE if text.startswith("  ") else CONFIDENCE_TOLERANCE
    expected = pytest.approx([float(n) for n in golden_numbers.split()], abs=tolerance)
    return text == golden_text and [float(n) for n in numbers.split()] == expected


def matches(actual: str, golden: str) -> bool:
    """Return whether *actual* has the golden's rows."""
    rows, golden_rows = actual.splitlines(), golden.splitlines()
    return len(rows) == len(golden_rows) and all(map(same_row, rows, golden_rows, strict=True))


def test_the_golden_reading_was_taken_at_the_current_reader_version() -> None:
    """
    Given  the golden reading and the version it was taken at
    When   READER_VERSION is bumped
    Then   this test fails until the golden is taken again (a reminder, not a guard)
    """
    assert GOLDEN_VERSION == READER_VERSION


@pytest.mark.parametrize(
    ("actual", "same"),
    [
        ("A | 0.9940\n  A | 102 198", True),
        ("A | 0.9900\n  A | 103 200", False),
        ("A | 0.9840\n  A | 100 200", False),
        ("A | 0.9900\n  B | 100 200", False),
        ("A | 0.9900", False),
    ],
    ids=["within", "corner-moved", "confidence-moved", "box-text", "box-missing"],
)
def test_a_reading_matches_the_golden_only_within_the_tolerance(actual: str, same: bool) -> None:
    """
    Given  a golden of one line with one box
    When   a reading is compared with it
    Then   only numbers within the tolerance and equal texts match
    """
    assert matches(actual, "A | 0.9900\n  A | 100 200") is same


@pytest.mark.needs_reader_models
@skip_no_reader_models
@needs_linux
def test_the_fixed_page_reads_as_the_golden_reading(tmp_path: Path) -> None:
    """
    Given  a drawn page of seven lines and the built-in reader's real model files
    When   the reader reads the page
    Then   its lines, confidence, box texts and box corners are the golden ones
    """
    reading = PpOcrProcessor(reader_store(tmp_path)).read(
        drawn_page(tmp_path), language=Language("English")
    )

    actual = rendered(reading)
    taken = Path(os.environ.get("TEST_UNDECLARED_OUTPUTS_DIR", tmp_path)) / "golden_reading.txt"
    taken.write_text(actual + "\n", encoding="utf-8")
    assert matches(actual, GOLDEN), (
        "The reader's output changed. If that is intended, bump READER_VERSION "
        "(domain/local_models.py) and GOLDEN_VERSION, then replace GOLDEN's rows with "
        f"{taken.name} (Bazel: bazel-testlogs/tests/test_ppocr_golden_reading/test.outputs/).\n"
        + actual
    )
