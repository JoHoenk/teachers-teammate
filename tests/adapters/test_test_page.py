"""Unit tests for teachers_teammate.infrastructure.test_page."""

from __future__ import annotations

from pathlib import Path

from teachers_teammate.infrastructure.test_page import (
    TEST_PAGE_WORDS,
    draw_test_page,
    page_size_px,
)


def test_page_size_px_is_a4_at_the_requested_resolution() -> None:
    """
    Given  a resolution of 300 DPI
    When   page_size_px() is called
    Then   the size is an A4 page in pixels
    """
    assert page_size_px(300) == (2480, 3508)


def test_draw_test_page_writes_a_page_of_the_requested_size(tmp_path: Path) -> None:
    """
    Given  a directory to draw in
    When   draw_test_page() is called at 100 DPI
    Then   the file exists and has the pixel size of an A4 page at that resolution
    """
    from PIL import Image  # noqa: PLC0415

    drawn = draw_test_page(tmp_path / "page.png", dpi=100)

    with Image.open(drawn) as image:
        assert image.size == page_size_px(100)


def test_draw_test_page_fills_the_page_with_printed_text(tmp_path: Path) -> None:
    """
    Given  a directory to draw in
    When   draw_test_page() is called
    Then   the page carries the test's words, not the white of an empty sheet
    """
    from PIL import Image  # noqa: PLC0415

    drawn = draw_test_page(tmp_path / "page.png", dpi=100)

    with Image.open(drawn) as image:
        grey = image.convert("L")
        dark = sum(grey.histogram()[:128])

    assert TEST_PAGE_WORDS > 0
    # A page of body text inks a few percent of the sheet; a blank one inks nothing.
    assert dark > 0.005 * grey.width * grey.height
