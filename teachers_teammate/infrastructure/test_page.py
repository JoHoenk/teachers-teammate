"""The page the speed test draws: a full A4 of printed text, drawn for this purpose.

The test measures the machine, not the answer length, so its input may be made up: a page of
printed text costs a reading model the same image tokens a handwritten page would, because the
image size sets them.  Drawing it here keeps the licence question out of the test and leaves the
rest of the test to the text engines, which send the request a run sends.

Only the drawing lives at this layer: the speed test receives ``draw_test_page`` as a callable, so
the test itself is the application's and needs no image library.
"""

from __future__ import annotations

from pathlib import Path

#: A4 in millimetres, the page the test image is drawn at.
_A4_MM = (210.0, 297.0)

#: Words the test page carries: enough that a reading model answers a full page of text, so its
#: writing rate is measured on a real answer rather than on a short one.
TEST_PAGE_WORDS = 350

#: The sentence the test page is filled with.  Printed text, so the page needs no handwriting and
#: no licence: the image size is what sets the image token count, not the content.
_PAGE_SENTENCE = (
    "The class read the chapter about the water cycle and wrote down what happens when the "
    "sun heats a lake in summer. "
)


def page_size_px(dpi: int) -> tuple[int, int]:
    """Return the pixel size of an A4 page at *dpi*."""
    width_mm, height_mm = _A4_MM
    return round(width_mm / 25.4 * dpi), round(height_mm / 25.4 * dpi)


def draw_test_page(path: Path, *, dpi: int) -> Path:
    """Draw a full A4 page of printed text at *dpi* and save it to *path*.

    The page is what a reading model is asked to read: the image size sets the image token
    count, so a page of printed text measures the same thing a handwritten page would.
    """
    from PIL import Image, ImageDraw, ImageFont  # noqa: PLC0415  # optional dependency

    width, height = page_size_px(dpi)
    image = Image.new("RGB", (width, height), color=(255, 255, 255))
    draw = ImageDraw.Draw(image)
    # 11 pt at the requested resolution, the size of a printed page's body text.
    font_size = max(8, round(11 / 72 * dpi))
    font = ImageFont.load_default(size=font_size)
    margin = round(width * 0.08)
    line_height = round(font_size * 1.6)

    words: list[str] = []
    while len(words) < TEST_PAGE_WORDS:
        words.extend(_PAGE_SENTENCE.split())
    lines: list[str] = []
    current = ""
    for word in words[:TEST_PAGE_WORDS]:
        candidate = f"{current} {word}".strip()
        if draw.textlength(candidate, font=font) > width - 2 * margin:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)

    y = margin
    for line in lines:
        if y + line_height > height - margin:
            break
        draw.text((margin, y), line, fill=(0, 0, 0), font=font)
        y += line_height
    image.save(path)
    return path
