"""What an input file is read into: its pages, or the text that replaces reading them.

The suffixes the app accepts and what reads each one live here, with the payload an input
provider answers; a provider, a run and the settings all ask this one table.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from ..messages import Message

#: What reads each input suffix: ``"pdf"``, ``"image"`` or ``"text"``.
INPUT_KINDS: dict[str, str] = {
    ".pdf": "pdf",
    ".png": "image",
    ".jpg": "image",
    ".jpeg": "image",
    ".txt": "text",
}

#: Every input suffix the app accepts, and so every one a provider is built for.
SUPPORTED_SUFFIXES: frozenset[str] = frozenset(INPUT_KINDS)


@dataclass(frozen=True)
class ImageUnit:
    """One page of a scan, as the file the provider rendered or found."""

    path: Path


@dataclass(frozen=True)
class TextUnit:
    """Text that replaces text recognition: a text file, or a PDF's embedded text."""

    text: str


#: What an input provider reads a document into.
InputUnit = ImageUnit | TextUnit


#: Where a payload's text units come from: a plain text file or a PDF's embedded text.
TextOrigin = Literal["file", "pdf_text_layer"]


@dataclass(frozen=True)
class InputPayload:
    """Provider output: ingestion units plus optional source image for document preview."""

    units: tuple[InputUnit, ...]
    source_image: Path | None = None
    text_origin: TextOrigin | None = None
    """Set when the units hold text that replaces OCR; ``None`` for image payloads."""
    text_layer_note: Message | None = None
    """For a PDF that fell back to OCR: why its text layer was not used (for the status log)."""
    page_images: tuple[Path, ...] = ()
    """Every page rendered for the scan, in page order, when the units are not images.

    A PDF whose text layer is used has no image units, but the teacher still wants to see its
    pages next to the text.  Empty for a payload whose units are the pages themselves.
    """
