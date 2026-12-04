"""One output file: the texts it is written from, its notation, and where it goes.

A run and an export write the same file through the same value: the teacher opens a Word document
or reads a text file, and both carry what the view holds — their transcription, their corrections
and the review as it was stored.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from .formatted_text import TextFormat

if TYPE_CHECKING:
    from pathlib import Path

    from .proofreading.review import CorrectionReview
    from .task_text import Segment

WORD = "word"
"""The Word document a teacher opens: the table or the comments layout."""

TEXT = "text"
"""The plain text file a teacher reads: the transcription, or the anonymized one."""

OutputKind = Literal["word", "text"]


@dataclass(frozen=True)
class OutputDocument:
    """What one output file says, and where it is written."""

    transcription: str
    """The document's text in its notation."""
    path: Path
    """The file to write; its folder exists, or is created."""
    title: str
    """The document's heading: the source file's name without its suffix."""
    text_format: TextFormat
    """Notation of :attr:`transcription` and :attr:`corrected`."""
    kind: OutputKind = WORD
    """Whether this is the Word document or the text file."""
    corrected: str | None = None
    """The proofread text, or ``None`` when it was not proofread."""
    labels_language: str = ""
    """Language of the Word file's headings and column titles (empty: English)."""
    layout: str = "table"
    """The Word layout: ``"table"`` (three columns) or ``"comments"`` (changes as comments)."""
    review: CorrectionReview | None = None
    """The explanations and unclear expressions of the proofreading; ``None`` without a review."""
    task: tuple[Segment, ...] = ()
    """Where the printed text stands in the plain *corrected*; empty when nothing is left alone."""
    source_image: Path | None = None
    """The page shown beside the text, or ``None`` for a document without one."""
