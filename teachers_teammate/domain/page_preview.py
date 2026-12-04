"""What a preview shows: the page as it was, and the page as the preparation left it.

A teacher looks at one page before a run reads a whole folder, so that the method they chose can be
judged on the page in front of them.  Both images and the steps that made the second one are one
value; nothing here reads or writes a file.
"""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple


class PreparedPreview(NamedTuple):
    """The two images a preview shows, and what the preparation did to the page."""

    original: Path
    """The page as it was scanned or rendered."""
    preprocessed: Path
    """The same page after the automatic preparation."""
    steps: tuple[str, ...]
    """What the preparation did, in the order the teacher reads it."""
