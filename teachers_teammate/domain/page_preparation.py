"""How a page is prepared before it is read, and what the preparation left.

The settings say which method the teacher chose and which engine reads the page; the preparation
turns that recipe into the file the reader gets, and says what it did to it.  Both are values: a
preparer is asked for one page and answers with the page, never with a cache or a folder.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .setting_values import PreprocessMethod


@dataclass(frozen=True)
class PreparationRecipe:
    """What the settings ask of the preparation: the method, and the engine it prepares for."""

    method: PreprocessMethod
    """``auto`` looks at the page and acts only where it needs it; ``none`` lets it stand."""
    engine: str
    """An :class:`~.data_location.OcrEngine`, whose page models the automatic method uses."""


@dataclass(frozen=True)
class PreparedPage:
    """The page as the reader gets it, and what the preparation did to it."""

    path: Path
    """The file to read: the prepared page, or the page itself when no step ran."""
    steps: tuple[str, ...] = ()
    """The steps that ran, in the order the teacher reads them; empty when none did."""
