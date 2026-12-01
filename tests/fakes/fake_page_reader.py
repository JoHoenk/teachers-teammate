"""A page reader and a page preparer for the tests, in the engines' place.

A run hands every prepared page to a *PageReader*; a test hands this one instead, and the run
reads the texts it was given.  What the engine would answer is scripted here: the texts, page by
page, the lines the texts stand on, and the failure of an engine that cannot read a page.  The
preparer leaves every page as it is and records the recipe it was asked with.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from teachers_teammate.domain.page_layout import PageReading, ReadLine
from teachers_teammate.domain.page_preparation import PreparationRecipe, PreparedPage


@dataclass
class FakePageReader:
    """Answers each page with the next of *texts*, and records what it was asked.

    A run that reads more pages than it was given texts reads them as the last one.  *lines* are
    the lines every page stands on, so a test of the places gives the ones it drew.  *error* is
    raised instead of answering — on every page, or from *error_on* on.  *on_read* runs before
    each page is answered, which is how a test presses "Stop now" while the pages are read.
    """

    texts: Sequence[str] = ("extracted text",)
    lines: Sequence[ReadLine] = ()
    error: Exception | None = None
    error_on: int | None = None
    """The page, counting from 1, the engine starts failing on; ``None`` for every page."""
    on_read: Callable[[Path], None] | None = None
    calls: list[tuple[Path, str]] = field(default_factory=list)
    """Every page asked for, with the language it was to be read as, in the order asked."""

    def read(self, image: Path, *, language: str) -> PageReading:
        """Return the page's text and the lines it stands on; see the class."""
        self.calls.append((image, language))
        if self.on_read is not None:
            self.on_read(image)
        if self.error is not None and (self.error_on is None or len(self.calls) >= self.error_on):
            raise self.error
        index = min(len(self.calls) - 1, len(self.texts) - 1)
        return PageReading(text=self.texts[index], lines=tuple(self.lines))

    @property
    def pages_read(self) -> list[Path]:
        """The pages asked for, in the order they were asked."""
        return [image for image, _language in self.calls]


@dataclass
class FakePagePreparer:
    """Leaves every page as it is, with *steps* as the steps it says it ran."""

    steps: tuple[str, ...] = ()
    calls: list[tuple[Path, PreparationRecipe]] = field(default_factory=list)
    """Every page asked for, with the recipe it was to be prepared by, in the order asked."""

    def prepare(self, image: Path, recipe: PreparationRecipe) -> PreparedPage:
        """Return *image* unchanged, with the scripted steps."""
        self.calls.append((image, recipe))
        return PreparedPage(path=image, steps=self.steps)
