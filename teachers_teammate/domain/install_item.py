"""What a teacher downloads, named by a kind and a name.

The Add-ons page, the install round, the Setup Assistant and the fixes that lead to them name
the same things: a name-detection model and an Ollama model.  One type for both, so a box, a
step of the round and a status answer carry the same name instead of a string put together in
one place and taken apart in another.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from .providers import OLLAMA_PROVIDER


class InstallKind(StrEnum):
    """The kinds of item the add-ons vocabulary knows."""

    SPACY = "spacy"
    """A name-detection model."""

    OLLAMA = OLLAMA_PROVIDER
    """A model on the Ollama server."""


@dataclass(frozen=True, order=True)
class InstallItem:
    """One thing on the install list: which kind, and which one of that kind."""

    kind: InstallKind
    name: str = ""

    def __str__(self) -> str:
        return self.key

    @property
    def key(self) -> str:
        """Return the item as one string: the kind, and the name when there is one."""
        return f"{self.kind}:{self.name}" if self.name else str(self.kind)
