"""Where the app keeps what it can make again, and what selected that place.

Pure data: a folder and the name of the policy that chose it, so the run's banner and the log say
where a teacher's stored results are before anything is read.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class StorageRoot:
    """Writable storage root plus the source that selected it."""

    path: Path
    source: str
    """``"override"``, ``"platform"``, … — the candidate policy that answered."""


@dataclass(frozen=True)
class StoredSummary:
    """How much the app keeps for earlier runs."""

    documents: int
    """The documents that have a stored result."""
    bytes_taken: int
    """The space their files take, in bytes."""
