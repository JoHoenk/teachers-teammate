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
