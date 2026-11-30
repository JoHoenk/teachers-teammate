"""The remembered "don't ask again" answers, in memory: a test reads and plants them here."""

from __future__ import annotations

from collections.abc import Iterable


class FakeSendingAnswers:
    """A ``SendingAnswers`` store whose fingerprints live in a set."""

    def __init__(self, fingerprints: Iterable[str] = ()) -> None:
        #: What is kept, as the file would hold it.
        self.fingerprints: set[str] = set(fingerprints)

    def remembered_fingerprints(self) -> frozenset[str]:
        """Return what is kept."""
        return frozenset(self.fingerprints)

    def keep_fingerprints(self, fingerprints: Iterable[str]) -> None:
        """Keep exactly *fingerprints*."""
        self.fingerprints = set(fingerprints) - {""}
