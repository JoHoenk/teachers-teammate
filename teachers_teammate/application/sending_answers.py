"""The "don't ask again" answers before a run that sends content away from this computer.

Ticking "Don't ask again" remembers the answer for exactly those settings, keyed by the data
flow's fingerprint (``DataFlow.fingerprint``).  This service is the one place that reads and
changes those answers, so the question, the list in Settings → Privacy and the reset agree.
A write that fails is written down and dropped: a forgotten answer only means the app asks once
more, which is the safe direction.
"""

from __future__ import annotations

from collections.abc import Iterable
import logging

from ..domain.data_location import DataFlow
from ..messages import log_failure
from .ports import SendingAnswers

_logger = logging.getLogger(__name__)


class SendingAnswersService:
    """Reads and changes the remembered answers through the *SendingAnswers* port."""

    def __init__(self, store: SendingAnswers) -> None:
        self._store = store

    def fingerprints(self) -> set[str]:
        """Return the fingerprints of the remembered answers."""
        return set(self._store.remembered_fingerprints())

    def remember(self, flow: DataFlow) -> None:
        """Stop asking about *flow* (its steps that leave the computer, exactly)."""
        self.add([flow.fingerprint])

    def add(self, fingerprints: Iterable[str]) -> bool:
        """Remember *fingerprints* beside the answers kept; return whether they were kept."""
        return self._write(self.fingerprints() | set(fingerprints))

    def keep_only(self, fingerprints: Iterable[str]) -> None:
        """Forget every remembered answer whose fingerprint is not in *fingerprints*."""
        keep = set(fingerprints)
        self._write({fp for fp in self.fingerprints() if fp in keep})

    def forget_all(self) -> None:
        """Forget every remembered answer: the question comes back before the next such run."""
        self._write(set())

    def _write(self, fingerprints: set[str]) -> bool:
        """Keep *fingerprints*; return whether they were kept."""
        try:
            self._store.keep_fingerprints(fingerprints)
        except OSError as exc:
            log_failure(_logger, "The sending answers could not be saved", exc)
            return False
        return True
