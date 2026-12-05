"""What every stage of one file shares: the events, the stop, the cache and the language.

A stage takes these once and then only what it does itself.  It raises
:class:`~teachers_teammate.application.run._results.Stopped` when the teacher
pressed "Stop now", and a :class:`~teachers_teammate.exceptions.StageError` when it could not do
its work.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
import threading

from ...domain.run_events import Events, StepSource, StepStarted
from ...domain.stages import ProgressStage
from ...exceptions import StageError, StageErrorKind, stop_requested
from ...messages import Message, message_of
from ._freshness import CacheReconciliationService
from ._samples import StepSampler


def stage_error(
    sentence: Callable[[Message], Message], exc: BaseException, kind: StageErrorKind
) -> StageError:
    """Return the :class:`StageError` that says *sentence* about *exc*, of *kind*."""
    return StageError(sentence(message_of(exc)), kind=kind)


@dataclass(frozen=True)
class StageShared:
    """The parts of one file's processing that every stage asks for."""

    sampler: StepSampler
    cache_service: CacheReconciliationService
    language: str
    events: Events
    stop_event: threading.Event | None = None

    def notify(self, file: Path, stage: ProgressStage) -> None:
        """Say that *stage* of *file* has started, run now."""
        self.events(StepStarted(step=stage, source=StepSource.RUN, file=file))

    def stopping(self) -> bool:
        """Whether the teacher pressed "Stop now" (the other Stop only keeps new files away)."""
        return stop_requested(self.stop_event)
