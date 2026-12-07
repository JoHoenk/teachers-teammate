"""The run: whether it may start, the files it is given, and what happened to each.

One start over the selected files.  A window or the command line holds
:class:`RunService`: it asks :class:`RunChecks` whether a run may start and what one step needs on
its own, it lists the input folder's files and their pages, and it runs them —
:class:`RunBatch` is the run itself, one file after another.  What a run is built from is the
composition root's: :class:`RunDependencies` holds the ports it is handed, :class:`EngineJob`
says which engines one job asks for, and :class:`JobBuilder` says what one job is.  What the run
decides with them is its own (:class:`~teachers_teammate.application.run._stages.RunStages`).

The preview (:meth:`RunService.run_preview_only`) prepares the selected files' pages and reads
nothing; the task-text pass is the run's own step (:class:`TaskTextService`).  The run also owns
how a request becomes a speed sample (:class:`RunStatsCollector`, :class:`StepSampler`), so the
comparison and the speed test write their figures the way a run writes its own.
"""

from __future__ import annotations

from ._jobs import JobBuilder
from ._parts import EngineJob, RunDependencies
from ._preflight import CheckServices, RunChecks, RunPreflight
from ._samples import RunStatsCollector, StepSampler
from ._service import RunParts, RunService
from ._session import RunBatch
from ._task_text import TaskTextService

__all__ = [
    "CheckServices",
    "EngineJob",
    "JobBuilder",
    "RunBatch",
    "RunChecks",
    "RunDependencies",
    "RunParts",
    "RunPreflight",
    "RunService",
    "RunStatsCollector",
    "StepSampler",
    "TaskTextService",
]
