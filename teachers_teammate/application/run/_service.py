"""The run as the app asks for it: may it start, run these files, count what is going.

:class:`RunService` is what a window or the command line holds: the files a folder holds and how
many pages each has, the run itself (:class:`~teachers_teammate.application.run._session.RunBatch`),
the preview of the prepared pages, and the count *Delete stored results* waits for.  Whether a run
may start is :class:`~teachers_teammate.application.run._preflight.RunChecks`' answer: the window
and the command line ask it before they start anything, and the run asks it again as it starts,
so both entry points meet the same refusal.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterator, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
import logging
from pathlib import Path
import threading

from ...config import Config
from ...domain.requirements import RequirementIssue
from ...domain.run_summary import KeepAwakeState, RunSummary
from ...messages import Message, log_failure, run_not_ready
from ..model_recommendations import ModelRecommendationService
from ..ports import InputReader, KeepAwake, ProgressCallbacks, Reporter
from ._parts import RunDependencies
from ._preflight import RunChecks
from ._session import RunBatch

_logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RunParts:
    """The parts of this process a run starts from: the files, the stores, the builder."""

    #: The files a run reads, and every stage it runs: the run is given its ports once.
    run: Callable[..., RunDependencies]
    """Builds what one run is handed: its stores, its ports and the builder of its stages."""
    #: The files of a folder, their suffixes and their pages: asked before a run starts.
    reader: InputReader
    #: Held around a run only (see run_selected); ``None`` where this computer has no way to be
    #: asked, a fake in tests, the platform's own here.
    keep_awake: KeepAwake | None
    #: What the system's power tools show while a run holds the computer awake.
    keep_awake_reason: str
    #: Whether this computer runs on battery power; ``None`` without a readable battery.
    on_battery: Callable[[], bool | None]
    #: The requirements a run meets before it starts, asked again here so a run that the window
    #: or the command line waved through is refused the same way.
    checks: RunChecks
    #: How the app words an unmet requirement: the sentence the window's dialog shows too.
    issue_words: Callable[[RequirementIssue], str]


class RunService:
    """The run: the files it is given, the summary it leaves, and the lock around it."""

    def __init__(
        self,
        *,
        parts: RunParts,
        recommendations: ModelRecommendationService,
    ) -> None:
        self._parts = parts
        self._reader = parts.reader
        self._recommendations = recommendations
        # How many runs this process is running right now: 0 unless one is inside its call.
        self._runs_going = 0
        self._runs_lock = threading.Lock()

    def busy(self) -> bool:
        """Return whether a run is going in this process.

        The stored results and the settings that delete them ask this: a run is writing the
        files they would remove.  A comparison counts too (:meth:`running`).
        """
        with self._runs_lock:
            return self._runs_going > 0

    @contextmanager
    def running(self) -> Iterator[None]:
        """Count the caller as a run for as long as the block lasts.

        Whatever writes the stored results counts, not only :meth:`run_selected`: a
        comparison writes into the same folders.
        """
        with self._runs_lock:
            self._runs_going += 1
        try:
            yield
        finally:
            with self._runs_lock:
                self._runs_going -= 1

    def run_selected(
        self,
        config: Config,
        files: Sequence[Path],
        *,
        config_file: Path | None = None,
        stop_event: threading.Event | None = None,
        stop_after_file_event: threading.Event | None = None,
        reporter: Reporter,
        progress: ProgressCallbacks | None = None,
        battery_warning: str = "",
    ) -> RunSummary:
        """Run *files* and return what happened to each.

        The run processes exactly the files it is given, in that order: the queue the teacher
        sees and the files that are read are one list.

        The computer is kept awake for the whole run unless ``config.keep_awake`` is off.
        *stop_event* stops at once (the Ollama request being made is cancelled);
        *stop_after_file_event* lets the file being processed finish and starts no other.  The
        *reporter* is where the run's lines and warnings go: a run has no line of its own.

        A run that an unmet requirement stops starts nothing: no folder is made, no client is
        built and the computer is not kept awake.
        """
        with self.running():
            refusal = self._refusal(config, files)
            if refusal is not None:
                reporter.error(str(refusal))
                return RunSummary(error=refusal)
            # Off means nothing is asked of the system: neither held nor available, as on a
            # platform without a tool.
            ask = self._parts.keep_awake if config.keep_awake else None
            hold = ask(self._parts.keep_awake_reason) if ask is not None else nullcontext(False)
            with hold as held:
                awake = KeepAwakeState(
                    enabled=config.keep_awake,
                    held=held,
                    available=ask is not None,
                    on_battery=self._parts.on_battery(),
                )
                if progress is not None and progress.on_keep_awake is not None:
                    progress.on_keep_awake(awake)
                dependencies = replace(
                    self._parts.run(reporter=reporter),
                    hardware=self._recommendations.resolve_hardware_profile(
                        config.hardware_profile, config.ollama_url
                    ),
                    keep_awake=awake,
                    battery_warning=battery_warning,
                )
                return RunBatch(
                    config,
                    files,
                    stop_event=stop_event,
                    stop_after_file_event=stop_after_file_event,
                    config_file=config_file,
                    dependencies=dependencies,
                    progress=progress,
                ).run()

    def _refusal(self, config: Config, files: Sequence[Path]) -> Message | None:
        """Return why a run may not start, or ``None`` when every requirement is met.

        The same check the window and the command line make, asked again as the run starts: a
        settings change between the two answers, or an entry point that checked nothing, must not
        end in a half-run.  Only a blocker refuses — free memory and the question about the
        teacher's work stay with the caller, which can offer to go on.  The server snapshot
        the app holds answers where it can; it is asked again when it is out of date or lists
        no model.  A check that fails itself refuses nothing, as in the window: the run reports
        the real problem.
        """
        if not files:
            # A run over no file says so itself, without asking a server or a key first.
            return None
        try:
            blocker = self._parts.checks.check_run_preflight(
                config, files=files, for_run=False
            ).blocker
        except Exception as exc:  # noqa: BLE001  # a broken check blocks nothing; the run reports
            log_failure(_logger, "The check before the run failed", exc)
            return None
        if blocker is None:
            return None
        stage, issue = blocker
        return run_not_ready(self._parts.issue_words(issue), stage=stage)

    def run_preview_only(
        self,
        config: Config,
        files: Sequence[Path],
        *,
        reporter: Reporter,
        stop_event: threading.Event | None = None,
    ) -> RunSummary:
        """Prepare *files* and return what happened to each; nothing is read or proofread."""
        with self.running():
            return RunBatch(
                config,
                files,
                stop_event=stop_event,
                dependencies=self._parts.run(reporter=reporter),
            ).run_preview_only()

    def collect_input_files(self, config: Config) -> list[Path]:
        """Return supported source files for the current config."""
        return self._reader.files(config)

    def list_supported_suffixes(self) -> frozenset[str]:
        """Return input file suffixes accepted by the pipeline."""
        return self._reader.suffixes()

    def collect_input_files_from_dir(self, input_dir: Path, recursive: bool) -> list[Path]:
        """Collect supported input files without a full Config (for partial GUI state)."""
        return self._reader.files_below(input_dir, recursive=recursive)

    def page_counts(self, files: Collection[Path]) -> dict[str, int]:
        """Return how many pages each of *files* has, keyed by resolved path.

        An image or a text file is one page, a PDF as many as it has, and a file that cannot be
        read counts as one: the figure feeds a time estimate, which must not fail over a file
        the run itself will report.  Opens PDFs: call it from a background thread.
        """
        return {str(file.resolve()): self._reader.page_count(file) or 1 for file in files}
