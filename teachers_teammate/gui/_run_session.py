"""What a run of the main window is doing, as one object.

The window shows a run, the Check tab shows the same run, and a controller asks about it
instead of reading a dozen attributes off the window.  Qt-free, so the state a run goes
through is tested without a window.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from ..config import Config
from ..domain.model_tags import short_model_name
from ..domain.performance_estimate import TimeRange
from ..domain.providers import is_self_hosted
from ..domain.run_summary import FileOutcome
from ..domain.stages import ProgressStage
from ..texts import check as check_text
from ._run_status import RunPace, RunProgress


class StopStage(Enum):
    """Where the two-step Stop button is: the first click finishes the document being
    processed, the second stops at once."""

    IDLE = "idle"
    RUNNING = "running"
    AFTER_FILE = "after_file"
    NOW = "now"


#: How often the bar and the time left follow the clock while a run is going.
PROGRESS_TICK_MS = 1000
#: Steps of the bar once it follows the time of the run.
PROGRESS_RESOLUTION = 1000

#: What the progress line says while a step of the run's file is on.
_STAGE_PROGRESS_LABEL = {
    ProgressStage.PREPROCESSING: check_text.PROGRESS_PREPROCESSING,
    ProgressStage.OCR: check_text.PROGRESS_OCR,
    ProgressStage.CORRECTION: check_text.PROGRESS_CORRECTING,
}

#: What the Check tab's run strip says while a step of the run's file is on.
_RUN_STEP_TEXT = {
    ProgressStage.PREPROCESSING: check_text.RUN_PREPARING,
    ProgressStage.OCR: check_text.RUN_READING,
    ProgressStage.CORRECTION: "",  # empty: the strip names the proofreading model
}


@dataclass
class RunSession:
    """One run, from its first document to the closing message."""

    stop_stage: StopStage = StopStage.IDLE
    """Where the two-step Stop button is."""

    progress_base: str = ""
    """The progress text without the time left and the "stopping" note."""

    pace: RunPace = field(default_factory=RunPace)
    """How fast the run goes and how much of it is left."""

    snapshot: RunProgress = field(default_factory=RunProgress)
    """Where the run is at the last tick: the bar and the Check strip both read this."""

    pages: dict[str, int] = field(default_factory=dict)
    """Pages of the files of the current run, by source id; filled in the background."""

    time_driven: bool = False
    """The bar follows the time of the run instead of counting files."""

    source_ids: list[str] = field(default_factory=list)
    """The documents of the running batch, in queue order."""

    pending: set[str] = field(default_factory=set)
    """The documents whose own result has not arrived yet."""

    current: str = ""
    """The document the run is working on right now, or ``""``."""

    model: str = ""
    """The model that proofreads, for the Check tab's run strip (``""``: no proofreading)."""

    step: str = ""
    """What the run does with the current document, as the strip says it."""

    file_label: str = ""
    """``"[3/12] essay.pdf"``: the file the run is on, for the progress line."""

    stage_step: str = ""
    stage_label: str = ""
    """What the running stage says about itself, which a wait note replaces."""

    wait_shown: bool = False
    """Whether the strip and the progress line carry a note about the server's wait."""

    waits_for_ollama: bool = False
    """Whether the run's proofreading waits for an Ollama server, so its clock starts at the
    first token instead of at the request."""

    pace_waits_for_first_token: bool = False
    """Whether the pace is holding its clock for that first token."""

    steps_per_file: int = 1
    """How many steps of the bar one file has: reading, and proofreading when it runs."""

    file_steps_done: int = 0
    """How many steps of the current file are over: 1 once its reading is."""

    from_check: bool = False
    """A run was asked for in the Check tab: the tab stays when the run starts."""

    names: list[str] = field(default_factory=list)
    ocr_times: list[float] = field(default_factory=list)
    correction_times: list[float] = field(default_factory=list)
    """What each finished file is called and how long its stages took, for the chart."""

    def start(self, config: Config, source_ids: list[str]) -> None:
        """Begin a run over *source_ids*, taken with *config*."""
        self.source_ids = list(source_ids)
        self.pending = set(source_ids)
        self.current = ""
        self.model = (
            short_model_name(config.proofreading.effective_model)
            if config.proofreading.enabled
            else ""
        )
        self.steps_per_file = 2 if config.proofreading.enabled else 1
        self.waits_for_ollama = config.proofreading.enabled and is_self_hosted(
            config.proofreading.provider
        )
        self.stop_stage = StopStage.RUNNING
        self.progress_base = f"Selected {len(source_ids)} file(s) — Starting…"
        self.step = ""
        self.file_steps_done = 0
        self.file_label = ""
        self.stage_step = ""
        self.stage_label = ""
        self.wait_shown = False
        self.pace_waits_for_first_token = False
        self.names = []
        self.ocr_times = []
        self.correction_times = []
        self.time_driven = False
        self.pages = {}

    def start_pace(
        self, estimate: TimeRange | None, files: int, further: TimeRange | None = None
    ) -> None:
        """Start the time-left figure over *files* documents.

        *estimate* is a file's first page, *further* what each further page adds.
        """
        self.pace = RunPace(estimate, further)
        self.pace.set_files(files)
        self.snapshot = RunProgress()

    @property
    def steps_total(self) -> int:
        """How many steps the bar counts: every file, times the steps of one file."""
        return len(self.source_ids) * self.steps_per_file

    def steps_done(self) -> int:
        """How many steps of the bar the finished files account for."""
        return len(self.names) * self.steps_per_file

    def file_started(self, source_id: str, name: str, idx: int, total: int) -> None:
        """Take the file the run works on now."""
        self.pace.file_started(self.pages.get(source_id, 1))
        self.file_label = f"[{idx}/{total}] {name}"
        self.progress_base = f"{self.file_label} — starting…"
        self.current = source_id
        self.step = ""
        self.file_steps_done = 0
        self.stage_step = ""
        self.stage_label = ""
        self.wait_shown = False

    def read_first(self, source_id: str, name: str, idx: int, total: int) -> str:
        """Take the file the reading pass reads now; return the progress text to show.

        The pass reads the queue before anything is proofread, so the bar waits for the files'
        turns: each file's turn reads it from what the pass stored.
        """
        self.file_label = f"[{idx}/{total}] {name}"
        self.progress_base = f"{self.file_label} — {check_text.PROGRESS_READING_FIRST}"
        self.current = source_id
        self.step = ""
        self.file_steps_done = 0
        self.stage_step = ""
        self.stage_label = check_text.PROGRESS_READING_FIRST
        self.wait_shown = False
        return self.progress_base

    def stage_started(
        self, name: str, stage: ProgressStage | str, idx: int, total: int, now: float
    ) -> str | None:
        """Take the step *stage* of the file the run is on; return the progress text to show.

        A proofreading on an Ollama server may wait for the model: its clock starts at the first
        token (:meth:`first_token`), so neither the bar nor the time left move during a wait.
        ``None`` means the progress line keeps what it says, which is also the whole answer for a
        step the line shows no label for: the content review runs inside the proofreading's turn
        and does not start it again.
        """
        label = _STAGE_PROGRESS_LABEL.get(stage)
        if label is None:
            return None
        self.pace_waits_for_first_token = bool(
            stage == ProgressStage.CORRECTION and self.waits_for_ollama
        )
        if not self.pace_waits_for_first_token:
            self.pace.work_started(now)
        self.file_label = f"[{idx}/{total}] {name}"
        self.stage_label = label
        self.step = _RUN_STEP_TEXT.get(stage, self.step)
        self.stage_step = self.step
        self.wait_shown = False
        return f"{self.file_label} — {label}"

    def stage_detail(self, source_id: str, text: str) -> str | None:
        """Say what Ollama is doing with the request while the answer has not begun.

        *text* is empty when the detail says nothing a teacher would read.
        """
        if source_id != self.current or not text:
            return None
        self.wait_shown = True
        self.step = text
        return f"{self.file_label} — {text}"

    def first_token(self, source_id: str, now: float) -> str | None:
        """The model began answering: a wait note goes, and the proofreading's clock starts."""
        if source_id != self.current:
            return None
        if self.pace_waits_for_first_token:
            self.pace_waits_for_first_token = False
            self.pace.work_started(now)
        if not self.wait_shown:
            return None
        self.wait_shown = False
        self.step = self.stage_step
        if not self.stage_label:
            return None
        return f"{self.file_label} — {self.stage_label}"

    def ocr_done(self) -> None:
        """The reading is over: what goes on now is the proofreading."""
        self.step = ""
        self.file_steps_done = 1
        self.stage_step = ""
        self.stage_label = check_text.PROGRESS_CORRECTING
        self.wait_shown = False

    def file_done(self, outcome: FileOutcome, ocr_s: float, correction_s: float) -> None:
        """Record one finished file: what it is called, how long it took, how far the bar is."""
        source_id = outcome.source_id
        self.names.append(outcome.name)
        self.ocr_times.append(ocr_s)
        self.correction_times.append(correction_s)
        self.pace.file_done(ocr_s + correction_s, self.pages.get(source_id, 1))
        self.pending.discard(source_id)
        if self.current == source_id:
            self.current = ""

    def finished(self) -> None:
        """The run is over: nothing of it is left to show."""
        self.stop_stage = StopStage.IDLE
        self.pace = RunPace()
        self.snapshot = RunProgress()
        self.pace_waits_for_first_token = False
        self.source_ids = []
        self.pending = set()
        self.current = ""
        self.file_steps_done = 0
