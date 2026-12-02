"""What a text engine is asked, as a value: one spec per job.

A run, a comparison, the speed test and the evaluation tools build their spec from the settings
they hold, so the same work sends the same requests.  A spec names the model and how to reach it,
and every choice the job's requests depend on; nothing here reads a file or contacts a server.
"""

from __future__ import annotations

from dataclasses import dataclass

from .correction_policy import DEFAULT_LEVEL
from .page_preparation import PreparationRecipe
from .proofreading.result import StepName
from .request_profile import DEFAULT_REQUEST_PROFILE, RequestProfile

CORRECT: StepName = "correct"
"""Step ①: rewrite the text."""

EXPLAIN: StepName = "explain"
"""Step ②: explain the edits step ① made."""

UNCLEAR: StepName = "unclear"
"""Step ③: name the unclear expressions of the corrected text."""

CORRECTIONS_ONLY: tuple[StepName, ...] = (CORRECT,)
"""The steps of *Corrections only*: the corrected text alone, nothing explained."""

FULL_REVIEW: tuple[StepName, ...] = (CORRECT, EXPLAIN, UNCLEAR)
"""Every step of the text-first exchange."""


def steps_of(*, review: bool, unclear: bool) -> tuple[StepName, ...]:
    """Return the steps a proofreading runs.

    *review* is the teacher's *Corrections with explanations*; *unclear* is the model profile's
    step ③, which some models do not do.  A step that is not in the answer is not sent.
    """
    if not review:
        return CORRECTIONS_ONLY
    return FULL_REVIEW if unclear else (CORRECT, EXPLAIN)


@dataclass(frozen=True)
class ProofreadSpec:
    """One proofreading: the model, how to ask it, and where its request may go."""

    provider: str = ""
    """The provider the connection is opened for; empty when the caller opened it."""
    model: str = ""
    """The model's id or tag."""
    profile: RequestProfile = DEFAULT_REQUEST_PROFILE
    """How this model is asked: the exchange, its temperatures and its sampling values."""
    exchange: str = ""
    """The exchange that proofreads the text, by its id; empty takes the one *profile* names.

    The app's own is the profile's; a caller that measures another exchange — the evaluation
    tools' baseline — names its own instead of carrying a second kind of spec.
    """
    steps: tuple[StepName, ...] = FULL_REVIEW
    """The steps that run, in step order; a step that is not here is not sent and warns nothing."""
    level: str = DEFAULT_LEVEL
    """The CEFR level of the student."""
    explanation_language: str = ""
    """The language of the explanations; empty means the language of the text."""
    teacher_notes: str = ""
    """What the teacher wants the model to know about this class or this text."""
    language: str = ""
    """The language *name* of the text, as the teacher set it."""
    window: int = 0
    """The context window a local model is asked for, in tokens."""
    online: bool = False
    """Whether the request leaves this computer; it decides how often a cut-off answer is retried."""

    @property
    def exchange_id(self) -> str:
        """Return the exchange this spec proofreads with: its own, else the profile's."""
        return self.exchange or self.profile.exchange.value

    @property
    def corrections_only(self) -> bool:
        """Whether the teacher asked for the corrected text alone."""
        return self.steps == CORRECTIONS_ONLY

    @property
    def unclear(self) -> bool:
        """Whether step ③ runs."""
        return UNCLEAR in self.steps


@dataclass(frozen=True)
class ReviewSpec:
    """One content review: the model, the teacher's prompt, and how to ask it."""

    provider: str = ""
    """The provider the connection is opened for."""
    model: str = ""
    """The model's id or tag."""
    prompt: str = ""
    """The teacher's review prompt; empty means the app's own."""
    temperature: float = 0.0
    """The temperature of the review request, as the model's profile recommends it."""
    think: bool | str = False
    """What the model is asked to do with its reasoning before it answers."""
    window: int = 0
    """The context window a local model is asked for, in tokens."""


@dataclass(frozen=True)
class ReadSpec:
    """One reading of pages: the engine, the model files, and how a page is read as text."""

    engine: str = ""
    """The OCR engine's id, as :data:`~.ocr_engines.ENGINES` names one."""
    model: str = ""
    """The vision model an engine that asks one reads with; empty for the built-in reader."""
    recipe: PreparationRecipe | None = None
    """The preparation each page gets before it is read; ``None`` reads the page as it is."""
    language: str = ""
    """The language *name* the pages are read as, as the teacher set it."""
    timeout: int = 0
    """How long one request may wait for the server, in seconds."""
    temperature: float = 0.0
    """The temperature of the reading requests: recognition is deterministic."""
    prompt: str = ""
    """The text a page is sent with; empty takes the app's own prompt in :attr:`language`.

    A measurement may ask a model with the prompt its model card transcribes, which is how it
    compares one model's own instructions with the app's.
    """
    deadline: float | None = None
    """How long one page's whole answer may take, in seconds; ``None`` lets it take its time.

    A run sends none: the teacher's *stop now* ends a page that does not stop.  An evaluation
    tool sets one, so a model that loops costs seconds instead of a wait.
    """
