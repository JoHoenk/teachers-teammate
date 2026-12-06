"""What one job adds to the engines its settings describe, besides the events."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import threading
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ...domain.request_figures import RequestFigures
    from ..ports import Corrector, Evaluator, NameHider
    from ._proofread_text import SpeedSampler


@dataclass(frozen=True)
class JobAdditions:
    """What one job adds to the engines its settings describe, besides the events.

    All six are optional and most jobs add none of them: a comparison adds its anonymizer and its
    sample sink, a run adds its stop, its anonymizer and its sample sink, the speed test listens to
    what every request cost, and a test stands a corrector or a review in.  They travel as one
    value so the builders that take them keep one parameter per concern instead of one per seam.
    """

    stop_event: threading.Event | None = None
    """The teacher's *stop now*, honoured by a page read, a request and a proofreading."""
    names: NameHider | None = None
    """Hides the names of what leaves the computer; ``None`` sends the text as it is."""
    sampler: SpeedSampler | None = None
    """Is told what one step of a run cost, so the estimates have samples of real runs."""
    figures: Callable[[RequestFigures], None] | None = None
    """Is told what every request cost, as the speed test asks."""
    corrector: Corrector | None = None
    """Proofreads in place of a model: a test's answers, inside the run's proofreading step."""
    evaluator: Evaluator | None = None
    """Reviews in place of a model: a test's verdict, so no review is sent."""


NOTHING_ADDED = JobAdditions()
"""What a job that adds nothing hands over: a comparison, or a tool that only measures."""
