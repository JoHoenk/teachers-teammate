"""A scripted corrector, for the tests that hand the pipeline its proofreading step.

A test writes the outcomes it expects the exchange to give, in order; the corrector hands them out
and records every text and format it was asked for.  It is a real
:class:`~teachers_teammate.interfaces.Corrector`, so a stage method added to the interface fails
when the fake is built, and a test gives it to the run through :func:`proofreading_factory`
instead of patching ``StageBuilder`` or ``build_llm``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from unittest.mock import MagicMock

from teachers_teammate.domain.proofreading.result import CorrectionOutcome
from teachers_teammate.infrastructure.stage_builder import PipelineComponentFactory
from teachers_teammate.interfaces import Corrector, TextFormat


@dataclass(frozen=True)
class CorrectionRequest:
    """One text the corrector was asked to proofread, and how."""

    text: str
    language: str
    text_format: TextFormat


#: What the model's exchange answers: the outcome itself, or a function of the request — which may
#: raise, for a corrector that fails, and may set a stop event before answering.
Advice = CorrectionOutcome | Callable[[CorrectionRequest], CorrectionOutcome]


class FakeCorrector(Corrector):
    """A corrector that answers from a script and records what it was asked.

    The script is consumed in order, and its last outcome answers every further request: a test
    that cares how often the corrector was asked checks ``requests``.  An empty script fails the
    first request.  *fail* is for the test that says the corrector is not asked at all: it raises
    instead of answering, so a run that asks it anyway fails.
    """

    def __init__(self, *script: Advice, fail: Exception | None = None) -> None:
        self._script = list(script)
        self._fail = fail
        self.requests: list[CorrectionRequest] = []

    @property
    def texts(self) -> list[str]:
        """Return the texts the corrector was given, in order."""
        return [request.text for request in self.requests]

    def rearm(self, *script: Advice) -> None:
        """Forget the requests so far and take a new script, for a second run of the pipeline."""
        self.requests.clear()
        self._script = list(script)

    def correct(
        self, raw_text: str, language: str, *, text_format: TextFormat = "plain"
    ) -> CorrectionOutcome:
        """Return the next scripted outcome, recording what was asked for it."""
        request = CorrectionRequest(raw_text, language, text_format)
        self.requests.append(request)
        if self._fail is not None:
            raise self._fail
        if not self._script:
            raise AssertionError(f"unexpected proofreading request: {raw_text!r}")
        advice = self._script.pop(0) if len(self._script) > 1 else self._script[0]
        return advice if isinstance(advice, CorrectionOutcome) else advice(request)


def no_llm(**_settings: object) -> MagicMock:
    """Stand in for the LangChain model a port of an online provider is built on.

    A run builds the port before any stage asks it; the stage that would ask is a fake.
    """
    return MagicMock()


def proofreading_factory(corrector: Corrector, **builders: object) -> PipelineComponentFactory:
    """Return the component factory of a run whose proofreading *corrector* answers.

    Every stage that asks for a corrector gets *corrector*, whatever port, profile and settings a
    real exchange would be built from: a test that cares about those asserts on the requests the
    corrector recorded.  *builders* replace further builders of the factory.
    """
    return PipelineComponentFactory(
        build_corrector=lambda **_stage: corrector,
        build_llm=no_llm,
        **builders,  # ty: ignore[invalid-argument-type]
    )
