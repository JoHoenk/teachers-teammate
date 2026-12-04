"""A scripted corrector, for the tests that hand the pipeline its proofreading step.

A test writes the outcomes it expects the exchange to give, in order; the corrector hands them out
and records every text and format it was asked for.  It is a real
:class:`~teachers_teammate.application.engines.Corrector`, so a method added to it fails
when the fake is built, and a test gives it to the run through the ``Correctors`` the composition
root builds, instead of patching ``build_llm``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from unittest.mock import MagicMock

from teachers_teammate.domain.proofreading.result import CorrectionOutcome
from teachers_teammate.domain.formatted_text import TextFormat
from teachers_teammate.application.ports import Corrector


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
