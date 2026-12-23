"""The facts of this computer that a cache key is made of.

The machine reads its own model folder and asks the operating system for its language, so
:mod:`teachers_teammate.cache_keys` stays a pure function.  What the proofreading exchange's
requests hash to is the text engines' answer, handed in by the composition root.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from ..domain.proofreading.result import StepName
from ..domain.request_profile import RequestProfile
from .model_files import ModelStore
from .preprocessing.identity import available_page_steps
from .system_locale import system_language

ExchangeIdentity = Callable[..., str]
"""``(profile, *, steps) -> str``: the engines' cache-key part of an exchange's requests."""


@dataclass(frozen=True)
class MachineKeyFacts:
    """This computer: its model folder and its system language."""

    model_store: ModelStore
    """Where the page models are."""
    identity: ExchangeIdentity
    """The text engines' ``exchange_identity``."""

    def page_steps(self) -> tuple[str, ...]:
        return available_page_steps(self.model_store)

    def system_language(self) -> str:
        # An unsupported locale is as good as unknown: the automatic extra model is then left
        # out, and the key says so.
        return system_language() or ""

    def exchange_identity(self, profile: RequestProfile, *, steps: tuple[StepName, ...]) -> str:
        return self.identity(profile, steps=steps)
