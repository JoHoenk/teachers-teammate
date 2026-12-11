"""The spaCy models of name detection as a test scripts them: which are installed, and what loads.

``FakeNameModels`` loads no model: it says which ones are installed, hands back a hider that
changes nothing (or the one a test gives it, or the error a test wants a load to meet), and records
what it was asked.  A test hands one to
:class:`~teachers_teammate.application.anonymization.AnonymizationService`, so the service's policy
— which settings a load gets, what is cached, what is serialized — stays the real one.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from teachers_teammate.application.ports import NameHider
from teachers_teammate.domain.anonymization import AnonymizerConfig

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable


class FakeNameHider:
    """A hider that hides nothing, and says which texts it was given."""

    def __init__(self) -> None:
        #: Each text it was asked to hide, in order.
        self.texts: list[str] = []

    def anonymize(self, text: str) -> tuple[str, dict[str, str]]:
        """Return *text* as it is, with nothing to put back."""
        self.texts.append(text)
        return text, {}

    def restore(self, text: str, mapping: dict[str, str]) -> str:
        """Return *text* as it is."""
        return text


class FakeNameModels:
    """The models of this computer: what a test scripted, and every ask recorded."""

    def __init__(
        self,
        *,
        installed: Iterable[str] = (),
        hider: NameHider | None = None,
        error: Exception | None = None,
    ) -> None:
        #: The models the computer holds.
        self.models = sorted(installed)
        #: What every load hands back.
        self.hider: NameHider = FakeNameHider() if hider is None else hider
        #: What every load raises instead, when a test wants a missing add-on.
        self.error = error
        #: Each load, as ``(language, config)``.
        self.loads: list[tuple[str, AnonymizerConfig | None]] = []
        #: Each install, as ``(model, target, progress)``.
        self.installs: list[tuple[str, Path, Callable[[str], None]]] = []

    def installed(self) -> list[str]:
        """Return the sorted names of the scripted models."""
        return list(self.models)

    def anonymizer(self, language: str, config: AnonymizerConfig | None = None) -> NameHider:
        """Record the load and return the scripted hider, or raise the scripted error."""
        self.loads.append((language, config))
        if self.error is not None:
            raise self.error
        return self.hider

    def install(self, model: str, target: Path, progress: Callable[[str], None]) -> None:
        """Record the install."""
        self.installs.append((model, target, progress))
