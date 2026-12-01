"""Privacy choices that outlive a run: the data flows the user stopped being asked about.

A run that would send content away from this computer asks first.  Ticking "Don't ask again"
remembers the answer for exactly those settings, keyed by the data flow's fingerprint; the
application's :class:`~teachers_teammate.application.sending_answers.SendingAnswersService`
keeps them.  This module words them for the window.

An answer is stored as the fingerprint of what was agreed to, nothing else: the list says
what that means ("Proofreading: Online service (Mistral) — names sent as written") by reading
the fingerprint back (:func:`~teachers_teammate.texts.privacy.describe_fingerprint`), so a
changed wording changes every line and no English is kept.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from ..application.sending_answers import SendingAnswersService
from ..domain.data_location import DataFlow
from ..texts.privacy import describe_fingerprint

LEGACY_SETTINGS_KEY = "privacy/acknowledged_data_flows"
"""Where an earlier version kept the answers in the window store: one fingerprint per line."""

#: Separates the fingerprint from any text after it on a legacy line; the text is ignored.
_SUMMARY_SEPARATOR = "\t"


@dataclass(frozen=True)
class RememberedFlow:
    """One answer the user chose not to be asked about again."""

    fingerprint: str
    summary: str
    """Readable line saying what was agreed to."""


class FlowAcknowledgements:
    """The remembered answers as the windows show them: the service's, with their summaries."""

    def __init__(self, answers: SendingAnswersService) -> None:
        self._answers = answers

    def remembered(self) -> list[RememberedFlow]:
        """Return every remembered answer, sorted by its summary."""
        flows = [
            RememberedFlow(fingerprint, describe_fingerprint(fingerprint))
            for fingerprint in self.fingerprints()
        ]
        return sorted(flows, key=lambda flow: (flow.summary, flow.fingerprint))

    def fingerprints(self) -> set[str]:
        """Return the fingerprints of the remembered answers."""
        return self._answers.fingerprints()

    def remember(self, flow: DataFlow) -> None:
        """Stop asking about *flow* (its steps that leave the computer, exactly)."""
        self._answers.remember(flow)

    def add(self, fingerprints: Iterable[str]) -> bool:
        """Remember *fingerprints* beside the answers kept; return whether they were kept."""
        return self._answers.add(fingerprints)

    def keep_only(self, fingerprints: Iterable[str]) -> None:
        """Forget every remembered answer whose fingerprint is not in *fingerprints*."""
        self._answers.keep_only(fingerprints)

    def forget_all(self) -> None:
        """Forget every remembered answer: the question comes back before the next such run."""
        self._answers.forget_all()


def move_old_answers(window_store: Any, acknowledgements: FlowAcknowledgements) -> None:
    """Move the answers an earlier version kept in *window_store* (``QSettings``) to their file.

    They are added to what the file holds; the old copy goes once they are kept.
    """
    raw = str(window_store.value(LEGACY_SETTINGS_KEY, "") or "")
    old = {line.partition(_SUMMARY_SEPARATOR)[0].strip() for line in raw.split("\n")} - {""}
    if not old:
        return
    if acknowledgements.add(old):
        window_store.remove(LEGACY_SETTINGS_KEY)


# ── The "hide personal information" view setting ──────────────────────────────

DISPLAY_ANONYMIZED_KEY = "privacy/display_anonymized"
"""``"yes"``/``"no"``: show placeholders instead of names in the preview panel."""

DISPLAY_ANONYMIZED_DEFAULT = True
"""Names are hidden until the user turns it off; a stored choice always wins."""


def display_anonymized(settings_factory: Callable[[], Any]) -> bool:
    """Return whether the previews should show placeholders instead of the names.

    Hidden by default: only an answer the user stored (``"no"``) shows the names.  Without the
    Privacy add-on the preview cannot hide anything, so the setting then has no effect (the
    window greys the entry out) and applies as soon as the add-on is installed.
    """
    stored = str(settings_factory().value(DISPLAY_ANONYMIZED_KEY, "") or "").strip().lower()
    if not stored:
        return DISPLAY_ANONYMIZED_DEFAULT
    return stored in {"yes", "true", "1"}


def set_display_anonymized(settings_factory: Callable[[], Any], enabled: bool) -> None:
    """Remember whether the previews should show placeholders instead of the names."""
    settings_factory().setValue(DISPLAY_ANONYMIZED_KEY, "yes" if enabled else "no")
