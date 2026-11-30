"""Privacy choices that outlive a run: the data flows the user stopped being asked about.

A run that would send content away from this computer asks first.  Ticking "Don't ask again"
remembers the answer for exactly those settings, keyed by the data flow's fingerprint.  This
module is the one place that reads and writes those answers, so the question, the list in
Settings → Privacy and the reset all agree.

An answer is stored as the fingerprint of what was agreed to, nothing else: the list says
what that means ("Proofreading: Online service (Mistral) — names sent as written") by reading
the fingerprint back (:func:`~teachers_teammate.texts.privacy.describe_fingerprint`), so a
changed wording changes every line and no English is kept.  The answers live in a file of
their own in the config root (``AppServices.sending_answers``), not in ``ocr.toml``: a settings
file passed on carries no consent, and *restore defaults* forgets them here.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
import logging
from typing import Any

from ..domain.data_location import DataFlow
from ..messages import log_failure
from ..texts.privacy import describe_fingerprint

_logger = logging.getLogger(__name__)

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
    """Reads and writes the remembered answers through the app's store of them.

    *read* returns the remembered fingerprints and *keep* keeps exactly the ones it is given:
    ``AppServices.sending_answers`` in the app, a fake in a test.  A write that fails is logged
    and dropped: a forgotten "don't ask again" only means the app asks once more.
    """

    def __init__(
        self, read: Callable[[], Iterable[str]], keep: Callable[[Iterable[str]], None]
    ) -> None:
        self._read = read
        self._keep = keep

    def remembered(self) -> list[RememberedFlow]:
        """Return every remembered answer, sorted by its summary."""
        flows = [
            RememberedFlow(fingerprint, describe_fingerprint(fingerprint))
            for fingerprint in self.fingerprints()
        ]
        return sorted(flows, key=lambda flow: (flow.summary, flow.fingerprint))

    def fingerprints(self) -> set[str]:
        """Return the fingerprints of the remembered answers."""
        return set(self._read())

    def remember(self, flow: DataFlow) -> None:
        """Stop asking about *flow* (its steps that leave the computer, exactly)."""
        self.add([flow.fingerprint])

    def add(self, fingerprints: Iterable[str]) -> bool:
        """Remember *fingerprints* beside the answers kept; return whether they were kept."""
        return self._write(self.fingerprints() | set(fingerprints))

    def keep_only(self, fingerprints: Iterable[str]) -> None:
        """Forget every remembered answer whose fingerprint is not in *fingerprints*."""
        keep = set(fingerprints)
        self._write({fp for fp in self.fingerprints() if fp in keep})

    def forget_all(self) -> None:
        """Forget every remembered answer: the question comes back before the next such run."""
        self._write(set())

    def _write(self, fingerprints: set[str]) -> bool:
        """Keep *fingerprints*; return whether they were kept."""
        try:
            self._keep(fingerprints)
        except OSError as exc:
            log_failure(_logger, "The sending answers could not be saved", exc)
            return False
        return True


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
