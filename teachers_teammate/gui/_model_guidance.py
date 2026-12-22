"""Hint line and "Use best choice" button guiding Ollama model selection.

Shared by the text recognition picker and the proofreading / content review sections of
Settings → AI models.  The widget decorates an editable model combo purely through item
roles (text stays the raw model tag, so nothing leaks into the settings file), sorts the
model list by suitability for the task, shows a plain-language hint below the model box,
and offers the best model via one button — selecting it when it is installed, or switching
to Settings → Add-ons when it is not.

The widget never talks to the Ollama server: ratings come from
``rate_for(..., cached_only=True)`` after a background thread
classified the models, so the GUI thread cannot block on network requests.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QPushButton, QWidget

from ..domain.hardware_profile import HardwareProfile, active_profile
from ..domain.install_item import InstallItem, InstallKind
from ..domain.model_catalog import ModelCategory
from ..domain.model_fit import ModelRating, Suitability, best_model, suitability_rank
from ..domain.model_tags import normalize_tag
from ..domain.performance_estimate import TimeRange
from ..texts import models as models_text
from ..texts import speed as speed_text
from ..texts.models import (
    DOWNLOAD_BEST_CHOICE,
    HINT_NOT_DOWNLOADED,
    HINT_NOT_DOWNLOADED_WITH_LINK,
    USE_BEST_CHOICE,
    compact_suitability_text,
    is_warning,
    memory_text,
    model_hint,
    role_text,
    suitability_text,
)
from . import _theme
from ._ai_services import AiServices
from ._hardware_profile_selector import HardwareProfileSelector
from ._model_item_delegate import (
    ITEM_LABEL_COLOR_ROLE,
    ITEM_LABEL_ROLE,
    ModelItem,
    fill_grouped,
    install,
    widen,
)

#: Shows Settings → Add-ons with the given items preselected; the second argument is the widget
#: asking.  Supplied by the Settings window, it returns at once: the list is fetched again when
#: an install finished (``on_downloads_finished``), and a profile change arrives through the
#: window's wiring.
OpenDownloads = Callable[[list[InstallItem], "QWidget | None"], None]

#: Suitability → which group of the model list the model belongs to: 0 = suggested,
#: 1 = works anyway, 2 = not suitable.  Groups 0 and 1 are what a teacher picks from;
#: group 2 stays one separator below, for the models they may already have chosen.
_GROUP: dict[Suitability, int] = {
    Suitability.BEST: 0,
    Suitability.GOOD: 0,
    Suitability.WORKS: 1,
    Suitability.SLOW: 1,
    Suitability.UNKNOWN: 1,
    Suitability.TOO_LARGE: 2,
    Suitability.WRONG_KIND: 2,
}


class OllamaModelGuidance(QWidget):
    """Hint line + "Use best choice" button for an Ollama model combo."""

    def __init__(
        self,
        *,
        combo: QComboBox,
        services: AiServices,
        category: ModelCategory,
        profile_selector: HardwareProfileSelector,
        ollama_url: str = "",
        open_downloads: OpenDownloads | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._combo = combo
        self._services = services
        self._category = category
        self._selector = profile_selector
        self._ollama_url = ollama_url
        self._open_downloads = open_downloads
        self._models: list[str] = []
        self._installed: dict[str, str] = {}  # normalised tag -> spelling as listed
        self._ratings: dict[str, ModelRating] = {}
        self._page_times: dict[str, TimeRange] = {}

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self._hint_lbl = QLabel("")
        self._hint_lbl.setTextFormat(Qt.TextFormat.RichText)
        self._hint_lbl.setWordWrap(True)
        _theme.set_role(self._hint_lbl, _theme.Role.NOTE)
        self._hint_lbl.linkActivated.connect(self._on_download_link)
        layout.addWidget(self._hint_lbl, stretch=1)
        self._best_btn = QPushButton(USE_BEST_CHOICE)
        self._best_btn.clicked.connect(self._on_best_button)
        layout.addWidget(self._best_btn)

        self._combo.currentTextChanged.connect(lambda _txt: self._update_hint())
        install(self._combo)
        self._selector.resolved_changed.connect(self._on_resolved)
        # Use the already-resolved profile when detection finished before wiring.
        resolved = self._selector.resolved()
        if resolved is not None:
            self._on_resolved(resolved)

    # ── public API ─────────────────────────────────────────────────────────

    def set_ollama_url(self, url: str) -> None:
        """Update the Ollama server URL used for classification."""
        self._ollama_url = url

    def set_models(self, models: Sequence[str]) -> None:
        """Show *models* sorted, grouped and labelled by suitability for the task.

        Classification must have happened in a background thread already;
        models that could not be classified are rated "no suggestion".
        """
        self._models = list(models)
        self._installed = {normalize_tag(tag): tag for tag in self._models}
        self._rate(self._models)
        self._page_times = self._services.speeds.page_times(
            self._models, self._category, self._ollama_url, hardware=self._selector.resolved()
        )
        previous = self._combo.currentText()
        ordered = sorted(self._models, key=self._sort_key)
        groups: list[list[ModelItem]] = [[], [], []]
        for tag in ordered:
            groups[_GROUP[self._rating_for(tag).suitability]].append(ModelItem(tag))
        self._combo.blockSignals(True)
        fill_grouped(self._combo, groups)
        for tag in ordered:
            self._decorate(tag)
        widen(self._combo)  # the labels were added after fill_grouped measured
        if previous:
            idx = self._combo.findText(previous)
            if idx >= 0:
                self._combo.setCurrentIndex(idx)
            else:
                self._combo.setCurrentText(previous)
        self._combo.blockSignals(False)
        self._update_hint()
        self._update_button()

    def active_profile(self) -> HardwareProfile:
        """Return the profile the ratings follow (a hand-picked one at once)."""
        return active_profile(self._selector.resolved(), self._selector.setting())

    def active_system_memory_gb(self) -> float | None:
        """Return the computer's memory in GB when known (it rates models too big for the card)."""
        detection = self._selector.resolved()
        return detection.system_memory_gb if detection is not None else None

    def active_card_gb(self) -> float | None:
        """Return the graphics memory models can use when it is known, else ``None``."""
        detection = self._selector.resolved()
        return detection.card_gb if detection is not None else None

    # ── internal ───────────────────────────────────────────────────────────

    def _best(self, profile: HardwareProfile) -> str:
        """Return the BEST model of this selector's task on the active computer."""
        return best_model(
            self._category,
            profile,
            system_memory_gb=self.active_system_memory_gb(),
            card_gb=self.active_card_gb(),
        )

    def _rate(self, tags: list[str]) -> None:
        """(Re-)rate *tags* for the active profile; cache hits only, no network."""
        self._ratings = {rating.tag: rating for rating in self._rated(tags)}

    def _rating_for(self, tag: str) -> ModelRating:
        """Return the rating of *tag*, rating a typed, not-listed tag on demand."""
        rating = self._ratings.get(tag)
        if rating is None:
            rating = self._rated([tag])[0]
            self._ratings[tag] = rating
        return rating

    def _rated(self, tags: Sequence[str]) -> list[ModelRating]:
        """Return the ratings of *tags* on the computer the selector stands for; no network."""
        return self._services.recommendations.rate_for(
            tags,
            self._category,
            self._selector.resolved(),
            self._selector.setting(),
            self._ollama_url,
            cached_only=True,
        )

    def _sort_key(self, tag: str) -> tuple[int, str]:
        return (suitability_rank(self._rating_for(tag).suitability), tag)

    def _decorate(self, tag: str) -> None:
        """Set label, colour and tooltip roles only — the item text stays the raw tag."""
        index = self._combo.findText(tag)
        if index < 0:
            return
        rating = self._rating_for(tag)
        if rating.suitability is Suitability.TOO_LARGE:
            too_large = QColor(_theme.MUTED)
            self._combo.setItemData(index, too_large, Qt.ItemDataRole.ForegroundRole)
            label_color: QColor | None = too_large
        elif rating.suitability is Suitability.WRONG_KIND:
            wrong_kind = QColor(_theme.WARNING)
            self._combo.setItemData(index, wrong_kind, Qt.ItemDataRole.ForegroundRole)
            label_color = wrong_kind
        else:
            self._combo.setItemData(index, None, Qt.ItemDataRole.ForegroundRole)
            suggested = rating.suitability in (Suitability.BEST, Suitability.GOOD)
            label_color = QColor(_theme.SUCCESS) if suggested else None
        label = role_text(rating.role) or compact_suitability_text(
            rating.suitability, self._category, very_slow=rating.very_slow
        )
        if rating.memory_gb is not None:
            label = f"{label} · {memory_text(rating.memory_gb)}"
        if rating.speed is not None:
            label = f"{label} · {speed_text.speed_expected_label(rating.speed)}"
        self._combo.setItemData(index, label, ITEM_LABEL_ROLE)
        self._combo.setItemData(index, label_color, ITEM_LABEL_COLOR_ROLE)
        note = f"\n{rating.note}" if rating.note else ""
        if rating.structured_output:
            note = f"{note}\n{models_text.EXPLANATIONS_SUPPORTED_TOOLTIP}"
        measured = self._page_times.get(tag)
        if measured is not None:
            note = f"{note}\n{speed_text.speed_measured_note(measured.low_s, measured.high_s)}"
        elif rating.speed is not None:
            note = f"{note}\n{speed_text.speed_expected_note(rating.speed)}"
        self._combo.setItemData(
            index,
            f"{suitability_text(rating.suitability, self._category, very_slow=rating.very_slow)}{note}",
            Qt.ItemDataRole.ToolTipRole,
        )

    def _update_hint(self) -> None:
        tag = self._combo.currentText().strip()
        if not tag:
            self._hint_lbl.setText("")
            return
        profile = self.active_profile()
        warning = False
        rating = self._rating_for(tag)
        if self._models and normalize_tag(tag) not in self._installed:
            hint = (
                HINT_NOT_DOWNLOADED_WITH_LINK
                if self._open_downloads is not None
                else HINT_NOT_DOWNLOADED
            )
        else:
            warning = is_warning(rating.suitability)
            hint = model_hint(
                rating.suitability,
                profile,
                task=self._category,
                memory_gb=rating.memory_gb,
                best_for_task=self._best(profile),
                system_memory_gb=self.active_system_memory_gb(),
                card_gb=self.active_card_gb(),
                very_slow=rating.very_slow,
            )
        tone = _theme.Tone.WARNING if warning else _theme.Tone.MUTED
        _theme.set_role(self._hint_lbl, _theme.Role.NOTE, tone)
        self._hint_lbl.setText(hint)

    def _update_button(self) -> None:
        if not self._models:
            self._best_btn.hide()
            return
        best = self._best(self.active_profile())
        if normalize_tag(best) in self._installed:
            self._best_btn.setText(USE_BEST_CHOICE)
            self._best_btn.setVisible(True)
        elif self._open_downloads is not None:
            self._best_btn.setText(DOWNLOAD_BEST_CHOICE)
            self._best_btn.setVisible(True)
        else:
            self._best_btn.hide()

    def _on_best_button(self) -> None:
        best = self._best(self.active_profile())
        listed = self._installed.get(normalize_tag(best))
        if listed is not None:
            self._combo.setCurrentText(listed)
        else:
            self._request_download([best])

    def _on_download_link(self, link: str) -> None:
        if link != "download":
            return
        tag = self._combo.currentText().strip()
        if tag:
            self._request_download([tag])

    def _request_download(self, tags: Sequence[str]) -> None:
        """Show Add-ons with *tags* ticked; the list is fetched again once they arrived."""
        if self._open_downloads is None:
            return
        self._open_downloads([InstallItem(InstallKind.OLLAMA, tag) for tag in tags], self.window())

    def _on_resolved(self, detection: object) -> None:
        if detection is None:
            return
        self._ratings.clear()  # ratings depend on the profile
        if self._models:
            # Re-sort and re-decorate for the (possibly new) profile.
            self.set_models(self._models)
        self._update_hint()
        self._update_button()
