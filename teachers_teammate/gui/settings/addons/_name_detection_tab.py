"""The *Name detection* tab: spaCy itself and the name-detection models.

spaCy is the library that finds names and other personal information; without it the
anonymizer cannot run at all, so it has a box of its own above the models.  A model alone never
ticks spaCy (only the fix that says spaCy is missing does), and neither box installs anything
without the teacher's click on the page's install button.

Five of the models come with the app and say so; the French one is downloaded on the teacher's
click, so its box names the bytes it costs.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from PySide6.QtWidgets import QGroupBox, QLabel, QVBoxLayout, QWidget

from ....application.ai_resources import AddonService
from ....domain.install_item import SPACY_ITEM, InstallItem, InstallKind
from ....domain.language import language_name
from ....domain.name_models import BUNDLED_NAME_MODELS, NAME_MODELS, SPACY_MODELS
from ....texts import addons as txt
from ....texts.settings import license_tooltip
from ... import _theme
from ..._constants import _SPACY_MODEL_CHOICES as _SPACY_MODEL_DOWNLOAD_CHOICES
from ._common import ScrolledTab, apply_installed, tick_enabled

#: The language of each name-detection model, for the status line ("the German model").
_SPACY_MODEL_LANGUAGES: dict[str, str] = {
    model: language_name(language) for language, model in SPACY_MODELS.items()
}


class NameDetectionTab(ScrolledTab):
    """spaCy's box, then one box per name-detection model, in the order the app offers them."""

    def __init__(self, addons: AddonService, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._addons = addons
        self._pending: list[InstallItem] = []

        install_group = QGroupBox(txt.NAME_DETECTION_GROUP)
        install_layout = QVBoxLayout(install_group)
        intro = QLabel(txt.NAME_DETECTION_INTRO)
        intro.setWordWrap(True)
        _theme.set_role(intro, _theme.Role.NOTE)
        install_layout.addWidget(intro)
        cb_spacy = self.item_box(SPACY_ITEM, txt.SPACY_ITEM_LABEL)
        cb_spacy.setToolTip(license_tooltip(self._addons.addon_license(SPACY_ITEM.name)))
        install_layout.addWidget(cb_spacy)
        self.body_layout.addWidget(install_group)

        model_group = QGroupBox(txt.NAME_DETECTION_MODELS_GROUP)
        model_layout = QVBoxLayout(model_group)
        for lbl, model_id in _SPACY_MODEL_DOWNLOAD_CHOICES:
            model = NAME_MODELS[model_id]
            cb = self.item_box(
                InstallItem(InstallKind.SPACY, model_id), self._label(lbl, model_id, model.size)
            )
            cb.setToolTip(license_tooltip(self._addons.addon_license(model_id)))
            model_layout.addWidget(cb)
        self.body_layout.addWidget(model_group)
        self.body_layout.addStretch(1)

    @staticmethod
    def _label(label: str, model_id: str, size: int) -> str:
        """Return the box label of *model_id*: a download names the bytes it costs.

        A model the app carries needs no size, and its mark comes with the installation check.
        """
        if model_id in BUNDLED_NAME_MODELS:
            return label
        return txt.model_file_label(label, size)

    def pip_packages(self) -> list[str]:
        """Return the pip packages whose box is ticked (spaCy, when it is)."""
        cb = self.checkboxes.get(SPACY_ITEM)
        return [SPACY_ITEM.name] if cb and cb.isChecked() and cb.isEnabled() else []

    def spacy_models(self) -> list[str]:
        """Return the name-detection models whose box is ticked, in the offered order."""
        models: list[str] = []
        for _, model_id in _SPACY_MODEL_DOWNLOAD_CHOICES:
            cb = self.checkboxes.get(InstallItem(InstallKind.SPACY, model_id))
            if cb and cb.isChecked() and cb.isEnabled():
                models.append(model_id)
        return models

    def step_label(self, item: InstallItem) -> str | None:
        """Return how the status line names *item*, or ``None`` when this tab does not own it."""
        if item == SPACY_ITEM:
            return txt.ADDONS_ITEM_SPACY
        if item.kind is InstallKind.SPACY:
            language = _SPACY_MODEL_LANGUAGES.get(item.name)
            return txt.addons_spacy_model(language) if language else txt.ADDONS_ITEM_MULTILINGUAL
        return None

    def preselect(self, entries: Sequence[InstallItem]) -> None:
        """Tick spaCy's box and the model boxes a deep link names.

        A model alone ticks only that model: a tick always means "will be installed", and a
        model does not need spaCy to be downloaded again.
        """
        items = [
            entry for entry in entries if entry.kind is InstallKind.SPACY or entry == SPACY_ITEM
        ]
        self._pending.extend(items)
        tick_enabled(self.checkboxes, items)

    def tick_preselect(self) -> None:
        """Tick the requested boxes again, now that the check knows what is installed."""
        tick_enabled(self.checkboxes, self._pending)
        self._pending.clear()

    def mark_installed(
        self, results: Mapping[InstallItem, bool], bundled: frozenset[str] = frozenset()
    ) -> None:
        """Show whether spaCy and which models are there already, and disable those boxes.

        A model the app carries is never installed by the teacher, so its box is disabled too.
        """
        included = {
            item
            for item in self.checkboxes
            if item.kind is InstallKind.SPACY and item.name in bundled
        }
        apply_installed(self.checkboxes, self.labels, results, included)
