"""Settings → Privacy: what leaves this computer, and how personal info is found and replaced.

The first tab lists the answers the user chose not to be asked about again ("Don't ask
again" before a run that sends content away) and lets them be taken back; the other two tabs
are the personal-info detection and pattern rules of
:class:`~.._anonymizer_config_widget.AnonymizerConfigWidget`.

The detection tab also carries the "hide personal information in the texts shown in this app"
choice.  It is a GUI preference, applied by the main window after OK.

Above the tabs sits the one box about what the app *keeps* on this computer: how much is stored
for earlier runs, deleting it, and how long it may stay
(:class:`~.._stored_results_box.StoredResultsBox`).

Every change on this page is applied with OK, like the rest of the window.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ...domain.anonymization import AnonymizerConfig
from ...domain.install_item import InstallItem
from ...settings_schema import DEFAULTS
from ...texts import privacy as priv
from ...texts import settings as st
from .. import _handles, _html, _theme
from .._anonymizer_config_widget import AnonymizerConfigWidget
from .._privacy_settings import DISPLAY_ANONYMIZED_DEFAULT, FlowAcknowledgements
from ._page import (
    FOCUS_DETECTION,
    FOCUS_PATTERNS,
    FOCUS_SENDING,
    SettingsContext,
    SettingsPage,
    SettingsPageBase,
)
from ._stored_results_box import StoredResultsBox

_TAB_INDEX = {FOCUS_SENDING: 0, FOCUS_DETECTION: 1, FOCUS_PATTERNS: 2}

#: The settings keys behind the anonymizer rules (written through ``AnonymizerConfig``).
ANONYMIZER_KEYS = (
    "anonymizer_primary_model",
    "anonymizer_secondary_model",
    "anonymizer_patterns",
    "anonymizer_hide",
    "anonymizer_keep",
)

#: The one other setting on this page: how long the results of earlier runs stay.
STORED_KEYS = ("results_keep_days",)


class SendingDataTab(QWidget):
    """The remembered "don't ask again" answers, with a working copy changed until OK."""

    def __init__(self, acknowledgements: FlowAcknowledgements, parent: QWidget | None = None):
        super().__init__(parent)
        self._acknowledgements = acknowledgements
        # fingerprint -> readable summary; only written back by apply()
        self._remembered = {
            flow.fingerprint: flow.summary for flow in acknowledgements.remembered()
        }

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(8)

        intro = QLabel(priv.SENDING_INTRO)
        intro.setWordWrap(True)
        layout.addWidget(intro)

        self._heading = QLabel(_html.bold(priv.LIST_HEADING))
        layout.addWidget(self._heading)

        self._list = QListWidget()
        self._list.setObjectName(_handles.ASK_AGAIN_LIST)
        self._list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self._list.setWordWrap(True)
        self._list.setTextElideMode(Qt.TextElideMode.ElideNone)
        self._list.itemSelectionChanged.connect(self._update_buttons)
        layout.addWidget(self._list, stretch=1)

        self._empty = QLabel(priv.NOTHING_REMEMBERED)
        self._empty.setWordWrap(True)
        _theme.set_role(self._empty, _theme.Role.LINE)
        layout.addWidget(self._empty)

        buttons = QHBoxLayout()
        self._forget_selected_btn = QPushButton(priv.ASK_AGAIN_SELECTED)
        self._forget_selected_btn.clicked.connect(self._forget_selected)
        buttons.addWidget(self._forget_selected_btn)
        self._forget_all_btn = QPushButton(priv.ASK_AGAIN_ALL)
        self._forget_all_btn.setObjectName(_handles.ASK_AGAIN_ALL_BUTTON)
        self._forget_all_btn.clicked.connect(self.forget_all)
        buttons.addWidget(self._forget_all_btn)
        buttons.addStretch(1)
        layout.addLayout(buttons)

        note = QLabel(priv.CHANGES_ON_OK)
        _theme.set_role(note, _theme.Role.NOTE)
        layout.addWidget(note)

        log_note = QLabel(priv.LOG_NOTE)
        log_note.setWordWrap(True)
        _theme.set_role(log_note, _theme.Role.NOTE)
        layout.addWidget(log_note)

        self._refresh()

    def remaining_fingerprints(self) -> set[str]:
        """Return the answers that are still remembered (the working copy)."""
        return set(self._remembered)

    def apply(self) -> None:
        """Write the working copy back: answers taken back here are asked about again."""
        self._acknowledgements.keep_only(self._remembered)

    # ── internal ──────────────────────────────────────────────────────────────

    def _refresh(self) -> None:
        self._list.clear()
        for fingerprint, summary in sorted(self._remembered.items(), key=lambda kv: kv[1]):
            item = QListWidgetItem(summary)
            item.setData(Qt.ItemDataRole.UserRole, fingerprint)
            item.setToolTip(summary)
            self._list.addItem(item)
        has_any = bool(self._remembered)
        self._heading.setVisible(has_any)
        self._list.setVisible(has_any)
        self._empty.setVisible(not has_any)
        self._update_buttons()

    def _update_buttons(self) -> None:
        self._forget_selected_btn.setEnabled(bool(self._list.selectedItems()))
        self._forget_all_btn.setEnabled(bool(self._remembered))

    def _forget_selected(self) -> None:
        for item in self._list.selectedItems():
            self._remembered.pop(str(item.data(Qt.ItemDataRole.UserRole)), None)
        self._refresh()

    def forget_all(self) -> None:
        """Take back every answer in the working copy; OK writes it."""
        self._remembered.clear()
        self._refresh()


class PrivacyPage(SettingsPageBase):
    """Sending data away + personal-info detection + patterns."""

    page = SettingsPage.PRIVACY
    title = st.PAGE_PRIVACY
    description = st.PAGE_INTRO_PRIVACY

    def __init__(self, context: SettingsContext, parent: QWidget | None = None) -> None:
        super().__init__(context, parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self._stored = StoredResultsBox(context)
        layout.addWidget(self._stored)

        self._rules = AnonymizerConfigWidget(
            context.language,
            context.anonymizer_config,
            context.anonymization,
            context.addons,
            self,
        )
        self._rules.validity_changed.connect(self.validity_changed.emit)

        self._sending_tab = SendingDataTab(context.acknowledgements)
        tabs = self._rules.tabs()
        tabs.setTabText(0, priv.PAGE_TAB_DETECTION)
        tabs.setTabText(1, priv.PAGE_TAB_PATTERNS)
        tabs.insertTab(0, self._sending_tab, priv.PAGE_TAB_SENDING)
        tabs.setCurrentIndex(0)
        layout.addWidget(self._rules, stretch=1)
        self._available = context.privacy_available
        self._build_showing_texts_group(context.display_anonymized, context.privacy_available)

    def _build_showing_texts_group(self, checked: bool, available: bool) -> None:
        """Add the "hide personal information" choice above the detection models.

        It sits on the detection tab because hiding *uses* these detection settings, and the
        preview below shows the effect straight away.
        """
        group = QGroupBox(priv.SHOWING_TEXTS_GROUP)
        layout = QVBoxLayout(group)
        self._hide_personal_cb = QCheckBox(priv.HIDE_PERSONAL_INFO_CHECKBOX)
        self._hide_personal_cb.setChecked(checked and available)
        self._hide_personal_cb.setEnabled(available)
        self._hide_personal_cb.setToolTip(
            priv.HIDE_PERSONAL_INFO_TIP if available else priv.HIDE_PERSONAL_INFO_UNAVAILABLE_TIP
        )
        layout.addWidget(self._hide_personal_cb)
        self._rules.detection_layout().insertWidget(0, group)

    # ── public API ────────────────────────────────────────────────────────────

    def stored_results(self) -> StoredResultsBox:
        """Return the box about what the app stored for earlier runs."""
        return self._stored

    def anonymizer_config(self) -> AnonymizerConfig | None:
        """Return the ``AnonymizerConfig`` as currently shown."""
        return self._rules.anonymizer_config

    def display_anonymized(self) -> bool:
        """Whether the app should show placeholders instead of names (read after OK)."""
        return self._hide_personal_cb.isChecked()

    def hide_personal_checkbox(self) -> QCheckBox:
        """Return the "hide personal information in the texts shown" checkbox."""
        return self._hide_personal_cb

    def sending_tab(self) -> SendingDataTab:
        """Return the "Sending data away" tab."""
        return self._sending_tab

    def rules(self) -> AnonymizerConfigWidget:
        """Return the detection and pattern rules widget."""
        return self._rules

    # ── page protocol ─────────────────────────────────────────────────────────

    def load(self, values: Mapping[str, Any]) -> None:
        """Show the retention; the rules come in through the context."""
        self._stored.load(values)

    def owned_keys(self) -> frozenset[str]:
        return frozenset(ANONYMIZER_KEYS + STORED_KEYS)

    def restore_defaults(self) -> None:
        """Reset the detection models, the patterns, the "hide names" choice and the retention.

        The remembered answers go too: after a reset the app asks before it sends, which is the
        safe direction.
        """
        from ...domain.anonymization import DEFAULT_PATTERNS  # noqa: PLC0415

        self._rules.set_config(
            AnonymizerConfig(
                primary_model=DEFAULTS["anonymizer_primary_model"] or None,
                secondary_model=DEFAULTS["anonymizer_secondary_model"],
                patterns=tuple(DEFAULT_PATTERNS),
            )
        )
        if self._available:
            self._hide_personal_cb.setChecked(DISPLAY_ANONYMIZED_DEFAULT)
        self._stored.load({"results_keep_days": DEFAULTS["results_keep_days"]})
        self._sending_tab.forget_all()

    def apply(self) -> None:
        """Write back the remembered answers taken back on the first tab."""
        self._sending_tab.apply()

    def is_valid(self) -> bool:
        return self._rules.is_valid()

    def focus(self, focus: str, preselect: Sequence[InstallItem] = ()) -> None:
        _ = preselect
        index = _TAB_INDEX.get(focus)
        if index is not None:
            self._rules.tabs().setCurrentIndex(index)

    def on_shown(self) -> None:
        """Look again at what is stored, and whether a run holds the deletion back."""
        self._stored.refresh()

    def on_downloads_finished(self) -> None:
        self._rules.reload_models()

    def shutdown(self) -> None:
        self._rules.shutdown()

    def values(self) -> dict[str, Any]:
        """The rules are handed back through :meth:`anonymizer_config`; the retention is here."""
        return {"results_keep_days": self._stored.keep_days()}
