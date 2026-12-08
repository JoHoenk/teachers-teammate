"""The privacy view of the Check tab: names hidden in the texts, and what a file sent.

The window lays the tab out; this controller owns the eye setting and whether it may be
offered at all, the hiding job that runs behind the preview, the rules *Hide this* and
*Don't hide this* write, and the "What is sent for this file" report.  It talks to the Check
tab through :class:`CheckController` and reaches into no widget of the window.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject
from PySide6.QtWidgets import QDialog, QLabel, QVBoxLayout, QWidget

from ..application.anonymization import AnonymizationService
from ..application.data_flow import DataFlowService
from ..application.documents import DocumentQueries, SentKind, SentTexts
from ..domain.anonymization import AnonymizerConfig
from ..messages import message_of
from ..texts import check as check_text
from ..texts import dialogs as dlg
from ..texts import privacy
from ._background import LatestTask
from ._check_controller import CheckController
from ._error_text import spacy_problem
from ._errors import show_failure, show_notice
from ._panel_values import PanelValues
from ._privacy_settings import display_anonymized, set_display_anonymized
from ._queue_model import QueueModel
from ._what_is_sent_dialog import WhatIsSentDialog


@dataclass(frozen=True)
class PrivacyHooks:
    """What the privacy view asks of the window it belongs to, as the window hands it over."""

    say: Callable[[str], None]
    """Say a line in the status bar."""
    save_settings: Callable[[], None]
    """Write the settings file quietly, so a rule written here survives the next start."""
    rules_changed: Callable[[], None]
    """A rule of the anonymizer changed: what the queue says about stored results may too."""


@dataclass(frozen=True)
class PrivacyView:
    """The Check tab the privacy view belongs to, and what it reads and writes around it."""

    values: PanelValues
    queue: QueueModel
    check: CheckController
    settings_store: Callable[[], Any]
    """The settings the "View" choice is written to."""


class PrivacyViewController(QObject):
    """Whether names can be hidden, the hiding of the open text, and what a file sent."""

    def __init__(
        self,
        window: QWidget,
        *,
        anonymization: AnonymizationService,
        data_flow: DataFlowService,
        documents: DocumentQueries,
        view: PrivacyView,
        hooks: PrivacyHooks,
    ) -> None:
        super().__init__(window)
        self._window = window
        self._anonymization = anonymization
        self._data_flow = data_flow
        self._documents = documents
        self._values = view.values
        self._queue = view.queue
        self._check = view.check
        self._page = view.check.page
        self._settings_store = view.settings_store
        self._hooks = hooks
        #: The "Hide personal information in texts" view setting (not part of Config).
        self._display_anonymized = display_anonymized(self._settings_store)
        #: Whether the texts can be hidden for the current document language.
        self._available = True
        #: The text and language of the running hiding job, to not start it twice.
        self._anonymize_key: tuple[str, str, AnonymizerConfig | None] | None = None
        self._anonymize_running = False
        self._anonymize_task = LatestTask(self)
        self._sent_texts_task = LatestTask(self)
        self._last_sent_texts: SentTexts | None = None
        self._page.set_display_anonymized(self._display_anonymized)
        # The eye button and the texts the preview asks about are this controller's own.
        self._page.display_anonymized_changed.connect(self.apply_display_anonymized)
        self._page.anonymization_needed.connect(self.on_anonymization_needed)
        self._page.hide_requested.connect(self.on_hide_requested)
        self._page.keep_requested.connect(self.on_keep_requested)

    @property
    def display_anonymized(self) -> bool:
        """Whether the texts are shown with the names hidden."""
        return self._display_anonymized

    @property
    def privacy_available(self) -> bool:
        """Whether names can be hidden for the current document language."""
        return self._available

    @property
    def last_sent_texts(self) -> SentTexts | None:
        """The report of the last "What is sent" question, for callers and tests to read."""
        return self._last_sent_texts

    # ── the setting ──────────────────────────────────────────────────────

    def apply_display_anonymized(self, enabled: bool) -> None:
        """Store the view setting and show the texts accordingly.

        Called by the eye button in the preview panel and by Settings → Privacy, so both
        stay in step and the preference survives a restart.  Hiding is only ever turned on
        while it is possible, so the button and the texts never disagree.
        """
        self.store_display_anonymized(bool(enabled) and self._available)

    def store_display_anonymized(self, enabled: bool) -> None:
        """Remember the wish for the view as it is, even before it can be carried out.

        The Setup Assistant sets it while the name detection is still on its way; the view
        follows as soon as hiding is possible (:meth:`refresh_availability`).
        """
        set_display_anonymized(self._settings_store, enabled)
        self._display_anonymized = enabled
        self._page.set_display_anonymized(enabled)

    def refresh_availability(self) -> None:
        """Enable the setting only while personal information can actually be hidden.

        Needs the Privacy add-on and the spaCy models the view would load, resolved the way a
        run resolves them — so a chosen primary model counts.  Asked every time instead of
        cached: the answer is cheap, and a cache is what went stale when a download finished
        after the window that started it had closed.
        """
        available = self._anonymization.anonymizer_available(
            self._values.lookup_language(), self._values.build_anonymizer_config()
        )
        self._available = available
        self._page.set_display_anonymized_available(
            available, run_hides=self._values.lookup_config().anonymizer.enabled
        )
        if available:
            # The wish wins over the answer: it was read from the settings before the first
            # check, and a missing add-on must not lose it.
            self._page.set_display_anonymized(self._display_anonymized)
        self._check.edits.refresh_copy_state()

    # ── the hiding behind the preview ────────────────────────────────────

    def on_anonymization_needed(self, transcription: str) -> None:
        """Start hiding the personal information of the text the preview shows."""
        if not transcription.strip():
            self._page.set_anonymization({})
            return
        language = self._values.lookup_language()
        anon_config = self._values.build_anonymizer_config()
        key = (transcription, language, anon_config)
        if self._anonymize_running and self._anonymize_key == key:
            return  # already being worked out, with these rules
        self._anonymize_key = key
        self._anonymize_running = True

        def _anonymize() -> object:
            return self._anonymization.anonymize_text(transcription, language, anon_config)

        def _on_done(result: object, error: BaseException | None) -> None:
            self._finish_anonymization(result, error)

        # Only the latest request counts: a slow result for a text the preview already left
        # is dropped, and no thread object can be destroyed while it still runs.
        self._anonymize_task.submit(_anonymize, _on_done)

    def _finish_anonymization(self, payload: object, error: BaseException | None) -> None:
        """Hand the placeholders to the Check tab (only the newest request gets here)."""
        self._anonymize_key = None
        self._anonymize_running = False
        if error is not None or not isinstance(payload, tuple) or len(payload) != 2:
            reason = (
                (spacy_problem(error) or str(error)) if error is not None else dlg.UNKNOWN_ERROR
            )
            self._page.set_anonymization({}, error=reason)
            return
        anonymized, raw_mapping = payload
        mapping = (
            {str(key): str(value) for key, value in raw_mapping.items()}
            if isinstance(raw_mapping, dict)
            else {}
        )
        # The text goes with the map: it is the string a request is built from, not a re-masked
        # copy of the transcription, which would miss a name the model spelled differently.
        self._page.set_anonymization(mapping, text=str(anonymized or ""))

    # ── what is hidden from now on ───────────────────────────────────────

    def on_hide_requested(self, literal: str) -> None:
        """Hide *literal* in what later runs send, and say so."""
        self._change_hiding(literal, hide=True)

    def on_keep_requested(self, literal: str) -> None:
        """Send *literal* as written from now on, and say so."""
        self._change_hiding(literal, hide=False)

    def _change_hiding(self, literal: str, *, hide: bool) -> None:
        """Write one rule of the anonymizer's settings, then ask for the placeholders again.

        No text and no stored result changes: the rule says what the next send does, and a
        result stored under other privacy settings keeps saying that it was
        (:class:`~..domain.teacher_work.SentRecord`).
        """
        literal = literal.strip()
        before = self._values.build_anonymizer_config()
        if not literal or before is None:
            return
        sent = self._page.sent_kind in (SentKind.SENT, SentKind.SENT_HIDDEN_HERE)
        changed = self._anonymization.with_hiding(before, literal, hide=hide)
        if changed != before:
            self._values.update_anonymizer_config(changed)
            self._hooks.save_settings()
            self._hooks.rules_changed()
            self._page.forget_anonymization()
        self._hooks.say(self._said(literal, hide=hide, sent=sent))

    def _said(self, literal: str, *, hide: bool, sent: bool) -> str:
        """Return the status-bar line for a rule just written, *sent* while a proofreading stands."""
        line = (
            check_text.hiding_from_now_on(literal)
            if hide
            else check_text.keeping_from_now_on(literal)
        )
        return f"{line} {check_text.NEXT_PROOFREADING_ONLY}" if sent else line

    # ── what is sent for one file ────────────────────────────────────────

    def on_what_is_sent_requested(self, source_id: str) -> None:
        """Open "What is sent for this file…" for one row of the results table."""
        row = self._queue.row_for(source_id)
        name = row.name if row is not None else Path(source_id).name
        if not self._queue.has_text(source_id):
            show_notice(self._window, privacy.what_is_sent_without_text())
            return

        config = self._values.lookup_config()

        busy = QDialog(self._window)
        busy.setWindowTitle(privacy.what_is_sent_title(name))
        busy_vbox = QVBoxLayout(busy)
        busy_vbox.addWidget(QLabel(privacy.WHAT_IS_SENT_WORKING))

        def _describe() -> object:
            # The stored results say what really went out; the report says what would go next.
            view = self._documents.load_view(config, Path(source_id))
            if view is None:
                return None
            return self._documents.describe_sent_texts(config, view)

        def _on_done(result: object, error: BaseException | None) -> None:
            busy.accept()
            if error is not None:
                show_failure(
                    self._window,
                    privacy.what_is_sent_failed(spacy_problem(error) or str(message_of(error))),
                    error,
                )
                return
            if not isinstance(result, SentTexts):
                show_notice(self._window, privacy.what_is_sent_unreadable())
                return
            self.show_what_is_sent(result, name)

        self._sent_texts_task.submit(_describe, _on_done)
        busy.exec()

    def show_what_is_sent(self, report: SentTexts, name: str) -> None:
        """Show the report for one file, remembering it so tests and callers can read it."""
        self._last_sent_texts = report
        WhatIsSentDialog(
            report,
            sent_location=self._data_flow.sent_location,
            file_name=name,
            parent=self._window,
        ).exec()

    def shutdown(self) -> None:
        """Drop the background work when the window closes."""
        self._sent_texts_task.cancel()
        self._anonymize_task.cancel()
