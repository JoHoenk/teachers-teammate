"""What a teacher changes about the open document: its two texts, its mark, its copy, its file.

The Check tab's other half — which document is open, and what the strip above it says — is
:class:`~teachers_teammate.gui._check_controller.CheckController`.  This object is handed the
document that tab shows and answers the work done to it.  The controller holds this object; this
object reaches back only through :class:`EditHooks`.
"""

from __future__ import annotations

from collections.abc import Callable
import dataclasses
import logging
from pathlib import Path

from PySide6.QtWidgets import QApplication, QWidget

from ..application.documents import (
    AnonymizeText,
    DocumentCommands,
    DocumentQueries,
    ExportService,
    WorkNotSavedError,
    source_id_of,
)
from ..config import Config
from ..messages import kind_of, message_of
from ..texts import dialogs as dlg
from ._background import run_in_background
from ._error_text import spacy_problem
from ._errors import show_failure
from ._export_menu import ExportKind
from ._panel_values import PanelValues
from .check import CheckPage, CopyKind, CopyState

_logger = logging.getLogger(__name__)

#: Which part of the teacher's work a typed edit writes.
_RAW = "raw"
_CORRECTED = "corrected"


@dataclasses.dataclass(frozen=True)
class EditHooks:
    """What the editing half asks of the tab it belongs to."""

    current: Callable[[], str]
    """The document the tab shows, or ``""`` when none is open."""
    position: Callable[[str], tuple[int, int]]
    """Where a document sits among the ones the tab can open."""
    sync_row: Callable[[str], None]
    """Show what the store says about one document in its row."""
    reload: Callable[[str], bool]
    """Show a document again, with what the store says about it now; whether it could."""
    update_tab: Callable[[], None]
    """Label both tabs again."""
    privacy_available: Callable[[], bool]
    """Whether names can be hidden for the current document language."""
    has_text: Callable[[str], bool]
    """Whether the queue holds a transcription of this document."""
    export: Callable[[list[str], ExportKind], None]
    """Save the texts of these documents the way the window saves them."""


class CheckEdits:
    """The open document's texts as the teacher changes them, and what their copy offers."""

    def __init__(
        self,
        window: QWidget,
        *,
        documents: DocumentQueries,
        commands: DocumentCommands,
        export: ExportService,
        page: CheckPage,
        values: PanelValues,
        hooks: EditHooks,
    ) -> None:
        self._window = window
        self._documents = documents
        self._commands = commands
        self._export = export
        self._page = page
        self._values = values
        self._hooks = hooks
        #: What the Copy menu offers for the open document, so a privacy change can redraw it.
        self._copy_state: CopyState | None = None

    def _config(self) -> Config:
        """Return the settings to read the store with, also while they are incomplete."""
        return self._values.config_or_lookup()

    # ── What the teacher marks and types ─────────────────────────────────

    def on_item_shown(self, key: str) -> None:
        """An item became the one the card shows: record that the teacher looked at it.

        Stored at once, a few KB, and never undone.  Looking at an item is not work a run has to
        keep, so it does not make the proofreading one to keep.
        """
        source_id = self._hooks.current()
        if not source_id or not self._page.mark_looked_at(key):
            return
        self._commands.mark_looked_at(self._config(), source=Path(source_id), keys=[key])

    def on_checked_toggled(self, checked: bool) -> None:
        """The teacher pressed *Checked*: store the decision and show what the store says.

        The toggle marks what the document has now — the corrections with a proofreading, the
        transcription without one — and is its own undo.  It does not move to the next document;
        ▶ does.  A typed edit is stored first, so the mark names the text the teacher sees.
        """
        source_id = self._hooks.current()
        if not source_id:
            return
        self._page.flush_pending_edit()
        source = Path(source_id)
        try:
            config = self._values.to_config()
        except ValueError as exc:
            # Without folders there is no store to write to: the button goes back to what the
            # document says, not to what was pressed.
            show_failure(self._window, dlg.checked_not_saved(), exc)
            self._page.refresh_checked()
            return
        try:
            view = self._commands.set_checked(config, source=source, checked=checked)
        except WorkNotSavedError as exc:
            # The command logged the refusal; it is an expected event, not a bug to log again.
            show_failure(self._window, dlg.work_not_saved(exc.name, too_new=exc.too_new))
            self._page.refresh_checked()
            return
        if view is None:
            show_failure(self._window, dlg.checked_not_saved())
            # The button goes back to what the store says, not to what was pressed.
            self._hooks.reload(source_id)
            return
        doc = self._documents.check_document(config, source)
        self._hooks.sync_row(source_id)
        if doc is not None:
            self._page.update_document(doc)
        self._hooks.update_tab()

    def on_transcription_edited(self, edited_text: str) -> None:
        """The transcription was typed into: store it and show what the store now says."""
        self._store_edit(_RAW, edited_text)

    def on_corrected_text_edited(self, edited_text: str) -> None:
        """The final text was typed into: store it and show what the store now says."""
        self._store_edit(_CORRECTED, edited_text)

    def _store_edit(self, kind: str, edited_text: str) -> None:
        """Store one typed edit of the open document, then show the document it left behind.

        One handler for both texts: they differ only in which part of the teacher's work the
        store writes, and everything after it — the row, the page, the tab label — is the same.
        """
        selected = self._edit_target()
        if selected is None:
            return
        source, has_text = selected
        if kind == _CORRECTED and not has_text:
            return
        try:
            config = self._values.to_config()
        except ValueError as exc:
            _logger.warning("Cannot store the edit of %s: %s", source.name, kind_of(exc))
            return
        source_id = source_id_of(source)
        try:
            if kind == _RAW:
                view = self._commands.edit_transcription(config, source=source, text=edited_text)
            else:
                view = self._commands.edit_corrected(config, source=source, text=edited_text)
        except WorkNotSavedError as exc:
            # What was typed stays in the text view, so the teacher can still copy it.  The
            # command logged the refusal.
            show_failure(self._window, dlg.work_not_saved(exc.name, too_new=exc.too_new))
            return
        if view is None:
            return
        # One read of the stored state serves the row and the page.
        doc = self._documents.check_document(config, source)
        self._hooks.sync_row(source_id)
        if doc is None:
            return
        if kind == _RAW:
            # The fix may have carried the proofreading over, or taken it: the page says which.
            self._page.show_document(
                doc, *self._hooks.position(source_id), typed=True, fix=view.reading_fix
            )
            self.show_copy_state(doc.transcription, doc.corrected)
        else:
            self._page.update_document(doc)
        self._hooks.update_tab()

    def _edit_target(self) -> tuple[Path, bool] | None:
        """Resolve the open document to its input path and whether it has a transcription.

        An edit belongs to the document the Check tab shows, not to the selected row: the
        selection is how a run picks its documents, and the two may differ.
        """
        source_id = self._hooks.current()
        if not source_id:
            return None
        source = Path(source_id)
        if not source.exists():
            return None
        return source, self._hooks.has_text(source_id)

    # ── The Copy menu of the open document ───────────────────────────────

    def show_copy_state(self, transcription: str, corrected: str) -> None:
        """Say what the Copy menu may offer for a document with these texts."""
        self._copy_state = CopyState(
            has_raw=bool(transcription.strip()),
            has_corrected=bool(corrected.strip()),
            can_hide_names=self._hooks.privacy_available(),
        )
        self._page.set_copy_state(self._copy_state)

    def refresh_copy_state(self) -> None:
        """Bring the Copy menu of the open document up to date (names may now be hideable)."""
        if self._copy_state is None:
            return
        self._page.set_copy_state(
            CopyState(
                has_raw=self._copy_state.has_raw,
                has_corrected=self._copy_state.has_corrected,
                can_hide_names=self._hooks.privacy_available(),
            )
        )

    def on_copy_requested(self, kind: CopyKind) -> None:
        """Put the open document's text on the clipboard, as the Copy menu asked."""
        source_id = self._hooks.current()
        if not source_id:
            return
        self._page.flush_pending_edit()  # a typed edit must be in the text that is copied
        try:
            config = self._values.to_config()
        except ValueError as exc:
            _logger.warning("Cannot copy the text of %s: %s", Path(source_id).name, kind_of(exc))
            return
        # The text comes from the stored document, so a copy carries what the Check tab shows.
        view = self._documents.load_view(config, Path(source_id))
        if view is None:
            return
        if not kind.is_anonymized:
            QApplication.clipboard().setText(
                self._export.text_for_copy(view, corrected=kind.is_corrected)
            )
            self._page.show_copied()
            return
        hide = AnonymizeText(self._values.lookup_language(), self._values.build_anonymizer_config())

        def _copy() -> object:
            return self._export.text_for_copy(view, corrected=kind.is_corrected, anonymize=hide)

        def _on_done(result: object, error: BaseException | None) -> None:
            if error is not None:
                show_failure(
                    self._window,
                    dlg.copy_failed(spacy_problem(error) or str(message_of(error))),
                    error,
                )
                return
            QApplication.clipboard().setText(str(result))
            self._page.show_copied()

        # Hiding names runs spaCy, which is not a job for the GUI thread.
        run_in_background(_copy, _on_done, owner=self._window)

    def on_save_requested(self, kind: ExportKind) -> None:
        """Save the open document's text through the window's own export path."""
        source_id = self._hooks.current()
        if not source_id:
            return
        self._page.flush_pending_edit()
        self._hooks.export([source_id], kind)
