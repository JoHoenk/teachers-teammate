"""Results table: per-file per-stage status and duration.

The table shows the queue (:class:`~._queue_model.QueueModel`): what the store says about each file
and what the run is doing with it right now.  It keeps no texts of its own: an action that needs
one reads the document through the service.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

from PySide6.QtCore import QEvent, QItemSelection, QItemSelectionModel, QObject, QPoint, Qt, Signal
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QTableWidget,
    QTableWidgetItem,
    QWidget,
)

from ..application.documents import QueueEntry, StageState
from ..domain.data_location import SentRecord, SentStatus, StageLocation
from ..domain.stages import Stage
from ..texts import dialogs as dlg
from ..texts import main_window as win
from ..texts import privacy as privacy_text
from . import _handles, _theme
from ._errors import show_failure
from ._export_menu import build_export_menu
from ._qt import present
from ._queue_model import LiveState, QueueModel, is_cut_short
from ._types import StageStatus


class _HoverDelegate(QStyledItemDelegate):
    """Item delegate that highlights the entire hovered row."""

    def __init__(self, table: ResultsTable) -> None:
        super().__init__(table)
        self._table = table

    def paint(self, painter: Any, option: QStyleOptionViewItem, index: Any) -> None:
        if index.row() == self._table.hovered_row and not (
            option.state & QStyle.StateFlag.State_Selected
        ):
            painter.save()
            painter.fillRect(option.rect, QColor(*_theme.HOVER_WASH))
            painter.restore()
        super().paint(painter, option, index)


class _ViewportLeaveFilter(QObject):
    """Resets the table's hovered_row when the mouse leaves the viewport."""

    def __init__(self, table: ResultsTable) -> None:
        super().__init__(table)
        self._table = table

    def eventFilter(self, _obj: QObject | None, event: QEvent | None) -> bool:
        if event is not None and event.type() == QEvent.Type.Leave:
            self._table.hovered_row = -1
            self._table.viewport().update()
        return False


class ResultsTable(QTableWidget):
    """Table of processed files: name, per-stage status, and duration.

    Columns: File | OCR | Correction | Evaluation | Checked | Duration | Open

    Each stage cell shows what the store says (``-`` or ``✓``), or what the run is doing with
    it (``▶``, ``✗``, ``stopped``, ``skipped``).
    """

    check_requested = Signal(str)  # source_id: open this document in the Check tab
    stage_run_requested = Signal(list, str)
    what_is_sent_requested = Signal(str)  # source_id
    export_requested = Signal(list, object)  # list[str] source_ids, ExportKind

    _COL_FILE = 0
    _COL_OCR = 1
    _COL_CORRECTION = 2
    _COL_EVALUATION = 3
    _COL_CHECKED = 4
    _COL_DURATION = 5
    _COL_PREVIEW = 6
    _ROLE_SOURCE = Qt.ItemDataRole.UserRole + 5
    _ROLE_NOTE = Qt.ItemDataRole.UserRole + 10  # str: the cell's own tooltip text

    _STAGE_ACTIVE_COLORS: ClassVar[dict[int, str]] = {
        _COL_OCR: _theme.STAGE_OCR,
        _COL_CORRECTION: _theme.STAGE_PROOFREADING,
        _COL_EVALUATION: _theme.STAGE_EVALUATION,
    }

    def __init__(
        self,
        queue: QueueModel,
        parent: QWidget | None = None,
        *,
        sent_location: Callable[[SentRecord], StageLocation],
    ) -> None:
        """Create the table, showing *queue* from now on and whenever it changes.

        Args:
            queue: The files of the run and what it is doing with them.
            parent: The widget the table lives in.
            sent_location: Says where a stored result was made.  The window passes the data-flow
                service's answer, so the tooltip and the privacy badge cannot disagree.
        """
        super().__init__(0, 7, parent)
        self._queue = queue
        self._sent_location = sent_location
        #: Where the text of a stage goes, keyed by stage name; shown as a cell tooltip.
        self._stage_tooltips: dict[str, str] = {}
        self.setHorizontalHeaderLabels(
            [
                win.FILE_COLUMN,
                win.RECOGNITION_COLUMN,
                win.PROOFREADING_COLUMN,
                win.CONTENT_REVIEW_COLUMN,
                win.CHECKED_COLUMN,
                win.DURATION_COLUMN,
                win.OPEN_COLUMN,
            ]
        )
        _header = present(self.horizontalHeader(), "header")
        _header.setStretchLastSection(False)
        _header.setDefaultSectionSize(90)
        self.setColumnWidth(self._COL_FILE, 200)
        self.setColumnWidth(self._COL_OCR, 80)
        self.setColumnWidth(self._COL_CORRECTION, 95)
        self.setColumnWidth(self._COL_EVALUATION, 100)
        self.setColumnWidth(self._COL_CHECKED, 95)
        self.setColumnWidth(self._COL_DURATION, 80)
        self.setColumnWidth(self._COL_PREVIEW, 120)
        self.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.setSelectionMode(QTableWidget.SelectionMode.ExtendedSelection)
        self.setAlternatingRowColors(False)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.cellDoubleClicked.connect(self._on_cell_double_clicked)
        self.customContextMenuRequested.connect(self._on_context_menu_requested)
        _v_header = self.verticalHeader()
        if _v_header is not None:
            _v_header.setDefaultSectionSize(36)
        self._output_dir: Path | None = None
        self._row_by_source: dict[str, int] = {}
        self.hovered_row: int = -1
        self.viewport().setMouseTracking(True)
        self.setItemDelegate(_HoverDelegate(self))
        self.viewport().installEventFilter(_ViewportLeaveFilter(self))
        queue.shown_by(self._show)

    def mouseMoveEvent(self, event: Any) -> None:
        row = self.indexAt(event.pos()).row()
        if row != self.hovered_row:
            self.hovered_row = row
            self.viewport().update()
        super().mouseMoveEvent(event)

    def set_output_dir(self, path: Path) -> None:
        self._output_dir = path

    def get_output_dir(self) -> Path | None:
        return self._output_dir

    # ── Showing the queue ─────────────────────────────────────────────────

    def _show(self, source_ids: frozenset[str] | None) -> None:
        """Draw what the queue changed: the rows of *source_ids*, or every row when ``None``.

        The queue calls it one draw at a time, so a change made while a draw selects rows is
        drawn afterwards.
        """
        if source_ids is None or not source_ids <= self._row_by_source.keys():
            self._show_queue()
            return
        for source_id in source_ids:
            self._draw_row(source_id)
        self.resizeColumnToContents(self._COL_DURATION)

    def _show_queue(self) -> None:
        """Draw every row of the queue, adding or dropping rows when its files changed.

        The rows the teacher selected stay selected.
        """
        selected = set(self.selected_source_ids())
        wanted = self._queue.queued_source_ids()
        if self._lay_out_rows(wanted):
            self.resizeColumnToContents(self._COL_FILE)
        for source_id in wanted:
            self._draw_row(source_id)
        self.resizeColumnToContents(self._COL_DURATION)
        self._select_rows(
            [self._row_by_source[sid] for sid in selected if sid in self._row_by_source]
        )

    def _lay_out_rows(self, wanted: list[str]) -> bool:
        """Give the table one row per id of *wanted*, in that order; ``True`` when it changed."""
        current = [self.source_id_for_row(row) for row in range(self.rowCount())]
        if current == wanted:
            return False
        self.setRowCount(0)
        self._row_by_source.clear()
        for source_id in wanted:
            row = self._queue.row_for(source_id)
            self._add_row(source_id, "" if row is None else row.name)
        return True

    def set_stage_tooltips(self, tooltips: dict[str, str]) -> None:
        """Say where each stage's text goes; *tooltips* is keyed by stage name.

        The text of a cell keeps its own message (an unclear count, a warning or an error):
        the stage line is put in front of it, so neither replaces the other.
        """
        self._stage_tooltips = dict(tooltips)
        self._queue.redraw()

    # ── Drawing one row ───────────────────────────────────────────────────

    def _draw_row(self, source_id: str) -> None:
        """Draw one row: the store's answer, with the run's state on top of it."""
        index = self._row_by_source.get(source_id)
        row = self._queue.row_for(source_id)
        if index is None or row is None:
            return
        live = self._queue.live_for(source_id)
        self._draw_stage_cells(index, row, live)
        self._draw_checked(index, row)
        self._draw_duration(index, live)
        self._draw_tint(index, live)

    def _draw_stage_cells(self, index: int, row: QueueEntry, live: LiveState) -> None:
        """Draw the three stage cells of *index*; the queue says what each one is."""
        statuses = self._queue.stage_statuses(row.source_id)
        for (col, stage, state), status in zip(
            (
                (self._COL_OCR, Stage.OCR, row.ocr),
                (self._COL_CORRECTION, Stage.CORRECTION, row.correction),
                (self._COL_EVALUATION, Stage.EVALUATION, row.evaluation),
            ),
            statuses,
            strict=True,
        ):
            if status is StageStatus.SKIPPED:
                self._set_skipped_cell(
                    index, live.warning or self._queue.skipped_reason(row.source_id)
                )
            elif status is StageStatus.RUNNING:
                self._set_stage_cell(index, col, win.RUNNING_MARK, self._STAGE_ACTIVE_COLORS[col])
            elif status is StageStatus.ERROR:
                self._set_stage_cell(index, col, win.ERROR_MARK, _theme.ERROR)
                if live.warning:
                    self._set_error_info_widget(index, col, live.warning)
            elif status is StageStatus.STOPPED:
                self._set_stage_cell(index, col, win.STOPPED_TEXT, _theme.MUTED)
                cell = self.item(index, col)
                if cell is not None:
                    cell.setFont(_theme.font(_theme.Role.SMALL))
                self._set_note(index, col, live.warning)
            else:
                self._draw_settled_cell(index, col, stage, state, status, live)
            if col == self._COL_CORRECTION and status in (StageStatus.DONE, StageStatus.PENDING):
                self._draw_correction_badges(index, row, live)

    def _draw_settled_cell(
        self,
        index: int,
        col: int,
        stage: str,
        state: StageState,
        status: StageStatus,
        live: LiveState,
    ) -> None:
        """Draw a cell the run is not working on: done, pending, or done with the run's warning."""
        if (
            live.warning
            and live.stage == stage
            and not (live.failed or live.stopped)
            and state in (StageState.DONE, StageState.KEPT)
        ):
            # The stage ran but fell back (e.g. the proofreading kept the original text).
            # Only while the store still has its result: a result that went stale since
            # shows as stale, not as the warning of the run that made it.
            self._set_warning_info_widget(index, col, live.warning)
        elif status is StageStatus.DONE:
            colour = _theme.SUCCESS if live.finished else _theme.SUCCESS_STORED
            self._set_stage_cell(index, col, win.DONE_MARK, colour)
        else:
            self._set_stage_cell(index, col, win.PENDING_MARK, _theme.MUTED)

    def _draw_correction_badges(self, index: int, row: QueueEntry, live: LiveState) -> None:
        """Add the ``?n`` badge and the *kept* note to a done proofreading cell."""
        item = self.item(index, self._COL_CORRECTION)
        if item is None or self.cellWidget(index, self._COL_CORRECTION) is not None:
            # A cell widget carries the warning/error info; the notes would be hidden.
            return
        symbol = self._stage_symbol(index, self._COL_CORRECTION)
        if not symbol.startswith(win.DONE_MARK):
            return
        kept = row.correction is StageState.KEPT
        badges = [
            badge
            for badge in (win.unclear_badge(row.unclear_count), win.KEPT_NOTE if kept else "")
            if badge
        ]
        item.setText(" ".join([symbol, *badges]))
        notes = [
            note
            for note in (
                win.filter_unclear_label(row.unclear_count) if row.unclear_count else "",
                win.KEPT_TOOLTIP if kept else "",
            )
            if note
        ]
        self._set_note(index, self._COL_CORRECTION, "\n\n".join(notes))
        self._compose_tooltip(item, self._COL_CORRECTION, row, live)

    def _draw_checked(self, index: int, row: QueueEntry) -> None:
        item = self.item(index, self._COL_CHECKED)
        if item is not None:
            item.setText(win.checked_cell_label(row.checked))

    def _draw_duration(self, index: int, live: LiveState) -> None:
        item = self.item(index, self._COL_DURATION)
        if item is not None:
            item.setText("" if live.duration_s is None else f"{live.duration_s:.1f} s")

    def _draw_tint(self, index: int, live: LiveState) -> None:
        """Tint the row for at-a-glance overall status."""
        if live.skipped or live.stopped:
            brush = QBrush(QColor(_theme.ROW_NEUTRAL))  # skipped or stopped: no green, no red
        elif live.finished:
            brush = QBrush(QColor(_theme.ROW_ERROR if live.failed else _theme.ROW_SAVED))
        else:
            brush = QBrush()
        self._tint_row(index, brush)

    def _set_stage_cell(self, row: int, col: int, symbol: str, color: str) -> None:
        self.removeCellWidget(row, col)
        item = self.item(row, col)
        if item is not None:
            item.setText(symbol)
            self._set_note(row, col, "")  # a new status drops the old ``?n`` badge's note
            item.setForeground(QColor(color))
            item.setFont(_theme.font(_theme.Role.SYMBOL))

    def _stage_symbol(self, row: int, col: int) -> str:
        """Return the status symbol of a stage cell, without a trailing ``?n`` badge."""
        item = self.item(row, col)
        return item.text().split(maxsplit=1)[0] if item is not None and item.text() else ""

    def _set_skipped_cell(self, row: int, reason: str) -> None:
        """Show "skipped" (grey, small) in the recognition cell of *row*."""
        self._set_stage_cell(row, self._COL_OCR, win.SKIPPED_TEXT, _theme.MUTED)
        item = self.item(row, self._COL_OCR)
        if item is not None:
            item.setFont(_theme.font(_theme.Role.SMALL))
        self._set_note(row, self._COL_OCR, reason)

    def _tint_row(self, row: int, brush: QBrush) -> None:
        for col in range(self.columnCount()):
            cell = self.item(row, col)
            if cell is not None:
                cell.setBackground(brush)

    # ── Tooltips ──────────────────────────────────────────────────────────

    def _stage_key(self, col: int) -> str:
        """Return the pipeline stage a column stands for (empty for other columns)."""
        return {
            self._COL_CORRECTION: Stage.CORRECTION,
            self._COL_EVALUATION: Stage.EVALUATION,
        }.get(col, "")

    def _set_note(self, row: int, col: int, note: str) -> None:
        """Replace the cell's own tooltip text with *note*, keeping the stage line."""
        item = self.item(row, col)
        if item is None:
            return
        item.setData(self._ROLE_NOTE, note)
        source_id = self.source_id_for_row(row)
        stored = self._queue.row_for(source_id)
        live = self._queue.live_for(source_id)
        if stored is not None:
            self._compose_tooltip(item, col, stored, live)

    def _compose_tooltip(
        self, item: QTableWidgetItem, col: int, row: QueueEntry, live: LiveState
    ) -> None:
        """Set the item tooltip from the stage line, how the result was sent, and the note."""
        stage = self._stage_key(col)
        status = row.sent.get(stage) if stage else None
        # A stage the run is redoing has no stored result to describe any more.
        sent = (
            privacy_text.sent_lines(status, stage, self._sent_location(status.record))
            if isinstance(status, SentStatus) and not self._stage_is_live(live, stage)
            else ()
        )
        # A stored result says where it went; the setting for the next run only adds a second line.
        has_record = isinstance(status, SentStatus) and not self._stage_is_live(live, stage)
        parts = [
            part
            for part in (
                "" if has_record else self._stage_tooltips.get(stage, ""),
                "\n".join(sent),
                item.data(self._ROLE_NOTE),
            )
            if part
        ]
        item.setToolTip("\n\n".join(parts))

    @staticmethod
    def _stage_is_live(live: LiveState, stage: str) -> bool:
        """Whether the run is (re)making *stage* for this file."""
        if not stage:
            return False
        if live.stage == stage and not live.finished:
            return True
        if live.failed and live.stage == stage:
            return True
        return live.stopped and is_cut_short(live, stage)

    # ── Cells and rows ────────────────────────────────────────────────────

    def _add_preview_button(self, row: int, source_id: str) -> None:
        btn = QPushButton(win.OPEN_BUTTON)
        btn.setObjectName(_handles.OPEN_DOCUMENT)
        btn.setProperty(_handles.SOURCE_ID_PROPERTY, source_id)
        _theme.set_role(btn, _theme.Role.OUTLINED)
        btn.clicked.connect(lambda _=False, sid=source_id: self._emit_check_for(sid))
        self.setCellWidget(row, self._COL_PREVIEW, btn)

    def _emit_check_for(self, source_id: str) -> None:
        """Select *source_id*'s row and ask for it to be opened in the Check tab."""
        row = self._row_for_source(source_id)
        if row is not None:
            self.selectRow(row)
            self.check_requested.emit(source_id)

    def _set_warning_info_widget(self, row: int, col: int, message: str) -> None:
        widget = QWidget()
        h = QHBoxLayout(widget)
        h.setContentsMargins(2, 0, 2, 0)
        h.setSpacing(3)
        lbl = QLabel(win.WARNING_MARK)
        _theme.set_role(lbl, _theme.Role.SYMBOL, tone=_theme.Tone.WARNING)
        info_btn = QPushButton(win.INFO_MARK)
        _theme.set_role(info_btn, _theme.Role.INFO_DISC, tone=_theme.Tone.WARNING)
        info_btn.setToolTip(message)
        info_btn.clicked.connect(
            lambda _=False, m=message: show_failure(None, dlg.stage_warning(m))
        )
        h.addWidget(lbl)
        h.addWidget(info_btn)
        h.addStretch()
        self.setCellWidget(row, col, widget)
        self._set_note(row, col, message)

    def _set_error_info_widget(self, row: int, col: int, message: str) -> None:
        widget = QWidget()
        h = QHBoxLayout(widget)
        h.setContentsMargins(2, 0, 2, 0)
        h.setSpacing(3)
        lbl = QLabel(win.ERROR_MARK)
        _theme.set_role(lbl, _theme.Role.SYMBOL, tone=_theme.Tone.ERROR)
        info_btn = QPushButton(win.INFO_MARK)
        _theme.set_role(info_btn, _theme.Role.INFO_DISC, tone=_theme.Tone.ERROR)
        info_btn.setToolTip(message)
        info_btn.clicked.connect(lambda _=False, m=message: show_failure(None, dlg.stage_error(m)))
        h.addWidget(lbl)
        h.addWidget(info_btn)
        h.addStretch()
        self.setCellWidget(row, col, widget)
        self._set_note(row, col, message)

    def _add_row(self, source_id: str, name: str) -> int:
        """Append a fresh pending row for *source_id* and return its index."""
        index = self.rowCount()
        self.insertRow(index)
        self._row_by_source[source_id] = index
        file_item = QTableWidgetItem(name)
        file_item.setData(self._ROLE_SOURCE, source_id)
        self.setItem(index, self._COL_FILE, file_item)
        for col in (self._COL_OCR, self._COL_CORRECTION, self._COL_EVALUATION):
            cell = QTableWidgetItem(win.PENDING_MARK)
            cell.setForeground(QColor(_theme.MUTED))
            cell.setFont(_theme.font(_theme.Role.SYMBOL))
            self.setItem(index, col, cell)
        self.setItem(index, self._COL_DURATION, QTableWidgetItem(""))
        self.setItem(index, self._COL_CHECKED, QTableWidgetItem(""))
        self._add_preview_button(index, source_id)
        return index

    # ── Reading the table ─────────────────────────────────────────────────

    def _row_for_source(self, source_id: str) -> int | None:
        return self._row_by_source.get(source_id)

    def select_source(self, source_id: str) -> None:
        """Select the row of *source_id*, so the queue shows the document that is open."""
        row = self._row_for_source(source_id)
        if row is not None:
            self.selectRow(row)

    def select_sources(self, source_ids: Sequence[str]) -> None:
        """Select exactly the rows of *source_ids*, so an action works on those documents."""
        self._select_rows(
            [
                self._row_by_source[source_id]
                for source_id in source_ids
                if source_id in self._row_by_source
            ]
        )

    def select_checked(self) -> None:
        """Select every row marked as checked, so Export writes just those."""
        self.select_sources(self._queue.checked_source_ids())

    def _select_rows(self, rows: list[int]) -> None:
        """Select exactly *rows*; nothing happens for an empty list."""
        if not rows:
            return
        model = self.model()
        selection = QItemSelection()
        for row in rows:
            selection.select(model.index(row, 0), model.index(row, self.columnCount() - 1))
        self.selectionModel().select(
            selection,
            QItemSelectionModel.SelectionFlag.ClearAndSelect
            | QItemSelectionModel.SelectionFlag.Rows,
        )

    def proofreading_item(self, row: int) -> QTableWidgetItem | None:
        """Return the proofreading cell of *row*."""
        return self.item(row, self._COL_CORRECTION)

    def source_id_for_row(self, row: int) -> str:
        item = self.item(row, self._COL_FILE)
        if item is None:
            return ""
        source_id = item.data(self._ROLE_SOURCE)
        if source_id:
            return str(source_id)
        return item.text()

    def _has_result(self, row: int) -> bool:
        """Whether *row*'s document has something to show: text that was read or a page."""
        return self._queue.has_result(self.source_id_for_row(row))

    def selected_source_ids(self) -> list[str]:
        """Return selected source IDs in row order."""
        rows = sorted(index.row() for index in self.selectionModel().selectedRows())
        ids: list[str] = []
        for row in rows:
            source_id = self.source_id_for_row(row)
            if source_id:
                ids.append(source_id)
        return ids

    # ── Opening a document ────────────────────────────────────────────────

    def _on_cell_double_clicked(self, row: int, _col: int) -> None:
        source_id = self.source_id_for_row(row)
        if source_id and self._has_result(row):
            self.check_requested.emit(source_id)

    def keyPressEvent(self, event: Any) -> None:
        """Open the current row on Enter or Return (the table itself is not editable)."""
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            row = self.currentRow()
            source_id = self.source_id_for_row(row) if row >= 0 else ""
            if source_id and self._has_result(row):
                self.check_requested.emit(source_id)
                return
        super().keyPressEvent(event)

    def _on_context_menu_requested(self, pos: QPoint) -> None:
        rows = sorted(index.row() for index in self.selectionModel().selectedRows())
        if not rows:
            clicked = self.indexAt(pos)
            if not clicked.isValid():
                return
            self.selectRow(clicked.row())
            rows = [clicked.row()]

        selected_source_ids: list[str] = []
        for row in rows:
            source_id = self.source_id_for_row(row)
            if source_id:
                selected_source_ids.append(source_id)
        if not selected_source_ids:
            return

        menu = QMenu(self)
        check = menu.addAction(win.MENU_CHECK)
        # The first entry is the one a teacher reaches for; it is bold like a default action.
        _check_font = check.font()
        _check_font.setBold(True)
        check.setFont(_check_font)
        check.setEnabled(len(selected_source_ids) == 1 and self._has_result(rows[0]))
        select_checked = menu.addAction(win.SELECT_CHECKED)
        select_checked.setToolTip(win.SELECT_CHECKED_TOOLTIP)
        select_checked.setEnabled(bool(self._queue.checked_source_ids()))
        menu.addSeparator()
        rerun_ocr = menu.addAction(win.MENU_RERUN_RECOGNITION)
        rerun_correction = menu.addAction(win.MENU_RERUN_PROOFREADING)
        rerun_evaluation = menu.addAction(win.MENU_RUN_REVIEW)
        menu.addSeparator()
        export_menu, export_kinds = build_export_menu(menu)
        menu.addMenu(export_menu)
        menu.addSeparator()
        what_is_sent = menu.addAction(win.MENU_WHAT_IS_SENT)

        # PySide6's stub lists a no-arg exec() overload first; exec(QPoint) is valid.
        action = menu.exec(self.viewport().mapToGlobal(pos))
        if action is None:
            return
        if action is check:
            self.check_requested.emit(selected_source_ids[0])
        elif action is select_checked:
            self.select_checked()
        elif action is rerun_ocr:
            self.stage_run_requested.emit(selected_source_ids, Stage.OCR)
        elif action is rerun_correction:
            self.stage_run_requested.emit(selected_source_ids, Stage.CORRECTION)
        elif action is rerun_evaluation:
            self.stage_run_requested.emit(selected_source_ids, Stage.EVALUATION)
        elif action in export_kinds:
            self.export_requested.emit(selected_source_ids, export_kinds[action])
        elif action is what_is_sent:
            self.what_is_sent_requested.emit(selected_source_ids[0])


@dataclass(frozen=True)
class QueueView:
    """The queue and the table that shows it: what a controller reads of both.

    A controller that works on the queue asks *queue* what a run takes, opens or did; the rows
    the teacher marked are the table's, so it asks *table* for the selection.
    """

    queue: QueueModel
    table: ResultsTable
