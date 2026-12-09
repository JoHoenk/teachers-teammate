"""The main window as a script drives it: the folder, the rows, Run, Stop, the Check tab.

The app walkthrough and the GUI tests drive the real window, and both drive it from here: every
click and every read goes through the object names of :mod:`teachers_teammate.gui._handles`, so
a test reaches the window the way a teacher does.  What the window keeps rather than shows -- the
answers to the sending questions, which live in the settings file -- goes through
``MainWindow.acknowledgements()``.

Only what a bundle carries is imported.  The walkthrough is mounted into a shipped app, and this
module is mounted beside it, so nothing of ``tests`` may be imported here
(``tests/harness/test_walkthrough_imports.py``).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
import time
from typing import Any

from PySide6.QtCore import QEvent, QObject
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QAbstractButton,
    QApplication,
    QCheckBox,
    QComboBox,
    QLabel,
    QLineEdit,
    QListWidget,
    QProgressBar,
    QPushButton,
    QTabWidget,
    QWidget,
)

from teachers_teammate.domain.data_location import DataFlow
from teachers_teammate.gui import _handles
from teachers_teammate.gui._config_panel import ConfigPanel
from teachers_teammate.gui._main_window import MainWindow
from teachers_teammate.gui._queue_model import QueueModel
from teachers_teammate.gui._readiness_line import ReadinessLine
from teachers_teammate.gui._results_table import ResultsTable
from teachers_teammate.gui.check import CheckPage, RunStrip

#: A step that opens a window or waits for a redraw.
UI_S = 10.0


class DriverError(Exception):
    """What the window did not do: a widget it does not have, or a wait that ran out."""


def pump() -> None:
    """Run the app's events for a moment, deferred deletes included.

    ``deleteLater`` is how the app lets go of a dialog or a round of downloads, and
    ``processEvents`` alone never delivers it: the app's own event loop does, so this does too.
    """
    QApplication.processEvents()
    QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    time.sleep(0.01)


def wait_for(
    condition: Callable[[], bool],
    what: str,
    deadline_s: float = UI_S,
    *,
    notes: Callable[[], Sequence[str]] | None = None,
) -> None:
    """Pump the event loop until *condition* holds; raise :class:`DriverError` when it does not.

    *notes* is asked for anything else the failure should name, such as what no step expected
    while the wait ran.
    """
    deadline = time.monotonic() + deadline_s
    raised: RuntimeError | None = None
    while True:
        pump()
        try:
            if condition():
                return
            raised = None
        except RuntimeError as exc:
            raised = exc  # a widget that went away: the condition does not hold yet
        if time.monotonic() > deadline:
            said = [
                *(notes() if notes is not None else ()),
                *([f"the last check raised {type(raised).__name__}: {raised}"] if raised else []),
            ]
            raise DriverError(
                f"{what} did not happen within {deadline_s:g} s"
                + (f" ({'; '.join(said)})" if said else "")
            )


class MainWindowDriver:
    """One main window, through the widgets a teacher clicks and the lines one reads.

    ``on_pick`` answers the folder picker a button opens: it is told the dialog's title and the
    folder to hand back.  A test that replaces the picker itself leaves it out.
    """

    def __init__(
        self,
        window: MainWindow,
        *,
        on_pick: Callable[[str, Path], None] | None = None,
    ) -> None:
        self.window = window
        self._on_pick = on_pick

    # ── waiting ──────────────────────────────────────────────────────────

    def settle(
        self,
        condition: Callable[[], bool],
        what: str,
        deadline_s: float = UI_S,
        *,
        notes: Callable[[], Sequence[str]] | None = None,
    ) -> None:
        """Pump the event loop until *condition* holds; see :func:`wait_for`."""
        wait_for(condition, what, deadline_s, notes=notes)

    # ── what the window holds ────────────────────────────────────────────

    def child(self, kind: type[QObject], name: str) -> Any:
        """Return the widget named *name* under the window, or fail naming it."""
        found = self.window.findChild(kind, name)
        if found is None:
            raise DriverError(f"the window has no {name}")
        return found

    def button(self, name: str) -> QAbstractButton:
        """Return the button named *name*."""
        return self.child(QAbstractButton, name)

    def action(self, name: str) -> QAction:
        """Return the menu entry named *name*."""
        return self.child(QAction, name)

    def tabs(self) -> QTabWidget:
        """Return the window's tabs."""
        return self.child(QTabWidget, _handles.MAIN_TABS)

    def check_tab(self) -> int:
        """Return the index of the Check tab, found by its page and not by its place."""
        index = self.tabs().indexOf(self.child(QWidget, _handles.CHECK_PAGE))
        if index < 0:
            raise DriverError("the Check page is not one of the window's tabs")
        return index

    def table(self) -> ResultsTable:
        """Return the queue's table."""
        return self.child(ResultsTable, _handles.RESULTS_TABLE)

    def config_panel(self) -> ConfigPanel:
        """Return the settings a run starts from, left of the queue."""
        return self.child(ConfigPanel, _handles.CONFIG_PANEL)

    def readiness_line(self) -> ReadinessLine:
        """Return the line above Run that says whether a run can start."""
        return self.child(ReadinessLine, _handles.READINESS_LINE)

    def readiness_buttons(self) -> list[QPushButton]:
        """Return the fix buttons of the readiness line, the hidden ones included."""
        return self.readiness_line().findChildren(QPushButton, _handles.READINESS_BUTTON)

    def checkbox(self, name: str) -> QCheckBox:
        """Return the box named *name*."""
        return self.child(QCheckBox, name)

    def language_box(self) -> QComboBox:
        """Return the box that picks the documents' language."""
        return self.child(QComboBox, _handles.LANGUAGE_BOX)

    def progress(self) -> QProgressBar:
        """Return the run's progress bar."""
        return self.child(QProgressBar, _handles.PROGRESS_BAR)

    def check_page(self) -> CheckPage:
        """Return the page of the Check tab."""
        return self.child(CheckPage, _handles.CHECK_PAGE)

    def run_strip(self) -> RunStrip:
        """Return the Check tab's line about the run in progress."""
        return self.child(RunStrip, _handles.CHECK_RUN_STRIP)

    def label(self, name: str) -> QLabel:
        """Return the label named *name*."""
        return self.child(QLabel, name)

    def queue(self) -> QueueModel:
        """Return the queue the table shows."""
        return self.window.queue

    def field(self, name: str) -> QLineEdit:
        """Return the text field named *name*."""
        return self.child(QLineEdit, name)

    def items(self) -> QListWidget:
        """Return the list of the proofreading's items."""
        return self.child(QListWidget, _handles.ITEM_LIST)

    def status(self) -> str:
        """Return the line the status bar shows."""
        return self.window.statusBar().currentMessage()

    def visible(self, name: str) -> QWidget | None:
        """Return the *shown* top-level window named *name*, or ``None``.

        Not ``child``: a window this script closed before is still listed, and in a process that
        walks the app more than once (a test session) an earlier window would be found first.
        """
        return next(
            (
                widget
                for widget in QApplication.topLevelWidgets()
                if widget.objectName() == name and widget.isVisible()
            ),
            None,
        )

    def sources(self) -> list[str]:
        """Return the source ids of the queued rows, in row order."""
        return self.queue().queued_source_ids()

    # ── the answers to the sending questions ─────────────────────────────

    def remembered_flows(self) -> set[str]:
        """Return the fingerprints of the sending answers the window will not ask about again."""
        return self.window.acknowledgements().fingerprints()

    def remember_flow(self, flow: DataFlow) -> None:
        """Answer *flow*, as the send dialog's \"Don't ask again\" does."""
        self.window.acknowledgements().remember(flow)

    def source(self, name: str) -> str:
        """Return the source id of the queued document called *name*."""
        for source_id in self.sources():
            if Path(source_id).name == name:
                return source_id
        raise DriverError(f"no row for {name}")

    # ── acting ───────────────────────────────────────────────────────────

    def choose_folder(self, button: str, field: str, folder: Path, *, title: str = "") -> None:
        """Choose *folder* with the picker behind *button*, and wait for *field* to show it."""
        if self._on_pick is not None:
            self._on_pick(title, folder)
        self.button(button).click()
        self.settle(
            lambda: Path(self.field(field).text()) == folder,
            f"{folder} to be shown in {field}",
            UI_S,
        )

    def click_run(self) -> None:
        """Click Run, as a teacher does; a disabled button would do nothing and hang the wait."""
        button = self.button(_handles.RUN_BUTTON)
        if not button.isEnabled():
            raise DriverError("Run is disabled")
        button.click()

    def click_stop(self) -> None:
        """Click Stop once."""
        self.button(_handles.STOP_BUTTON).click()

    def tick(self) -> None:
        """Let the run's clock tick, as it does once a second while a run is going.

        Between two events of a run the bar and the time left are redrawn on that tick, so a test
        that moves the clock on reads them here rather than by calling the window's slot.
        """
        timer = self.window._run_controller._progress_timer
        assert timer.isActive(), "no run is going, so its clock does not tick"
        timer.timeout.emit()

    def open_document(self, source_id: str) -> None:
        """Click the Open button of the row of *source_id* and wait for the Check tab."""
        opener = next(
            (
                button
                for button in self.window.findChildren(QAbstractButton, _handles.OPEN_DOCUMENT)
                if button.property(_handles.SOURCE_ID_PROPERTY) == source_id
            ),
            None,
        )
        if opener is None:
            raise DriverError(f"the row of {Path(source_id).name} has no Open button")
        opener.click()
        self.settle(lambda: self.tabs().currentIndex() == self.check_tab(), "the Check tab", UI_S)

    def select(self, source_id: str) -> None:
        """Select the row of *source_id* in the queue."""
        table = self.table()
        rows = [row for row in range(table.rowCount()) if table.source_id_for_row(row) == source_id]
        if not rows:
            raise DriverError(f"no row for {Path(source_id).name}")
        table.selectRow(rows[0])
