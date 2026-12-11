"""The maintenance journey: what a teacher works on, and what a later run does with it.

Three text files are proofread once; then one stage is re-run by hand, a content review is asked
for on two of them, the window is closed and opened again, a changed setting asks about the
corrections the teacher worked on, and the stored results are deleted, once with the teacher's own
work and once without it.  The retention is the last step: the stored results are aged by two days
and the next start drops them.

The proofreading server is a stand-in on this computer with no cloud tag, so no run asks whether
the documents may leave it and the whole journey needs no reader model: its documents are text
files.
"""

from __future__ import annotations

try:  # Bazel and a checkout hold the walk's guards as a module of this package
    from tests.e2e._stand_in import STOP_WORD, ProofreadingSetup
    from tests.e2e._walk import (
        RUN_S,
        UI_S,
        Journey,
        Walk,
        _Failed,
        plain_words,
        write_text_settings,
    )
except ModuleNotFoundError:  # a bundle mounts them beside the script, and no folder joins sys.path
    from _stand_in import STOP_WORD, ProofreadingSetup  # ty: ignore[unresolved-import]
    from _walk import (  # ty: ignore[unresolved-import]
        RUN_S,
        UI_S,
        Journey,
        Walk,
        _Failed,
        plain_words,
        write_text_settings,
    )

from collections.abc import Sequence
import os
from pathlib import Path
import time
from typing import Any
from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QKeyEvent, QTextCursor
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QTextBrowser,
)
from teachers_teammate.domain.run_summary import RunStatus
from teachers_teammate.gui import _handles
from teachers_teammate.gui.settings import SettingsPage
from teachers_teammate.infrastructure.storage_root import artifacts_root, resolve_data_folder
from teachers_teammate.texts import dialogs as dlg
from teachers_teammate.texts import main_window as win
from teachers_teammate.texts import run as run_text
from teachers_teammate.texts._types import StandardButton

#: The three documents, one text file each: their opening line tells them apart in a request.
FIRST_NAME = "Bericht Alpha.txt"
SECOND_NAME = "Bericht Beta.txt"
THIRD_NAME = "Bericht Gamma.txt"
NAMES = (FIRST_NAME, SECOND_NAME, THIRD_NAME)

#: The first sentence of each document, which is what a request carrying it holds and no other.
OPENINGS = {
    FIRST_NAME: "Bericht Alpha",
    SECOND_NAME: "Bericht Beta",
    THIRD_NAME: "Bericht Gamma",
}

#: One sentence of each document's own, so that a request names the document it carries.
MIDDLES = (
    "Am Montag sprechen wir über das Wetter.",
    "Am Dienstag rechnen wir mit großen Zahlen.",
    "Am Mittwoch lesen wir eine kurze Geschichte.",
)

#: What the teacher types at the end of the first document's corrected text.
TYPED = " Und das ist geprüft."

#: What the teacher types into Review content's Options, and what every review must carry.
INSTRUCTIONS = "Achte besonders auf die Zeitformen und die Satzzeichen."

#: The three documents of the step that stops the server: a folder of its own, so the queue holds
#: these three alone.  The second one's text holds :data:`STOP_WORD`, so its request is the last
#: one the stand-in answers and the third document meets a server that is gone.
STOP_FOLDER = "Halt"
STOP_NAMES = ("Halt Alpha.txt", "Halt Beta.txt", "Halt Gamma.txt")
STOP_TEXTS = (
    "Bericht Alpha ist vollständig. Die Klasse hat die Aufgabe gelöst.\n",
    f"Bericht Beta hält das Wort {STOP_WORD} und kommt nicht durch.\n",
    "Bericht Gamma kommt gar nicht mehr an.\n",
)

#: How many days old the stored results are made, and the retention the walk sets under it.
AGE_DAYS = 2.0
KEEP_DAYS = 1


def _letter(opening: str, middle: str) -> str:
    """Return one document: the sentence that tells it apart, then two the three share."""
    return (
        f"{opening}. {middle} "
        "Die Klasse hat die Aufgabe in einer Stunde gelöst. "
        "Bitte antworten Sie bis Freitag.\n"
    )


def write_inputs(folder: Path) -> None:
    """Draw the three text files the journey works on."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, middle in zip(NAMES, MIDDLES, strict=True):
        (folder / name).write_text(_letter(OPENINGS[name], middle), encoding="utf-8")


def _write_stop_inputs(folder: Path) -> None:
    """Write the three documents of the step that stops the server, the second one holding its word."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, text in zip(STOP_NAMES, STOP_TEXTS, strict=True):
        (folder / name).write_text(text, encoding="utf-8")


def _settings(root: Path, server: ProofreadingSetup | None) -> None:
    """Write the settings the maintenance journey runs with.

    The proofreading is on and asks a local stand-in, so no run asks whether the documents may
    leave the computer; the content review is off, because the journey asks for one by hand, and
    the one model answers it as well.
    """
    models = () if server is None else (f'evaluate_model = "{server.model}"',)
    write_text_settings(root, server, language="German", models=models)


STEPS: tuple[tuple[str, str], ...] = (
    ("start", "_step_start"),
    ("choose-folder", "_step_choose_folder"),
    ("run", "_step_run"),
    ("rerun-proofreading", "_step_rerun_proofreading"),
    ("rerun-asks", "_step_rerun_asks"),
    ("review-on-demand", "_step_review_on_demand"),
    ("restart", "_step_restart"),
    ("changed-settings", "_step_changed_settings"),
    ("delete-results", "_step_delete_results"),
    ("delete-with-work", "_step_delete_with_work"),
    ("automatic-review", "_step_automatic_review"),
    ("expire", "_step_expire"),
    ("server-stops", "_step_server_stops"),
)

#: The criteria of ``docs/requirements`` each step of this journey verifies, by step name.
CRITERIA: dict[str, list[str]] = {
    "rerun-proofreading": ["Stage_Specific_Rerun_Right_Click_Works_On_Those_Documents"],
    "rerun-asks": ["Stage_Specific_Rerun_Asks_Before_Replacing_My_Work"],
    "review-on-demand": [
        "Manual_Evaluation_On_Demand_Right_Click_Reviews_Those_Only",
        "Manual_Evaluation_On_Demand_Pages_Are_Not_Read_Again",
    ],
    "restart": [
        "Manual_Evaluation_On_Demand_Report_Stays_Under_Content",
        "Keep_Worked_On_Corrections_My_Work_Is_Stored_Apart",
    ],
    "changed-settings": [
        "Keep_Worked_On_Corrections_Run_Asks_Once",
        "Keep_Worked_On_Corrections_Each_Answer_Does_What_It_Says",
    ],
    "delete-results": ["Delete_Stored_Results_Documents_And_Files_Stay"],
    "delete-with-work": ["Delete_Stored_Results_My_Work_Only_When_Ticked"],
    "automatic-review": [
        "Automatic_Content_Evaluation_Run_Reviews_After_Proofreading",
        "Automatic_Content_Evaluation_Asks_My_Instructions",
        "Automatic_Content_Evaluation_Uses_The_Proofreading_Model",
        "Automatic_Content_Evaluation_Report_Appears_Under_Content",
    ],
    "expire": ["Delete_Stored_Results_Older_Than_At_Start"],
    "server-stops": ["Batch_OCR_Processing_Failed_File_Does_Not_End_The_Run"],
}


#: The maintenance journey: work the teacher keeps, and the results a later run replaces.
MAINTENANCE = Journey(
    name="maintenance",
    settings=_settings,
    inputs=write_inputs,
    steps=STEPS,
    criteria=CRITERIA,
    needs=frozenset({"proofreading"}),
)


class MaintenanceWalk(Walk):
    """The walk of a teacher who works on corrections, and of what the app keeps of that work."""

    JOURNEY = MAINTENANCE

    # ── the steps ─────────────────────────────────────────────────────────

    def _step_start(self) -> None:
        """Build the real window on the walk's services and show it."""
        self._open_window()

    def _step_choose_folder(self) -> None:
        """Write the three text files, then choose their folder the way a teacher does."""
        self._choose_inputs(NAMES)

    def _step_run(self) -> None:
        """Run the queue, and see that every document was proofread once."""
        sent = self._proofread_all("the run")
        for name in NAMES:
            if not self._asked_for(sent, name):
                raise _Failed(f"no request carried {OPENINGS[name]!r}: {self._said(sent)}")

    def _step_rerun_proofreading(self) -> None:
        """Re-run the proofreading of one document: one request for it, the others untouched."""
        first = self._source(FIRST_NAME)
        others = {name: self._stored(self._source(name)).corrected for name in NAMES[1:]}
        sent = self._proofread_again([first], "the re-run", win.MENU_RERUN_PROOFREADING)
        if not self._asked_for(sent, FIRST_NAME):
            raise _Failed(f"the re-run sent nothing for {FIRST_NAME}: {self._said(sent)}")
        stray = [name for name in NAMES[1:] if self._asked_for(sent, name)]
        if stray:
            raise _Failed(f"the re-run sent {stray} as well: {self._said(sent)}")
        for name, before in others.items():
            now = self._stored(self._source(name)).corrected
            if now != before:
                raise _Failed(f"{name} was proofread again, although it was not chosen")

    def _step_rerun_asks(self) -> None:
        """Type into the corrected text, then re-run the proofreading: it asks, and Cancel sends nothing."""
        first = self._source(FIRST_NAME)
        self._type_at_the_end(first, TYPED)
        before = len(self._received())
        asked = len(self._answers.record)
        question = dlg.proofread_again([FIRST_NAME])
        self._answers.expect(
            "choose", title=question.title, choice=StandardButton.CANCEL, mention=(FIRST_NAME,)
        )
        self._recorder.begin()
        self._row_menu([first], win.MENU_RERUN_PROOFREADING)
        self._settle(
            lambda: len(self._answers.record) > asked, "the question before the re-run", RUN_S
        )
        self._settle(self._run_idle, "the window to be ready again", UI_S)
        if len(self._received()) != before:
            raise _Failed("a request went out although the re-run was cancelled")
        if self._recorder.summary is not None:
            raise _Failed("the re-run started although it was cancelled")

    def _step_review_on_demand(self) -> None:
        """Review two documents by hand: two reports, and the third document has none."""
        second = self._source(SECOND_NAME)
        third = self._source(THIRD_NAME)
        corrected = {name: self._stored(self._source(name)).corrected for name in NAMES[1:]}
        before = len(self._received())
        self._recorder.begin()
        self._row_menu([second, third], win.MENU_RUN_REVIEW)
        summary = self._wait_run("the content review")
        if summary.status is not RunStatus.DONE:
            raise _Failed(f"the review ended {summary.status}: {summary.error or ''}")
        sent = self._received()[before:]
        proofread = [one for one in sent if one.get("kind") != "review"]
        if proofread:
            raise _Failed(f"the review proofread again: {self._said(proofread)}")
        for name, text in corrected.items():
            if self._stored(self._source(name)).corrected != text:
                raise _Failed(f"{name} was proofread again by the review")
        for name in NAMES[1:]:
            if not self._asked_for(sent, name):
                raise _Failed(f"no review carried {OPENINGS[name]!r}: {self._said(sent)}")
        if self._asked_for(sent, FIRST_NAME):
            raise _Failed(f"the review sent {FIRST_NAME} as well: {self._said(sent)}")
        report = self._stored(second).content_review
        if self._report() not in report:
            raise _Failed(f"the stored report of {SECOND_NAME} is {report!r}")
        if self._stored(self._source(FIRST_NAME)).content_review:
            raise _Failed(f"{FIRST_NAME} has a report although it was not reviewed")
        shown = self._shown_report(second)
        if plain_words(shown) != plain_words(report):
            raise _Failed(f"the Content tab shows {shown[:160]!r}")

    def _step_restart(self) -> None:
        """Close the window and open a new one: the report and the teacher's typing are there."""
        self._reopen_window()
        third = self._source(THIRD_NAME)
        report = self._stored(third).content_review
        if self._report() not in report:
            raise _Failed(f"{THIRD_NAME} lost its report over the restart: {report!r}")
        shown = self._shown_report(third)
        if plain_words(shown) != plain_words(report):
            raise _Failed(f"the Content tab shows {shown[:160]!r} after the restart")
        if not self._typed_text(self._source(FIRST_NAME)):
            raise _Failed(f"{FIRST_NAME} lost the text the teacher typed over the restart")

    def _step_changed_settings(self) -> None:
        """Change how much the proofreading changes, and run: it asks, and keeps what was kept."""
        before = self._stored(self._source(FIRST_NAME)).corrected
        self._change_level()
        question = dlg.worked_on_before_run([FIRST_NAME], [])
        self._answers.expect(
            "choose", title=question.title, choice=dlg.KEEP_MY_CHANGES, mention=(FIRST_NAME,)
        )
        sent = self._proofread_all("the run with another level")
        if self._asked_for(sent, FIRST_NAME):
            raise _Failed(f"{FIRST_NAME} was proofread again: {self._said(sent)}")
        for name in NAMES[1:]:
            if not self._asked_for(sent, name):
                raise _Failed(f"{name} was not proofread with the new level: {self._said(sent)}")
        now = self._stored(self._source(FIRST_NAME)).corrected
        if now != before:
            raise _Failed(f"{FIRST_NAME} changed although the teacher kept the changes")

    def _step_delete_results(self) -> None:
        """Delete the stored results and keep the work: the files stay, and the next run sends all."""
        work = self._work_files()
        if not work:
            raise _Failed("the app keeps no work of the teacher, so the step proves nothing")
        self._delete_stored(include_work=False)
        kept = self._work_files()
        if kept != work:
            raise _Failed(f"the teacher's work went with the stored results: {kept}")
        for name in NAMES:
            if not (self._inputs() / name).is_file():
                raise _Failed(f"the document {name} went with the stored results")
            if not self._run_docx(name).is_file():
                raise _Failed(f"the Word file of {name} went with the stored results")
        # The corrections of A belong to no stored proofreading any more: the run says so first.
        question = dlg.worked_on_before_run([], [FIRST_NAME])
        self._answers.expect("choose", title=question.title, choice=dlg.CONTINUE)
        sent = self._proofread_all("the run after the deletion")
        for name in NAMES:
            if not self._asked_for(sent, name):
                raise _Failed(f"{name} was not proofread again: {self._said(sent)}")

    def _step_delete_with_work(self) -> None:
        """Type into a corrected text again, then delete the stored results with the work."""
        self._type_at_the_end(self._source(SECOND_NAME), TYPED)
        if not self._work_files():
            raise _Failed("the app kept none of the work that was just typed")
        self._delete_stored(include_work=True)
        left = self._work_files()
        if left:
            raise _Failed(f"the teacher's work is still there: {left}")

    def _step_automatic_review(self) -> None:
        """Tick Review content and type its instructions, then run: every text is reviewed.

        The requests say the order — each document's review follows the proofreading of that same
        document — and what the review was asked: the instructions typed into its Options, by the
        proofreading's own model.  The report is the one the Content page shows.
        """
        self._ask_for_reviews()
        sent = self._proofread_all("the run that reviews")
        reviews = [one for one in sent if one.get("kind") == "review"]
        if len(reviews) != len(NAMES):
            raise _Failed(
                f"the run sent {len(reviews)} reviews, not one per document: {self._said(sent)}"
            )
        for name in NAMES:
            proofread = [
                index
                for index, one in enumerate(sent)
                if one.get("kind") != "review" and OPENINGS[name] in one.get("user", "")
            ]
            reviewed = [
                index
                for index, one in enumerate(sent)
                if one.get("kind") == "review" and OPENINGS[name] in one.get("user", "")
            ]
            if not proofread or not reviewed:
                raise _Failed(
                    f"{name} was proofread {proofread} and reviewed {reviewed}: {self._said(sent)}"
                )
            if min(reviewed) < max(proofread):
                raise _Failed(f"{name} was reviewed before it was proofread")
            asked = sent[reviewed[0]].get("system", "")
            if INSTRUCTIONS not in asked:
                raise _Failed(f"the review of {name} was asked {asked[:160]!r}")
        setup = self._proofreading
        if setup is None:  # pragma: no cover - the journey always proofreads
            raise _Failed("this walk proofreads against no server")
        asked = {one.get("model") for one in sent}
        if asked != {setup.model}:
            raise _Failed(f"the run asked {asked}, not the proofreading model {setup.model!r}")
        for name in NAMES:
            report = self._stored(self._source(name)).content_review
            if self._report() not in report:
                raise _Failed(f"the stored report of {name} is {report!r}")
        first = self._source(FIRST_NAME)
        shown = self._shown_report(first)
        if plain_words(shown) != plain_words(self._stored(first).content_review):
            raise _Failed(f"the Content tab shows {shown[:160]!r}")
        # The later steps are about retention and a failing server, not about reviews.
        self._child(QCheckBox, _handles.REVIEW_CONTENT_BOX).click()

    def _step_expire(self) -> None:
        """Keep one day, age the stored results by two, and start again: they are gone."""
        self._proofread_all("the run before the retention")
        stored = self._stored_documents()
        if not stored:
            raise _Failed("the run stored nothing, so the retention would drop nothing")
        self._ask_retention(KEEP_DAYS)
        self._age_stored_results(AGE_DAYS)
        self._reopen_window()
        said = self._status_line()
        if said != win.stored_results_expired(stored):
            raise _Failed(f"the status line says {said!r}, not what the retention dropped")
        if self._stored_documents():
            raise _Failed(f"{self._stored_documents()} results are stored although they expired")

    def _step_server_stops(self) -> None:
        """Run three documents while the proofreading server goes away: two fail, the run ends.

        The second document's text holds the stand-in's stop word, so its request is the last one
        the server answers: from there on every connection ends without an answer, as it does when
        a real server stops in the middle of a run.  The first document is done, the two others are
        marked failed in their own row, the line at the end counts them, and the window is ready for
        the next run — a box along the way would fail this step through the walk's guards.
        """
        folder = self._root / STOP_FOLDER
        _write_stop_inputs(folder)
        self._choose_folder(
            _handles.INPUT_FOLDER_BUTTON,
            _handles.INPUT_PATH,
            folder,
            title=dlg.select_input_folder().title,
        )
        self._settle(
            lambda: len(self._queue().queued_source_ids()) == len(STOP_NAMES),
            "the folder's three rows",
            UI_S,
        )
        self._recorder.begin()
        self._run_all()
        summary = self._wait_run("the run whose server stopped")
        done, failed = self._names(summary.succeeded), self._names(summary.failed)
        if done != [STOP_NAMES[0]] or sorted(failed) != sorted(STOP_NAMES[1:]):
            raise _Failed(f"the run ended {summary.status}: done {done}, failed {failed}")
        if summary.status is not RunStatus.FAILED:
            raise _Failed(f"the run ended {summary.status}, not as a run with failed files")
        self._settle(
            lambda: self._ui.progress().format() == run_text.run_failed_count(len(failed)),
            "the line at the end of the run to count the failed files",
            UI_S,
        )
        self._row_mark(STOP_NAMES[0], win.DONE_MARK)
        for name in STOP_NAMES[1:]:
            self._row_mark(name, win.ERROR_MARK)
        if not self._queue().has_text(self._source(STOP_NAMES[0])):
            raise _Failed(f"{STOP_NAMES[0]} has no text although it was done")
        self._settle(self._run_idle, "the window to be ready for the next run", UI_S)
        self._screenshot("server-stops")

    # ── what the steps do to the app ──────────────────────────────────────

    def _proofread_again(
        self, sources: Sequence[str], what: str, entry: str
    ) -> list[dict[str, str]]:
        """Choose *entry* in the row menu of *sources*, wait for the run, return its requests."""
        before = len(self._received())
        self._recorder.begin()
        self._row_menu(sources, entry)
        summary = self._wait_run(what)
        if summary.status is not RunStatus.DONE:
            raise _Failed(f"{what} ended {summary.status}: {summary.error or summary.failed}")
        return self._received()[before:]

    def _ask_for_reviews(self) -> None:
        """Tick Review content and type the instructions into its Options, as a teacher does."""
        box = self._child(QCheckBox, _handles.REVIEW_CONTENT_BOX)
        if not box.isChecked():
            box.click()
        if not box.isChecked():
            raise _Failed("Review content stays unticked after a click")

        def type_it(modal: Any) -> None:
            editor = self._of(modal, QPlainTextEdit, _handles.PROMPT_INSTRUCTIONS)
            editor.setPlainText(INSTRUCTIONS)
            modal.accept()

        self._in_modal(lambda: self._button(_handles.REVIEW_OPTIONS_BUTTON).click(), type_it)

    def _delete_stored(self, *, include_work: bool) -> None:
        """Delete the stored results on the Privacy page, answering the question it asks."""

        def forget(modal: Any) -> None:
            box = self._of(modal, QCheckBox, _handles.STORED_INCLUDE_WORK_BOX)
            if box.isChecked() != include_work:
                box.click()
            question = dlg.delete_stored_results(include_work=include_work)
            self._answers.expect("choose", title=question.title, choice=dlg.DELETE_STORED)
            self._of(modal, QPushButton, _handles.STORED_DELETE_BUTTON).click()

        self._in_settings(SettingsPage.PRIVACY, forget)
        self._settle(lambda: self._stored_documents() == 0, "the stored results to be gone", RUN_S)

    def _ask_retention(self, days: int) -> None:
        """Turn the retention on for *days* on the Privacy page, and press OK."""

        def keep(modal: Any) -> None:
            box = self._of(modal, QCheckBox, _handles.STORED_KEEP_BOX)
            if not box.isChecked():
                box.click()
            self._of(modal, QSpinBox, _handles.STORED_KEEP_DAYS).setValue(days)

        self._in_settings(SettingsPage.PRIVACY, keep)

    def _change_level(self) -> None:
        """Choose a proofreading level other than the one the window holds."""
        combo = self._child(QComboBox, _handles.PROOFREADING_LEVEL)
        current = combo.currentText()
        offered = [combo.itemText(index) for index in range(combo.count())]
        other = next((one for one in offered if one != current), "")
        if not other:
            raise _Failed(f"the level offers nothing but {current!r}")
        combo.setCurrentText(other)
        if combo.currentText() != other:
            raise _Failed(f"the level stayed at {combo.currentText()!r}")

    def _type_at_the_end(self, source_id: str, typed: str) -> None:
        """Open *source_id* and type *typed* at the end of its corrected text, as a teacher does."""
        self._ui.open_document(source_id)
        view = self._typed_view()
        cursor = view.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        view.setTextCursor(cursor)
        for character in typed:
            QApplication.sendEvent(
                view,
                QKeyEvent(QEvent.Type.KeyPress, 0, Qt.KeyboardModifier.NoModifier, character),
            )
        self._settle(lambda: self._typed_text(source_id), "the typed text in the store", UI_S)

    def _age_stored_results(self, days: float) -> None:
        """Write the stored results' files back to *days* ago, as an old result's files read."""
        past = time.time() - days * 86_400
        for path in sorted(artifacts_root().rglob("*")):
            if path.is_file():
                os.utime(path, (past, past))

    # ── what the steps read off the app ────────────────────────────────────

    def _stored_documents(self) -> int:
        """Return how many documents the app keeps a stored result of."""
        return self._service.stored.summary().documents

    def _work_files(self) -> list[Path]:
        """Return the files the app keeps of the teacher's own work, one per document."""
        return sorted(resolve_data_folder("work").glob("*.json"))

    def _report(self) -> str:
        """Return the sentence the stand-in writes in every content review it answers."""
        setup = self._proofreading
        if setup is None:  # pragma: no cover - the journey always proofreads
            raise _Failed("this walk proofreads against no server")
        return setup.report

    def _shown_report(self, source_id: str) -> str:
        """Open *source_id* and return the report the Check tab's Content page shows."""
        self._ui.open_document(source_id)
        view = self._child(QTextBrowser, _handles.CONTENT_REPORT)
        self._settle(lambda: bool(view.toPlainText().strip()), "the report to be shown", UI_S)
        return view.toPlainText()

    def _typed_text(self, source_id: str) -> bool:
        """Whether the store holds what the teacher typed at the end of that corrected text."""
        return self._stored(source_id).corrected.rstrip().endswith(TYPED.strip())

    def _asked_for(self, sent: Sequence[dict[str, str]], name: str) -> bool:
        """Whether one of *sent* carried the text of the document called *name*."""
        opening = OPENINGS[name]
        return any(opening in one.get("user", "") for one in sent)

    def _row_mark(self, name: str, mark: str) -> None:
        """Hold the Proofreading cell of *name*'s row to *mark*, the run's own word for the stage."""
        table = self._table()
        row = next(
            (
                index
                for index in range(table.rowCount())
                if table.source_id_for_row(index) == self._source(name)
            ),
            None,
        )
        if row is None:
            raise _Failed(f"the queue has no row for {name}")
        item = table.item(row, self._column(win.PROOFREADING_COLUMN))
        said = "" if item is None else item.text()
        if not said.startswith(mark):
            raise _Failed(f"the Proofreading cell of {name} says {said!r}, not {mark!r}")

    def _status_line(self) -> str:
        """Return the line the status bar shows."""
        return self._ui.status()
