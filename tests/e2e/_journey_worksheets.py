"""The worksheets journey: a school's printed text is not the student's work.

The three documents are one worksheet: the school's header, the task lines and the form labels are
the same in each, while every student's answers differ.  The run reads the queue before it
proofreads anything, finds the lines the documents share, and leaves them out of what it sends: the
stand-in receives the answers and none of the header, and the stored text has the printed lines
back.

The Check tab draws those lines grey and the strip above the texts counts them; the Word file keeps
them grey and italic.  Then the teacher proofreads printed text of one document after all, turns the
switch off for a run that proofreads everything, and finally runs two documents: fewer than three
copies never make a pattern, so nothing is marked.

The proofreading server is a stand-in on this computer with no cloud tag, so no run asks whether
the documents may leave it; the documents are text files, so no reader model is needed.
"""

from __future__ import annotations

try:  # Bazel and a checkout hold the walk's guards as a module of this package
    from tests.e2e._stand_in import ProofreadingSetup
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
    from _stand_in import ProofreadingSetup  # ty: ignore[unresolved-import]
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
from pathlib import Path
from typing import Any

from docx import Document
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QCheckBox, QLabel, QTextEdit
from teachers_teammate.gui import _handles
from teachers_teammate.gui import _theme
from teachers_teammate.texts import check as check_text
from teachers_teammate.texts import dialogs as dlg

#: The header every document of the worksheet carries, and the two tasks under it.
SCHOOL = "Gymnasium Musterstadt\nEnglische Klassenarbeit"
CLASS_LINE = "Klasse 8a"
FORM_LINE = "Name: Schüler"
TASK_ONE = "Aufgabe 1 Read the text and answer the questions."
TASK_TWO = "Aufgabe 2 Erkläre in eigenen Worten, was der Autor meint."

#: The lines no request may carry and every Word file keeps: the header and the tasks.  The class
#: line and the form line are the student's half of a label, so nothing here says where they end.
PRINTED = (*SCHOOL.splitlines(), TASK_ONE, TASK_TWO)

#: How Word writes the printed text: grey (``0x666666``, what the builder's own test pins) and
#: italic, so it stands out as left alone.
PRINTED_GREY = "666666"

#: The three documents, one text file each.
FIRST_NAME = "Arbeit Anna.txt"
SECOND_NAME = "Arbeit Bernd.txt"
THIRD_NAME = "Arbeit Clara.txt"
NAMES = (FIRST_NAME, SECOND_NAME, THIRD_NAME)

#: One answer of each document's own: the request that carries it is that document's.
ANSWERS = (
    (
        "Der Junge zieht mit seiner Familie in eine fremde Stadt.",
        "Er vermisst seinen Freund aus der alten Straße.",
    ),
    (
        "Der Autor beschreibt eine Klasse auf einer langen Reise.",
        "Am Ende findet die Klasse wieder nach Hause.",
    ),
    (
        "Die Hauptfigur streitet sich mit ihrem besten Freund.",
        "Beide vertragen sich erst am letzten Schultag.",
    ),
)

#: Fresh answers for the run with the switch off: a text the store has no proofreading for, so
#: every document is proofread again and the run shows what the switch does.
LATER = (
    (
        "Die Erzählerin denkt an ihren ersten Schultag zurück.",
        "Sie beschreibt die Aufregung vor der Tür.",
    ),
    (
        "Ein Lehrer erklärt der Klasse die neue Aufgabe.",
        "Die Schüler arbeiten danach in kleinen Gruppen.",
    ),
    (
        "Der Ausflug führt die Klasse in den Stadtwald.",
        "Am Nachmittag schreiben alle einen Bericht.",
    ),
)

#: The two documents of the last step: copies of the same worksheet the run has not marked yet.
TWO_NAMES = ("Arbeit Dora.txt", "Arbeit Emil.txt")

#: Their answers, and their own text: two copies never make a pattern.
LATEST = (
    (
        "Der Film handelt von einer Reise durch die Wüste.",
        "Die Kinder bauen am Ende ein Zelt auf.",
    ),
    (
        "Die Geschichte spielt in einem kleinen Dorf.",
        "Am Sonntag feiern alle ein großes Fest.",
    ),
)


def _sheet(answers: tuple[str, str]) -> str:
    """Return one document of the worksheet: the print every copy shares, then its own answers."""
    first, second = answers
    return f"{SCHOOL}\n{CLASS_LINE}\n{FORM_LINE}\n{TASK_ONE}\n{first}\n{TASK_TWO}\n{second}\n"


def write_inputs(folder: Path) -> None:
    """Draw the three text files the journey works on: one worksheet, three students."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, answers in zip(NAMES, ANSWERS, strict=True):
        (folder / name).write_text(_sheet(answers), encoding="utf-8")


def _settings(root: Path, server: ProofreadingSetup | None) -> None:
    """Write the settings the worksheets journey runs with.

    The proofreading asks a local stand-in, so no run asks whether the documents may leave the
    computer, and the switch that leaves a worksheet's printed text alone is on.
    """
    write_text_settings(root, server, language="German", extra=("skip_task_text = true",))


STEPS: tuple[tuple[str, str], ...] = (
    ("start", "_step_start"),
    ("choose-folder", "_step_choose_folder"),
    ("printed-left-alone", "_step_printed_left_alone"),
    ("word-grey", "_step_word_grey"),
    ("after-all", "_step_after_all"),
    ("switch-off", "_step_switch_off"),
    ("two-documents", "_step_two_documents"),
)

#: The criteria of ``docs/requirements`` each step of this journey verifies, by step name.
CRITERIA: dict[str, list[str]] = {
    "printed-left-alone": ["Leave_The_Printed_Text_Alone_Grey_And_Counted"],
    "word-grey": ["Leave_The_Printed_Text_Alone_Grey_And_Italic_In_Word"],
    "after-all": ["Leave_The_Printed_Text_Alone_Proofread_After_All"],
    "switch-off": ["Leave_The_Printed_Text_Alone_Can_Be_Switched_Off"],
    "two-documents": ["Leave_The_Printed_Text_Alone_Needs_Three_Documents"],
}


#: The worksheets journey: what a run leaves alone, and what the teacher does about it.
WORKSHEETS = Journey(
    name="worksheets",
    settings=_settings,
    inputs=write_inputs,
    steps=STEPS,
    criteria=CRITERIA,
    needs=frozenset({"proofreading"}),
)


def _grey_ranges(view: QTextEdit) -> list[tuple[int, int]]:
    """Return the places of *view* that stand in the theme's muted role and in nothing else.

    The printed text is drawn as one overlay per passage, in the muted text colour and with no
    background of its own, so the marks over it win; a mark brings its own background.
    """
    muted = QColor(_theme.MUTED).name()
    found: list[tuple[int, int]] = []
    for selection in view.extraSelections():
        if selection.format.background().style() != Qt.BrushStyle.NoBrush:
            continue
        if selection.format.foreground().color().name() != muted:
            continue
        cursor = selection.cursor
        found.append((cursor.selectionStart(), cursor.selectionEnd()))
    return found


def _runs(container: Any) -> list[Any]:
    """Return every run of *container*, the paragraphs' and the table cells' alike."""
    found = [run for paragraph in container.paragraphs for run in paragraph.runs]
    for table in container.tables:
        for row in table.rows:
            for cell in row.cells:
                found.extend(_runs(cell))
    return found


def _correction_runs(path: Path) -> list[Any]:
    """Return the runs of the Word file's corrected column; the explanations are no part of it."""
    document = Document(str(path))
    return _runs(document.tables[0].rows[1].cells[2])


def _grey(run: Any) -> bool:
    """Whether a Word run is written the way the printed text is: grey and italic."""
    colour = run.font.color
    return bool(run.italic) and colour.rgb is not None and str(colour.rgb) == PRINTED_GREY


class WorksheetsWalk(Walk):
    """The walk of a teacher whose run leaves the worksheet's printed text alone."""

    JOURNEY = WORKSHEETS

    # ── the steps ─────────────────────────────────────────────────────────

    def _step_start(self) -> None:
        """Build the real window on the walk's services and show it."""
        self._open_window()

    def _step_choose_folder(self) -> None:
        """Write the three text files, then choose their folder the way a teacher does."""
        self._choose_inputs(NAMES)

    def _step_printed_left_alone(self) -> None:
        """Run the worksheet, and see that nothing of the print went out and the texts show it."""
        sent = self._proofread_all("the run that leaves the printed text alone")
        self._assert_each_was_sent(sent, NAMES, ANSWERS)
        leaked = sorted({line for line in PRINTED if any(line in one["user"] for one in sent)})
        if leaked:
            raise _Failed(f"the printed text left the computer: {leaked}")
        kept = self._stored(self._source(FIRST_NAME)).corrected
        back = [line for line in (TASK_ONE, TASK_TWO) if line not in kept]
        if back:
            raise _Failed(f"the stored text lost the printed text {back}: {kept[:200]!r}")

        source = self._source(FIRST_NAME)
        self._ui.open_document(source)
        strip = self._child(QLabel, _handles.CHECK_BANNER_TEXT)
        self._settle(strip.isVisible, "the strip above the texts", UI_S)
        read = self._child(QTextEdit, _handles.READ_VIEW)
        grey = _grey_ranges(read)
        if not grey:
            raise _Failed("what was read draws none of the printed text grey")
        wanted = check_text.task_text_notice(len(grey))
        if plain_words(strip.text()) != plain_words(wanted):
            raise _Failed(f"the strip says {plain_words(strip.text())!r}, not {wanted!r}")
        final = self._child(QTextEdit, _handles.FINAL_VIEW)
        if not _grey_ranges(final):
            raise _Failed("the corrected text draws none of the printed text grey")
        self._readings["printed-left-alone"] = f"{len(grey)} passages grey — {wanted}"

    def _step_word_grey(self) -> None:
        """The Word file keeps the printed text grey and italic, and the student's words as they are."""
        path = self._run_docx(FIRST_NAME)
        if not path.is_file():
            raise _Failed(f"no Word file at {path}")
        runs = _correction_runs(path)
        printed = [run.text for run in runs if _grey(run)]
        if not printed:
            raise _Failed(
                f"no grey and italic run in {path.name}: {[run.text[:20] for run in runs]}"
            )
        written = "\n".join(printed)
        missing = [line for line in (TASK_ONE, TASK_TWO) if line not in written]
        if missing:
            raise _Failed(f"the printed text is not the grey one: {missing} in {written[:160]!r}")
        answer = " ".join(ANSWERS[0][0].split()[:4])
        own = [run for run in runs if answer in run.text]
        if not own:
            raise _Failed(f"the Word file lost the answer {answer!r}")
        if any(run.italic for run in own):
            raise _Failed(f"the student's answer is written as printed text: {answer!r}")
        self._readings["word-grey"] = f"{len(printed)} grey runs, {len(runs)} runs"

    def _step_after_all(self) -> None:
        """Proofread one document's printed text after all, and see that the next run sends it."""
        source = self._source(FIRST_NAME)
        self._ui.open_document(source)
        strip = self._child(QLabel, _handles.CHECK_BANNER_TEXT)
        button = self._button(_handles.CHECK_BANNER_ACTION)
        self._settle(button.isVisible, "the strip's button", UI_S)
        if plain_words(button.text()) != plain_words(check_text.PROOFREAD_TASK_TEXT_AGAIN):
            raise _Failed(f"the strip offers {plain_words(button.text())!r}")
        button.click()
        self._settle(
            lambda: plain_words(strip.text()) == plain_words(check_text.TASK_TEXT_PROOFREAD),
            "the strip to say the printed text is proofread in this document",
            UI_S,
        )

        sent = self._proofread_all("the run after Proofread this after all")
        if not any(TASK_ONE in one["user"] and ANSWERS[0][0] in one["user"] for one in sent):
            raise _Failed(f"the run sent none of the printed text: {self._said(sent)}")
        stray = [name for name in NAMES[1:] if self._carried(sent, ANSWERS[NAMES.index(name)][0])]
        if stray:
            raise _Failed(f"the run proofread {stray} as well: {self._said(sent)}")
        self._readings["after-all"] = f"{len(sent)} request(s) with the header"

    def _step_switch_off(self) -> None:
        """Turn the switch off and run fresh documents: the printed text goes out with the rest."""
        self._set_switch(False)
        self._write(NAMES, LATER)
        self._choose_again(NAMES)
        sent = self._proofread_all("the run with the switch off")
        self._assert_each_was_sent(sent, NAMES, LATER)
        alone = [
            line for line in (TASK_ONE, TASK_TWO) if not any(line in one["user"] for one in sent)
        ]
        if alone:
            raise _Failed(f"the run left {alone} alone although the switch is off")
        self._readings["switch-off"] = f"{len(sent)} requests, the printed text in each"

    def _step_two_documents(self) -> None:
        """Run two documents only: fewer than three copies never make a pattern."""
        self._set_switch(True)
        for name in NAMES:
            (self._inputs() / name).unlink()
        self._write(TWO_NAMES, LATEST)
        self._choose_again(TWO_NAMES)

        sent = self._proofread_all("the run over two documents")
        self._assert_each_was_sent(sent, TWO_NAMES, LATEST)
        missing = [
            line for line in (TASK_ONE, TASK_TWO) if not any(line in one["user"] for one in sent)
        ]
        if missing:
            raise _Failed(f"the run marked printed text in a queue of two: {missing}")
        path = self._run_docx(TWO_NAMES[0])
        if not path.is_file():
            raise _Failed(f"no Word file at {path}")
        if any(_grey(run) for run in _runs(Document(str(path)))):
            raise _Failed(f"{path.name} writes printed text grey, although none was found")
        self._readings["two-documents"] = f"{len(sent)} requests, no printed text marked"

    # ── what the steps do to the app ──────────────────────────────────────

    def _set_switch(self, on: bool) -> None:
        """Turn *Don't proofread the task text* on or off in the proofreading options."""

        def inside(modal: Any) -> None:
            box = self._of(modal, QCheckBox, _handles.SKIP_TASK_TEXT_BOX)
            if box.isChecked() != on:
                box.click()
            if box.isChecked() != on:
                raise _Failed(f"the switch stays {'on' if on else 'off'} after a click")
            modal.accept()

        self._in_modal(lambda: self._button(_handles.PROOFREAD_OPTIONS_BUTTON).click(), inside)

    def _write(self, names: Sequence[str], answers: Sequence[tuple[str, str]]) -> None:
        """Write *names*, one worksheet document each, carrying *answers*."""
        for name, sheet in zip(names, answers, strict=True):
            (self._inputs() / name).write_text(_sheet(sheet), encoding="utf-8")

    def _choose_again(self, names: Sequence[str]) -> None:
        """Choose the input folder again, and check the rows it makes now."""
        self._choose_folder(
            _handles.INPUT_FOLDER_BUTTON,
            _handles.INPUT_PATH,
            self._inputs(),
            title=dlg.select_input_folder().title,
        )
        self._settle(
            lambda: len(self._queue().queued_source_ids()) == len(names),
            f"the {len(names)} rows",
            UI_S,
        )
        held = self._names(self._queue().queued_source_ids())
        if sorted(held) != sorted(names):
            raise _Failed(f"the queue holds {held}")

    # ── what the steps read off the app ────────────────────────────────────

    def _assert_each_was_sent(
        self, sent: Sequence[dict[str, str]], names: Sequence[str], answers: Sequence[Any]
    ) -> None:
        """Fail the step unless a request carried each of *names* with its own first answer."""
        for name, sheet in zip(names, answers, strict=True):
            if not self._carried(sent, sheet[0]):
                raise _Failed(f"no request carried {name}: {self._said(sent)}")

    @staticmethod
    def _carried(sent: Sequence[dict[str, str]], answer: str) -> bool:
        """Whether one of *sent* carried *answer*, which tells the document apart."""
        return any(answer in one.get("user", "") for one in sent)
