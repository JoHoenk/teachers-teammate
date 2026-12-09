"""Run the app walkthrough in this process with one thing broken, for a test to check the report.

``tests/gui/test_gui_main_walkthrough.py`` starts this as a process of its own, one per walk: a
walk that hangs or aborts ends its own process and leaves a result for the test to read, where the
same walk in the test's process would end the whole test run.  Not part of the bundle: the bundle
runs ``walkthrough.py`` alone.

    python -m tests.e2e.walk_checked <fault> <result.json> [--journey <name>]

Every further argument goes to the walk itself, so ``--journey`` and its like reach it here too.

``plain`` breaks nothing and then checks that no thread of Python's is left running; exit code 3
says one is.  ``proofreading`` breaks nothing either and lets the run proofread against
:class:`~tests.fakes.fake_ollama.FakeOllama`, which stays open for the whole walk; the models it
serves are the journey's (:data:`MODELS`), so a journey about sending text away gets a cloud tag.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
import sys
import threading

from PySide6.QtWidgets import QDialog, QLabel, QVBoxLayout

from teachers_teammate.gui import _dialogs
from teachers_teammate.gui._run_controller import RunController
from teachers_teammate.gui._run_start import RunStartController
from teachers_teammate import composition
from teachers_teammate.texts import dialogs as dlg
from tests.e2e import walkthrough
from tests.e2e._walk import ProofreadingSetup, Walk
from tests.fakes.fake_ollama import FakeOllama, ProofreadingAnswers

LEFT_RUNNING = 3

#: The watchdog of the walk that hangs: long enough for a slow machine to reach the run step.
HANG_WALK_S = 60.0

#: The model tag the proofreading stand-in serves.  Not in the catalog, so no run warns about the
#: memory it would need and nothing is downloaded.
PROOFREADING_MODEL = "walkthrough-proofreader:1b"
#: The second model the compare window asks beside it; it writes another word in the same place.
COMPARE_MODEL = "walkthrough-second:1b"

#: The privacy journey's model: a cloud tag makes the proofreading step *online*
#: (``domain/data_location.classify_ollama``) while the stand-in itself stays on this computer,
#: which is the question that journey walks.
PRIVACY_MODEL = "walkthrough-proofreader:cloud"
PRIVACY_COMPARE_MODEL = "walkthrough-second:cloud"

#: The models the stand-in serves for each journey, by the name ``--journey`` takes; a journey
#: that names none gets :data:`PROOFREADING_MODEL` and :data:`COMPARE_MODEL`.
MODELS: dict[str, tuple[str, str]] = {
    "privacy": (PRIVACY_MODEL, PRIVACY_COMPARE_MODEL),
}

#: The servers a walk talks to, kept open for as long as the walk runs.
_SERVERS: list[FakeOllama] = []


def _reader_raises() -> None:
    """The text reader raises when it is built."""

    def broken(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError("the reader is broken")

    composition.PpOcrProcessor = broken  # ty: ignore[invalid-assignment]


def _unexpected_dialog() -> None:
    """Run asks a question the step did not announce."""
    run_as_asked = RunStartController.start

    def noisy_on_run(self: RunStartController) -> None:
        _dialogs.notify(self._view.window, dlg.no_files_selected())
        run_as_asked(self)

    RunStartController.start = noisy_on_run


def _unexpected_window() -> None:
    """Run opens a window of its own, after the run has started."""
    run_as_asked = RunStartController.start

    def modal_on_run(self: RunStartController) -> None:
        run_as_asked(self)
        dialog = QDialog(self._view.window)
        dialog.setWindowTitle("The run can't start")
        layout = QVBoxLayout(dialog)
        layout.addWidget(QLabel("<b>The run can't start:</b>"))
        layout.addWidget(QLabel("The built-in reader is not downloaded yet."))
        dialog.exec()

    RunStartController.start = modal_on_run


def _slot_raises() -> None:
    """A slot of the run controller raises while the run goes on."""

    def broken(self: RunController, _steps: int) -> None:
        raise RuntimeError("a slot broke")

    RunController._set_steps_done = broken  # ty: ignore[invalid-assignment]


def _journey_of(walked: Sequence[str]) -> str:
    """Return the journey *walked* names; without ``--journey`` the walk runs the teacher's."""
    for index, argument in enumerate(walked):
        if argument == "--journey" and index + 1 < len(walked):
            return walked[index + 1]
        if argument.startswith("--journey="):
            return argument.split("=", 1)[1]
    return walkthrough.TEACHER_NAME


def _proofreading(journey: str) -> ProofreadingSetup:
    """Answer the proofreading like a model would, and let the walk work with the changed text."""
    model, compare = MODELS.get(journey, (PROOFREADING_MODEL, COMPARE_MODEL))
    server = FakeOllama()
    _SERVERS.append(server)
    server.install(model)
    server.install(compare)
    setup = ProofreadingSetup(url=server.url, model=model, compare_model=compare)
    server.answer_chats(
        ProofreadingAnswers(
            last_word=setup.word,
            last_words=((setup.compare_model, setup.compare_word),),
            explanation=setup.explanation,
            category=setup.category,
            report=setup.report,
        )
    )
    return setup


def _hangs() -> None:
    """The reader never returns, so the watchdog has to end the walk."""
    import time  # noqa: PLC0415

    def stuck(*_args: object, **_kwargs: object) -> object:
        time.sleep(3600)

    composition.PpOcrProcessor = stuck  # ty: ignore[invalid-assignment]
    Walk.TIMEOUT_S = HANG_WALK_S


FAULTS: dict[str, Callable[[], None]] = {
    "plain": lambda: None,
    "reader-raises": _reader_raises,
    "unexpected-dialog": _unexpected_dialog,
    "unexpected-window": _unexpected_window,
    "slot-raises": _slot_raises,
    "hangs": _hangs,
}

#: The walk that breaks nothing and lets the run proofread.
PROOFREADING = "proofreading"


def main(argv: list[str]) -> int:
    """Break what *argv* names, walk it as the rest of *argv* asks, and return the walk's exit code."""
    fault, out, *walked = argv
    proofreading = _proofreading(_journey_of(walked)) if fault == PROOFREADING else None
    if fault != PROOFREADING:
        FAULTS[fault]()
    before = set(threading.enumerate())
    code = walkthrough.main([out, *walked], proofreading=proofreading)
    if fault == "plain" and code == 0 and set(threading.enumerate()) - before:
        return LEFT_RUNNING
    return code


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
