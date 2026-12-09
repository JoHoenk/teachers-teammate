"""The worker the window starts, saying the events a test writes instead of running a batch.

The run controller listens to one thing: the worker's ``progress`` signal, which carries a
``RunEvent`` of ``domain/run_events.py``.  A real worker says those events from its own thread;
this one says them from the GUI thread, so a test that writes ``FileStarted`` sees the window
show it before the line ends.  It has the shape of ``OCRWorker`` — the two stop events,
``request_stop``, ``isRunning`` and ``wait`` — so nothing in the window knows which one it
drives.

A script is the events of one run in order, with a :class:`Hold` where the run waits for the
test: that is where a test clicks Stop mid-run, or reads what the window shows meanwhile.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
import threading
from typing import Any

from PySide6.QtCore import QObject, QTimer, Signal

from teachers_teammate.application.run import RunService
from teachers_teammate.config import Config
from teachers_teammate.domain.run_events import RunEvent, RunFinished, RunSettings


class Hold:
    """A point of a script where the run waits until the test lets it go on.

    ``ScriptedWorker.held`` says the run waits here; :meth:`ScriptedWorker.resume` says to go on.
    """

    def __repr__(self) -> str:
        return "Hold()"


#: A step of a script: an event of the run, or the point where it waits for the test.
Step = RunEvent | Hold


def run_settings(**overrides: Any) -> RunSettings:
    """Return the settings a scripted run announces: one plain run, unless a test says otherwise."""
    plain = RunSettings(
        recognition=True,
        engine="ppocr",
        model="",
        preprocess="",
        language="English",
        ollama_url=None,
        input_dir=Path("/tmp/in"),
        output_dir=Path("/tmp/out"),
        recursive=False,
        debug=False,
        correction=None,
        anonymization=False,
        evaluation=None,
        docx_format=None,
        text_files=(False, False),
    )
    return dataclasses.replace(plain, **overrides)


class ScriptedWorker(QObject):
    """The shape of ``OCRWorker``, saying what a test writes and nothing else.

    It is the window's ``worker_factory``, so ``workers[-1]`` is the worker of the last run a test
    started.  :meth:`say` is one event now; :meth:`play` is a whole script, one step per turn of
    the event loop, stopping at each :class:`Hold`.
    """

    #: What the run says: one ``RunEvent`` at a time, as the real worker says it.
    progress = Signal(object)

    def __init__(
        self,
        _config: Config | None = None,
        files: list[Path] | None = None,
        run_service: RunService | None = None,
    ) -> None:
        super().__init__()
        self.files = list(files or [])
        self.run_service = run_service
        #: Set by ``request_stop``; what a test reads to see whether Stop was pressed.
        self.stop_event = threading.Event()
        self.stop_after_file_event = threading.Event()
        self._script: list[Step] = []
        #: Whether the run waits at a :class:`Hold` for the test.
        self.held = False
        #: Whether the run said its end, or its script was played to the end.
        self.done = False
        self._running = False

    # ── what a window drives ─────────────────────────────────────────────────

    def start(self) -> None:
        """Go: the run is on until it says its end."""
        self._running = True

    def isRunning(self) -> bool:  # Qt's spelling
        return self._running

    def request_stop(self, *, now: bool) -> None:
        """Ask the run to stop: after the file being processed, or (*now*) at its next step."""
        self.stop_after_file_event.set()
        if now:
            self.stop_event.set()

    def wait(self, _msecs: int) -> bool:
        """End at once: there is no thread to wait for."""
        self._running = False
        return True

    # ── what a test drives ───────────────────────────────────────────────────

    def say(self, *events: RunEvent) -> None:
        """Say *events* now, in order, through the window's signal, as the run would."""
        for event in events:
            self.progress.emit(event)
            # Like the real thread, still running while the window shows the end.
            if isinstance(event, RunFinished):
                self._running = False
                self.done = True

    def play(self, *steps: Step) -> None:
        """Say *steps* from now on, one turn of the event loop each, stopping at a :class:`Hold`."""
        self._script = list(steps)
        self.done = False
        self._running = True
        QTimer.singleShot(0, self._next)

    def resume(self) -> None:
        """Go on after a :class:`Hold`."""
        self.held = False
        QTimer.singleShot(0, self._next)

    def _next(self) -> None:
        """Say the next step of the script, waiting at a :class:`Hold`."""
        if not self._script:
            self._running = False
            self.done = True
            return
        step = self._script.pop(0)
        if isinstance(step, Hold):
            self.held = True
            return
        self.say(step)
        QTimer.singleShot(0, self._next)
