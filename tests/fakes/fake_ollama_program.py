"""The Ollama program as a test scripts it: whether it is there, and whether it was started.

``OllamaProgram`` keeps nothing: it says where the program is, whether this platform may start it
and how much room its disk has, and it starts it.  A test hands one of these to
:class:`~teachers_teammate.application.ai_resources._servers.OllamaServerService`, so the service's policy
— when the program is looked for, what it offers — stays the real one.
"""

from __future__ import annotations

from teachers_teammate.application.ports import OllamaProgram


class FakeOllamaProgram:
    """The program of this computer: what a test scripted, and the starts it recorded."""

    def __init__(
        self,
        *,
        found: bool = True,
        startable: bool = False,
        free_gb: float | None = None,
    ) -> None:
        #: Whether the program is on this computer.
        self.installed = found
        #: Whether this platform may start it for the teacher.
        self.startable = startable
        #: The free space of the disk its models go on.
        self.free_gb = free_gb
        #: How often the app looked for the program.
        self.looks = 0
        #: Each start the program took, as the port does it: nothing when it is not there.
        self.starts: list[str] = []

    def found(self) -> bool:
        """Return whether the scripted program is on this computer, counting the look."""
        self.looks += 1
        return self.installed

    def can_start(self) -> bool:
        """Return whether this platform may start it."""
        return self.startable

    def start(self) -> None:
        """Record a start, as a program that is there and may be started does."""
        if self.installed and self.startable:
            self.starts.append("started")

    def free_disk_gb(self) -> float | None:
        """Return the scripted free space of the disk the models go on."""
        return self.free_gb


def as_ollama_program(program: FakeOllamaProgram) -> OllamaProgram:
    """Return *program* as the port, so the type checker holds it to it."""
    return program
