"""A program a test starts, standing in for ``subprocess.Popen`` and its pipes.

The pip installs, the spaCy downloads and the keep-awake helpers all start a program and read what
it says.  A test starts a :class:`FakeProcess` instead: ``stdout`` and ``stderr`` are
:class:`FakePipe` objects, readable the way ``Popen`` opens them, and the calls the app makes --
``wait``, ``poll``, ``terminate``, ``kill``, ``close`` -- are recorded on it.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
import subprocess
import threading


class FakePipe:
    """One pipe of a :class:`FakeProcess`: what the program printed, read as ``Popen`` reads it.

    ``chunks`` are handed out in order; a pipe of ``bytes`` reads as ``bytes``, one of ``str`` as
    ``str``.  With a *gate*, the first read blocks until the event is set -- a program that keeps
    the teacher waiting.
    """

    def __init__(
        self, chunks: Sequence[str | bytes] = (), *, gate: threading.Event | None = None
    ) -> None:
        self._chunks = list(chunks)
        self._gate = gate
        #: Whether the app closed the pipe.
        self.closed = False

    def __iter__(self) -> Iterator[str | bytes]:
        while not self.closed and self._chunks:
            yield self._chunks.pop(0)

    def readline(self) -> str | bytes:
        """Return the next chunk, waiting for the program while it is still silent."""
        self._wait()
        return self._chunks.pop(0) if self._chunks else self._nothing()

    def read(self) -> str | bytes:
        """Return everything that is left."""
        self._wait()
        as_bytes = self._bytes()
        rest, self._chunks = self._chunks, []
        if as_bytes:
            return b"".join(chunk for chunk in rest if isinstance(chunk, bytes))
        return "".join(chunk for chunk in rest if isinstance(chunk, str))

    def close(self) -> None:
        """Close the pipe, as the app does once the program has ended."""
        self.closed = True

    def _wait(self) -> None:
        if self._gate is not None:
            self._gate.wait()

    def _bytes(self) -> bool:
        return isinstance(self._chunks[0], bytes) if self._chunks else True

    def _nothing(self) -> str | bytes:
        return b"" if self._bytes() else ""


class FakeProcess:
    """A program a test starts, with the calls the app makes on one.

    ``lines`` is what it prints on stdout.  With ``exits`` it has ended at once with
    ``returncode``; otherwise it keeps running until :meth:`terminate` or :meth:`kill`, and
    :meth:`wait` times out the way a live program does.
    """

    def __init__(
        self,
        lines: Sequence[str | bytes] = (),
        *,
        exits: bool = False,
        returncode: int = 0,
        stderr: str | bytes = b"",
        gate: threading.Event | None = None,
    ) -> None:
        self._exits = exits
        self._ran = returncode
        #: The code it ended with, ``None`` while it runs.
        self.returncode: int | None = returncode if exits else None
        #: What it printed, and what it complained on.
        self.stdout = FakePipe(lines, gate=gate)
        self.stderr = FakePipe([stderr] if stderr else [])
        #: Whether the app asked it to stop, and whether it had to be killed.
        self.terminated = False
        self.killed = False

    def wait(self, timeout: float | None = None) -> int:
        """Report the exit code, or time out while the program is still running."""
        if not (self._exits or self.terminated or self.killed):
            raise subprocess.TimeoutExpired("cmd", timeout or 0)
        self.returncode = -9 if self.killed else (self.returncode or self._ran)
        return self.returncode

    def poll(self) -> int | None:
        """Return the exit code once it ended, ``None`` while it runs."""
        return self.returncode

    def terminate(self) -> None:
        """Ask it to stop."""
        self.terminated = True
        self.returncode = -15

    def kill(self) -> None:
        """Kill it."""
        self.killed = True
        self.returncode = -9

    def __enter__(self) -> FakeProcess:
        return self

    def __exit__(self, *_exc: object) -> None:
        return None
