"""What a run said, kept for a test that checks events rather than sentences.

Every test carries this fake, a test of the tooling included, so it imports no layer at run
time: the events are asked for by what they carry.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from teachers_teammate.domain.run_events import RunEvent
    from teachers_teammate.texts.report import Line


class RecordedEvents:
    """The events one run sent, in order, and the ways a test asks for them."""

    def __init__(self) -> None:
        self.events: list[Any] = []

    def __call__(self, event: RunEvent) -> None:
        """Take one event of the run."""
        self.events.append(event)

    def of[T](self, kind: type[T]) -> list[T]:
        """Return every event of *kind*, in the order it came."""
        return [event for event in self.events if isinstance(event, kind)]

    def kinds(self) -> list[str]:
        """Return the name of each event in order: a run's shape, without what it carried."""
        return [type(event).__name__ for event in self.events]

    def lines(self) -> list[Line]:
        """Return every line the events word, as the command line and the log show them."""
        from teachers_teammate.texts import report as report_text  # noqa: PLC0415

        return [line for event in self.events for line in report_text.lines(event)]

    def texts(self) -> list[str]:
        """Return the text of every line, in order."""
        return [line.text for line in self.lines()]

    def said(self, level: str) -> list[str]:
        """Return the text of every line of *level*, as the command line and the log show it."""
        return [line.text for line in self.lines() if line.level == level]

    def remarks(self, kind: str | None = None) -> list[str]:
        """Return what the run's remarks say, of *kind* alone when it is given."""
        said: list[str] = []
        for event in self.events:
            message = getattr(event, "message", None)
            if message is None or (kind is not None and getattr(event, "kind", None) != kind):
                continue
            said.append(str(message))
        return said

    def warnings(self) -> list[str]:
        """Return what the run's warnings say, in the order it said them."""
        return self.remarks("warning")

    def errors(self) -> list[str]:
        """Return what the run's failures say, in the order it said them."""
        return self.remarks("error")

    def clear(self) -> None:
        """Forget every event, so a test reads only the ones after this point."""
        self.events.clear()
