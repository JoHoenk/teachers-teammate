"""A reporter that keeps the run's lines, so a test can read them back."""

from __future__ import annotations


class FakeReporter:
    """:class:`~teachers_teammate.application.ports.Reporter` that records every line."""

    def __init__(self) -> None:
        #: Every line the run wrote, in the order it wrote it.
        self.lines: list[str] = []
        #: The warnings alone, which a test holds against what it expects.
        self.warnings: list[str] = []
        #: The failures alone.
        self.errors: list[str] = []

    def status(self, line: str) -> None:
        """Keep a line of progress."""
        self.lines.append(line)

    def warn(self, line: str) -> None:
        """Keep a warning."""
        self.warnings.append(line)
        self.lines.append(line)

    def error(self, line: str) -> None:
        """Keep a failure."""
        self.errors.append(line)
        self.lines.append(line)
