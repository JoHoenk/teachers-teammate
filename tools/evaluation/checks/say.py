"""How a check says a line: the tool that runs it decides where the line goes."""

from __future__ import annotations

from collections.abc import Callable

Say = Callable[[str], None]
"""Takes one line of a run as soon as there is one."""

__all__ = ["Say"]
