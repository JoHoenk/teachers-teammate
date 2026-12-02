"""The composition root of a tool's record store: the app's one atomic write, and nothing else.

A tool's record store writes the only human data it holds — marks, accepted alternatives,
manifests, the index — and it must replace a file the way the app does, or a crash leaves half a
file behind.  It stays apart from ``tool_composition``, so a store that reads and writes records
loads no engine.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from .atomic_file import write_text_atomic

WriteText = Callable[[Path, str], None]
"""``(path, text)``: replace a file so a reader sees the old one or the new one, never half."""


def tool_write_text() -> WriteText:
    """Return the app's atomic write: how a tool's record store replaces one of its files."""
    return write_text_atomic
