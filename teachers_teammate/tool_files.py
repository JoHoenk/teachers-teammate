"""The composition root of a tool's files: the app's atomic write and its model files.

A tool's record store writes the only human data it holds — marks, accepted alternatives,
manifests, the index — and it must replace a file the way the app does, or a crash leaves half a
file behind.  A page preparation and the built-in reader find their models in the app's folder.
It stays apart from ``tool_composition``, so a tool that only handles files loads no engine.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from .atomic_file import write_text_atomic

if TYPE_CHECKING:
    from .application.ports import InstalledModelFiles

WriteText = Callable[[Path, str], None]
"""``(path, text)``: replace a file so a reader sees the old one or the new one, never half."""


def tool_write_text() -> WriteText:
    """Return the app's atomic write: how a tool's record store replaces one of its files."""
    return write_text_atomic


def tool_model_store() -> InstalledModelFiles:
    """Return the app's model files, for a tool that prepares pages or reads them.

    The adapter is imported here, so a record store does not load it.
    """
    from .infrastructure.model_files import ModelStore  # noqa: PLC0415

    return ModelStore()
