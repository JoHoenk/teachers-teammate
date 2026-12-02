"""The store's files: JSON Lines with sorted keys, and the app's one atomic write behind them.

A run file, a test set, a marks file and the index hold the only human data the tools keep, so each
is written whole, with sorted keys, in one step: the app's `write_text_atomic`, handed over by
`teachers_teammate/tool_files.py`.  The tools keep no second copy of it, and a crash
never leaves half a record file behind.

Nothing here decides *what* to write: the records come from :mod:`..core.records`, the formats from
:mod:`..core.formats`.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import json
from pathlib import Path
from typing import Any

from teachers_teammate.tool_files import tool_write_text


def write_text_atomic(path: Path, text: str) -> None:
    """Write *text* to *path* so a reader sees the old file or the new one, never half of either."""
    tool_write_text()(path, text)


def write_jsonl(path: Path, records: Iterable[Mapping[str, Any]]) -> None:
    """Write *records* to *path*, one JSON object per line, sorted keys, replacing the file.

    Sorted keys and one record per line keep ``git diff`` readable: a new run is one file, and a
    corrected one shows the lines that changed.  The file is written atomically, so a reader never
    sees half of it.
    """
    lines = [json.dumps(record, ensure_ascii=False, sort_keys=True) for record in records]
    write_text_atomic(path, "\n".join(lines) + "\n")


__all__ = ["write_jsonl", "write_text_atomic"]
