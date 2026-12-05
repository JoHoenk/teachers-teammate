"""Measuring and removing the files the app keeps, a failure logged and the file left."""

from __future__ import annotations

from collections.abc import Iterator
import logging
from pathlib import Path
import shutil

from ..messages import kind_of

__all__ = ["bytes_of", "empty_folder", "files_under", "remove_tree"]

_logger = logging.getLogger(__name__)


def files_under(root: Path) -> Iterator[Path]:
    """Yield every file below *root*; a folder that is not there holds none."""
    if not root.is_dir():
        return
    for path in root.rglob("*"):
        if path.is_file():
            yield path


def bytes_of(path: Path) -> int:
    """Return the size of *path*, ``0`` when it cannot be measured."""
    try:
        return path.stat().st_size
    except OSError as exc:
        _logger.debug("Cannot measure the stored file %s: %s", path, kind_of(exc))
        return 0


def remove_tree(root: Path) -> None:
    """Delete *root* with everything in it; a folder that is not there is nothing to do."""
    try:
        shutil.rmtree(root)
    except FileNotFoundError:  # nothing stored, so nothing to delete
        return
    except OSError as exc:
        _logger.warning("Cannot delete all stored results in %s: %s", root, kind_of(exc))


def empty_folder(folder: Path) -> None:
    """Delete what *folder* holds and keep the folder itself."""
    try:
        entries = list(folder.iterdir())
    except FileNotFoundError:  # no folder of the teacher's work, so nothing to empty
        return
    except OSError as exc:
        _logger.warning("Cannot read the folder of the teacher's work %s: %s", folder, kind_of(exc))
        return
    for entry in entries:
        try:
            if entry.is_dir():
                shutil.rmtree(entry)
            else:
                entry.unlink(missing_ok=True)
        except OSError as exc:
            _logger.warning("Cannot delete %s: %s", entry, kind_of(exc))
