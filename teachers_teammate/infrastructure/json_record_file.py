"""One JSON record file, with the policy of the store that owns it.

Five stores keep a JSON record per document: the compared results, the teacher's verdicts on
their changes, the teacher's work, the processing state and the measured speeds.  The record's
content is each store's own; how the file is written, and what happens to a file this app cannot
use, is one code path here, chosen by the store's :class:`RecordPolicy`.

A store keeps its bytes on disk.  ``indent``, ``keys_sorted`` and ``ensure_ascii`` are what its
files were written with, so this version writes the same bytes as the one before it and an older
app reads them.

What a file this app cannot use gets is the store's decision, because the stores hold different
things: a result that can be made again is worth nothing next to the file in the way, while the
teacher's own work must survive whatever this version can make of it.

- A file that is not a JSON object at all is either left where it is (:class:`Damaged`) or moved
  beside it, so it can be looked at and is not read again.
- A file another version wrote — or, for a policy that refuses, one that cannot be opened right
  now — is read as nothing, and a write over it either goes ahead, is refused with
  :class:`RecordKeptError`, or copies the file to ``<name>.bak`` first (:class:`Newer`).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
import json
import logging
from pathlib import Path
import shutil

from ..atomic_file import write_text_atomic
from ..messages import kind_of

__all__ = [
    "Damaged",
    "JsonRecordFile",
    "Newer",
    "Record",
    "RecordKeptError",
    "RecordPolicy",
    "RecordState",
]

_logger = logging.getLogger(__name__)


class RecordState(StrEnum):
    """What a read of a record file found."""

    MISSING = "missing"
    """Nothing is stored here: there is no file."""

    READ = "read"
    """The file holds a record of a version this app reads."""

    DAMAGED = "damaged"
    """The file holds no JSON object this app can read as a record."""

    FOREIGN = "foreign"
    """Another version of the app wrote it."""

    LOCKED = "locked"
    """It cannot be opened or moved aside right now: another program holds it (see ``error``)."""


class Damaged(StrEnum):
    """What a file that holds no record at all gets."""

    IGNORED = "ignored"
    """Left where it is and logged; a write replaces it."""

    SET_ASIDE = "set aside"
    """Moved beside it.  One that cannot be moved is read as :attr:`RecordState.LOCKED`, and the
    store must not write over it: :meth:`JsonRecordFile.write` does not check."""


class Newer(StrEnum):
    """What a write does over a record another version of the app wrote."""

    IGNORED = "ignored"
    """It is written over: what is there can be made again."""

    REFUSED = "refused"
    """It is left as it is and the write raises :class:`RecordKeptError`."""

    KEPT_ASIDE = "kept aside"
    """It is copied to ``<name>.bak`` before it is written over."""


@dataclass(frozen=True)
class RecordPolicy:
    """How one store writes its record file, and what it does with a file it cannot use."""

    indent: int = 2
    """The indentation of the written JSON."""

    keys_sorted: bool = False
    """Whether the keys are sorted; without it they keep the record's own order."""

    ensure_ascii: bool = True
    """Whether non-ASCII characters are escaped; a record holding a text keeps them."""

    version_key: str = ""
    """The key the record's version sits under; empty when the record carries none."""

    versions: tuple[int | str, ...] = ()
    """The versions this app reads as its own."""

    upgrade: Callable[[dict], dict] | None = None
    """What a record of an older version is read as, before the version is checked."""

    damaged: Damaged = Damaged.IGNORED
    newer: Newer = Newer.IGNORED


@dataclass(frozen=True)
class Record:
    """What a read of a record file found."""

    data: dict | None
    """The record as stored, or ``None`` when the file holds none this app can use."""

    state: RecordState

    error: OSError | None = None
    """Why a :attr:`RecordState.LOCKED` file could not be read or moved aside."""


class RecordKeptError(OSError):
    """The file this app cannot use stays as it is, so nothing was written over it.

    A store maps it to what it tells the teacher: ``locked`` says whether the file could not be
    opened right now or was written by a newer version of the app.
    """

    def __init__(self, path: Path, *, locked: bool) -> None:
        super().__init__(f"{path} holds what this version does not read")
        self.path = path
        self.locked = locked


class JsonRecordFile:
    """One JSON file holding one store's record, read and written by that store's policy."""

    def __init__(self, path: Path, policy: RecordPolicy) -> None:
        self._path = path
        self._policy = policy

    @property
    def path(self) -> Path:
        """The file the record is read from and written to."""
        return self._path

    def read(self) -> Record:
        """Return what the file holds, doing to it what the policy says."""
        try:
            text = self._path.read_text(encoding="utf-8")
        except FileNotFoundError:  # nothing stored here yet
            return Record(None, RecordState.MISSING)
        except UnicodeDecodeError as exc:
            _logger.warning("%s holds no record: %s", self._path, kind_of(exc))
            return self._damaged()
        except OSError as exc:
            _logger.warning("Cannot read %s now: %s", self._path, kind_of(exc))
            return Record(None, RecordState.LOCKED, exc)
        data = self._parse(text)
        if data is None:
            return self._damaged()
        if not self._is_readable(data):
            _logger.info("%s holds a record another version of the app wrote", self._path)
            return Record(None, RecordState.FOREIGN)
        return Record(data, RecordState.READ)

    def write(self, data: dict) -> None:
        """Write *data* as the record, atomically, as the policy asks.

        Raises:
            RecordKeptError: the policy refuses to write over the file there, or over one that
                cannot be opened right now.
        """
        self._clear_the_way()
        write_text_atomic(
            self._path,
            json.dumps(
                data,
                ensure_ascii=self._policy.ensure_ascii,
                indent=self._policy.indent,
                sort_keys=self._policy.keys_sorted,
            ),
        )

    def set_aside(self) -> None:
        """Move the file beside itself, so it is not read again and not lost.

        Raises:
            OSError: the file cannot be moved; it then stays where it is.
        """
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        beside = self._path.with_name(f"{self._path.name}.broken-{stamp}")
        self._path.replace(beside)
        _logger.info("Kept the unreadable file %s as %s", self._path, beside)

    # ── the policy's decisions ─────────────────────────────────────────────

    def _parse(self, text: str) -> dict | None:
        """Return the record *text* holds, under the names this version reads, or ``None``."""
        try:
            raw = json.loads(text)
        except ValueError as exc:
            _logger.warning("%s holds no record: %s", self._path, kind_of(exc))
            return None
        if not isinstance(raw, dict):
            _logger.warning("%s holds no record: not a JSON object", self._path)
            return None
        if self._policy.upgrade is None:
            return raw
        return self._policy.upgrade(raw)

    def _is_readable(self, data: dict) -> bool:
        """Whether *data* is a version of the record this app reads."""
        if not self._policy.versions:
            return True
        return data.get(self._policy.version_key) in self._policy.versions

    def _damaged(self) -> Record:
        """Give a file that holds no record what the policy says it gets."""
        if self._policy.damaged is not Damaged.SET_ASIDE:
            return Record(None, RecordState.DAMAGED)
        try:
            self.set_aside()
        except OSError as exc:
            # It could not be moved: it stays where it is, and nothing is written over it.
            _logger.warning("Cannot set %s aside: %s", self._path, kind_of(exc))
            return Record(None, RecordState.LOCKED, exc)
        return Record(None, RecordState.DAMAGED)

    def _clear_the_way(self) -> None:
        """Do to the file a write is about to replace what the policy says it gets.

        Raises:
            RecordKeptError: the file holds another version's record, or one that cannot be
                opened right now, and the policy refuses to write over it.
        """
        if self._policy.newer is Newer.IGNORED:
            return
        try:
            text = self._path.read_text(encoding="utf-8")
        except FileNotFoundError:  # nothing to keep
            return
        except UnicodeDecodeError:  # not text at all: no other version's record to keep
            return
        except OSError as exc:
            raise RecordKeptError(self._path, locked=True) from exc
        data = self._parse(text)
        if data is None or self._is_readable(data):
            return
        if self._policy.newer is Newer.REFUSED:
            raise RecordKeptError(self._path, locked=False)
        backup = self._path.with_name(self._path.name + ".bak")
        try:
            shutil.copy2(self._path, backup)
        except OSError as exc:
            _logger.warning("Cannot keep %s as %s: %s", self._path, backup, kind_of(exc))
        else:
            _logger.info("Kept the record of another version as %s", backup)
