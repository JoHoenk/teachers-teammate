"""The teacher's work on disk: one file per essay, in the data root.

The machine results live in the cache, which is per output folder and may be emptied; what the
teacher changed and decided must not go with it.  So their work has a store of its own under
``resolve_data_folder("work")``, keyed by the document's content (``compute_file_hash``): one
essay has one work wherever its results go and whatever it is called, and a changed file is
another essay.

One writer: the window, through ``DocumentCommands``.  Runs and the CLI only read.

Robustness is the point of the small print here.  A file written by a newer version of the app
is ignored and never overwritten — the older app does not know what it would lose.  A file that
is not a work file is moved aside rather than deleted, so a person can look at it; one that only
cannot be opened right now (another program holds it) is left alone and no write goes over it.
An empty work deletes its file, so the folder holds only what the teacher really did.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
import logging
from pathlib import Path
import threading

from ..domain.teacher_work import TeacherWork, WorkTooNewError
from ..messages import kind_of, work_saved_by_newer_version
from .json_record_file import Damaged, JsonRecordFile, Newer, RecordPolicy, RecordState
from .stored_files import empty_folder

__all__ = ["TeacherWorkStore"]

_logger = logging.getLogger(__name__)

#: The bytes of a stored work: two indented levels, the record's own key order, a text kept as it
#: is.  A file that is not a work file at all is moved aside, so a person can look at it; one that
#: cannot be opened right now is never written over.  The version is a field of the record itself,
#: so which work files this app reads is ``TeacherWork.from_dict``'s answer, not the policy's.
_POLICY = RecordPolicy(ensure_ascii=False, damaged=Damaged.SET_ASIDE, newer=Newer.REFUSED)


class TeacherWorkStore:
    """Reads and writes the teacher's work, one file per essay."""

    def __init__(self, root: Path) -> None:
        self._root = root
        #: Hashes whose file was written by a newer version: a write would lose what it holds.
        self._too_new: set[str] = set()
        #: One writer at a time: the window writes from the GUI thread and from background
        #: tasks, and a read-modify-write must not interleave.
        self._lock = threading.RLock()

    @property
    def root(self) -> Path:
        """The folder this store keeps its files in."""
        return self._root

    def delete_all(self) -> None:
        """Delete every file of work; the folder stays for the next correction."""
        with self._lock:
            empty_folder(self._root)

    def path_for(self, source_hash: str) -> Path:
        """Return the file of the essay whose content hash is *source_hash*."""
        return self._root / f"{source_hash}.json"

    def load(self, source_hash: str) -> TeacherWork | None:
        """Return the work of *source_hash*, or ``None`` when there is none to use.

        A file of a newer version is ignored (and remembered, so a write is refused); a file
        that is not a work file is moved aside and treated as absent.  A file that cannot be
        read *now* (another program holds it open) is neither moved nor treated as a work: the
        answer is ``None`` for this call only, and :meth:`update` refuses to write over it.
        """
        try:
            return self._read(source_hash)
        except OSError as exc:
            _logger.debug("Cannot read the work of %s now: %s", source_hash, kind_of(exc))
            return None

    def update(
        self,
        source_hash: str,
        name: str,
        change: Callable[[TeacherWork], TeacherWork],
    ) -> TeacherWork:
        """Apply *change* to the work of *source_hash* and store the result.

        The work is loaded, changed and written under one lock, so two writes of one document
        cannot lose each other.  An empty result deletes the file; a result equal to the stored
        work writes nothing.

        Raises:
            WorkTooNewError: the file was written by a newer version of the app.
            OSError: the file cannot be read or written; nothing is written then, because what
                is on disk is not known.
        """
        with self._lock:
            # Read first: whether the file is too new is only known once it was read.
            held = self._read(source_hash)
            if source_hash in self._too_new:
                raise WorkTooNewError(work_saved_by_newer_version(name))
            changed = change(held or TeacherWork(source_hash=source_hash, name=name))
            if changed.empty:
                self.path_for(source_hash).unlink(missing_ok=True)
                return changed
            stored = replace(changed, source_hash=source_hash, name=name)
            if stored == held:
                return stored
            self._file(source_hash).write(stored.to_dict())
            return stored

    def _file(self, source_hash: str) -> JsonRecordFile:
        """Return the record file of the essay whose content hash is *source_hash*."""
        return JsonRecordFile(self.path_for(source_hash), _POLICY)

    def _read(self, source_hash: str) -> TeacherWork | None:
        """Return the work of *source_hash*; raise ``OSError`` for a file that cannot be read.

        Under the store's lock, so a read in this process never sees a write of it half done.
        """
        with self._lock:
            record = self._file(source_hash).read()
            if record.error is not None:
                # It cannot be opened or moved aside now: it is not a work, and no write goes
                # over it.
                raise record.error
            if record.state is RecordState.MISSING:
                self._too_new.discard(source_hash)
                return None
            if record.data is None:  # not a work file: it was moved aside
                return None
            try:
                work = TeacherWork.from_dict(record.data)
            except WorkTooNewError:
                self._too_new.add(source_hash)
                return None
            except ValueError:
                self._file(source_hash).set_aside()
                return None
            if work.source_hash != source_hash:
                # The file is named after its content; one that says otherwise is not this
                # essay's.
                self._file(source_hash).set_aside()
                return None
            self._too_new.discard(source_hash)
            return work
