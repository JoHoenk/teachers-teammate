"""The compared proofreading results on disk: one file per text and model.

``<cache>/compare/<text hash>/<key>.json``.  One folder per text, so every model that answered
about it sits together and deleting one text's results is deleting one folder; one file per
answer, so a result is written and replaced on its own.  A model the teacher runs again
keeps both answers: the second one is ``<key>~2.json`` beside the first.

The cache is the right place: a result holds student text but no decision, and asking the same
model the same question again gives it back.  ``StoredResults`` counts it, *Delete stored
results* removes it and the retention expires it, through the *StoredFiles* port.

A file of another shape, of a newer app, or one that cannot be read right now (another program
holds it) is no result: the window shows the model as not run and the answer can be made again,
which is cheaper than a wrong answer shown as one of the model's.
"""

from __future__ import annotations

import logging
from pathlib import Path
import threading

from ..domain.proofreading.compared_result import ComparedResult, key_of_stem, stem_of
from ..domain.storage import StoredSummary
from ..messages import kind_of
from .json_record_file import JsonRecordFile, RecordPolicy
from .stored_files import bytes_of, files_under, remove_tree

__all__ = ["CompareStore"]

_logger = logging.getLogger(__name__)

#: The bytes of a stored result: one indented level, keys sorted, a text kept as it is.  There is
#: no version key — a result of another shape is no result, which ``ComparedResult.from_dict``
#: decides.  A file that cannot be read is left where it is: the answer is made again.
_POLICY = RecordPolicy(indent=1, keys_sorted=True, ensure_ascii=False)


class CompareStore:
    """Reads and writes the compared proofreading results, one file per text and model."""

    def __init__(self, root: Path) -> None:
        self._root_folder = root
        #: One writer at a time: the comparison runs models one after another on a worker thread
        #: while the window asks what is stored.
        self._lock = threading.RLock()

    @property
    def root(self) -> Path:
        """The folder this store keeps its folders in."""
        return self._root_folder

    def results(self, text_sha: str) -> dict[str, ComparedResult]:
        """Return every stored answer about the text *text_sha*, by the name of its file.

        A model that answered twice has two entries: ``key`` and ``key~2``.
        """
        folder = self._folder(text_sha)
        with self._lock:
            try:
                paths = sorted(folder.glob("*.json"))
            except OSError as exc:
                _logger.warning("Cannot list the compared results in %s: %s", folder, kind_of(exc))
                return {}
        found: dict[str, ComparedResult] = {}
        for path in paths:
            result = self._read(path)
            if result is not None:
                found[result.stem] = result
        return found

    def load(self, text_sha: str, key: str, repeat: int = 0) -> ComparedResult | None:
        """Return the stored answer of the settings *key* and its run *repeat* about the text."""
        return self._read(self._file(text_sha, key, repeat))

    def save(self, result: ComparedResult) -> None:
        """Write *result*, replacing a stored answer of the same settings, text and run.

        Raises:
            OSError: the file cannot be written; the caller shows the model as failed.
        """
        path = self._folder(result.text_sha) / f"{result.stem}.json"
        with self._lock:
            JsonRecordFile(path, _POLICY).write(result.to_dict())

    def summary(self) -> StoredSummary:
        """Return the bytes of the stored answers; a compared proofreading is no document."""
        size = sum(bytes_of(path) for path in files_under(self._root_folder))
        return StoredSummary(documents=0, bytes_taken=size)

    def delete(self) -> None:
        """Delete every stored answer."""
        with self._lock:
            remove_tree(self._root_folder)

    def expire(self, cutoff: float) -> int:
        """Delete the answers written before *cutoff*; return how many went.

        One folder per text: it goes with the last answer in it, so a text the teacher compared
        leaves nothing behind.
        """
        root = self._root_folder
        if not root.is_dir():
            return 0
        try:
            folders = sorted(folder for folder in root.iterdir() if folder.is_dir())
        except OSError as exc:
            _logger.warning("Cannot list the compared results in %s: %s", root, kind_of(exc))
            return 0
        gone = 0
        with self._lock:
            for folder in folders:
                gone += self._expire_answers(folder, cutoff)
                if self._is_empty(folder):
                    remove_tree(folder)
        return gone

    @staticmethod
    def _expire_answers(folder: Path, cutoff: float) -> int:
        """Delete each model's answers in *folder* once its newest was written before *cutoff*.

        A model's answers go together: one left behind would read as its first, or leave a gap in
        the numbers of its runs.
        """
        models: dict[str, list[tuple[Path, float]]] = {}
        for path in sorted(folder.glob("*.json")):
            try:
                written = path.stat().st_mtime
            except OSError as exc:
                _logger.warning("Cannot read the compared result %s: %s", path, kind_of(exc))
                written = float("inf")  # keeps this model's answers: none of them goes alone
            models.setdefault(key_of_stem(path.stem), []).append((path, written))
        gone = 0
        for answers in models.values():
            if max(written for _path, written in answers) >= cutoff:
                continue
            for path, _written in answers:
                try:
                    path.unlink(missing_ok=True)
                except OSError as exc:
                    _logger.warning("Cannot delete the compared result %s: %s", path, kind_of(exc))
                    continue
                gone += 1
        return gone

    @staticmethod
    def _is_empty(folder: Path) -> bool:
        """Return whether *folder* holds nothing any more."""
        try:
            return not any(folder.iterdir())
        except OSError as exc:
            _logger.debug("Cannot read the stored folder %s: %s", folder, kind_of(exc))
            return False

    def _folder(self, text_sha: str) -> Path:
        """Return the folder of the text *text_sha*."""
        return self._root_folder / text_sha

    def _file(self, text_sha: str, key: str, repeat: int) -> Path:
        """Return the file of one answer of the settings *key* about the text *text_sha*."""
        return self._folder(text_sha) / f"{stem_of(key, repeat)}.json"

    @staticmethod
    def _read(path: Path) -> ComparedResult | None:
        """Return the result stored at *path*, or ``None`` when there is none to read."""
        data = JsonRecordFile(path, _POLICY).read().data
        if data is None:  # nothing stored for this model yet, or nothing this version reads
            return None
        result = ComparedResult.from_dict(data)
        if result is None:
            _logger.warning("Ignoring the compared result %s: not a result of this app", path)
        return result
