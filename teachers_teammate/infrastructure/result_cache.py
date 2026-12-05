"""The results a run stores, folder by folder: the state of its documents and their pages.

Adapter of :class:`~teachers_teammate.application.ports.ResultCache`.  A run asks for the cache
of the output folder it writes into, a reader for that folder's documents alone, and *Delete
stored results* and the retention for all of them.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
import logging
from pathlib import Path

from ..application.ports import DocumentCache, OutputCache, PreviewPages
from ..domain.storage import StorageRoot, StoredSummary
from ..messages import kind_of
from .storage_root import artifacts_root, resolve_artifact_dir, resolve_storage_root
from .stored_files import bytes_of, files_under, remove_tree

__all__ = ["ResultFolders"]

_logger = logging.getLogger(__name__)

#: The folder inside a run's cache that holds the state records; the previews sit beside it.
_STATE_FOLDER = "state"


class ResultFolders:
    """The cache of every output folder: one state record per document, its pages beside it."""

    def __init__(
        self,
        *,
        documents: Callable[[Path], DocumentCache],
        pages: Callable[..., PreviewPages],
        root: Callable[[], Path] = artifacts_root,
    ) -> None:
        #: Builds the store of one folder's documents, and the store of its preview pages.
        self._documents_store = documents
        self._pages_store = pages
        self._root = root

    def for_output(self, output_dir: Path, *, debug: bool) -> OutputCache:
        """Return the cache of *output_dir*, its folder created."""
        folder = resolve_artifact_dir(output_dir)
        folder.mkdir(parents=True, exist_ok=True)
        return OutputCache(
            documents=self._documents_of_folder(folder),
            pages=self._pages_store(folder, keep_debug=debug),
            folder=folder,
        )

    def documents_of(self, output_dir: Path) -> DocumentCache:
        """Return the documents of *output_dir*; a folder that is not there reads as empty."""
        return self._documents_of_folder(resolve_artifact_dir(output_dir))

    def storage(self) -> StorageRoot:
        """Return the storage root, and what selected it, for the run's banner."""
        return resolve_storage_root()

    def root(self) -> Path:
        """Return the folder every output folder's cache is kept under."""
        return self._root()

    def summary(self) -> StoredSummary:
        """Return the documents that have a state record, and the bytes of every stored file."""
        documents = 0
        size = 0
        for path in files_under(self._root()):
            size += bytes_of(path)
            if path.parent.name == _STATE_FOLDER and path.suffix == ".json":
                documents += 1
        return StoredSummary(documents=documents, bytes_taken=size)

    def delete(self) -> None:
        """Delete every output folder's cache."""
        remove_tree(self._root())

    def expire(self, cutoff: float) -> int:
        """Delete the documents whose state record was last written before *cutoff*.

        A document's previews go with its state record.
        """
        return sum(1 for record in self._state_files() if self._expire_document(record, cutoff))

    def _documents_of_folder(self, folder: Path) -> DocumentCache:
        """Return the store of the documents kept in *folder*."""
        return self._documents_store(folder / _STATE_FOLDER)

    def _state_files(self) -> Iterator[Path]:
        """Return the state record of every stored document."""
        root = self._root()
        if not root.is_dir():
            return
        for folder in sorted(root.glob(f"*/{_STATE_FOLDER}")):
            yield from sorted(folder.glob("*.json"))

    def _expire_document(self, state_file: Path, cutoff: float) -> bool:
        """Delete one document's result if it was last written before *cutoff*.

        Returns:
            ``True`` when its state record was deleted, so the caller can count it.
        """
        try:
            if state_file.stat().st_mtime >= cutoff:
                return False
            state_file.unlink()
        except OSError as exc:
            _logger.warning("Cannot delete the stored result %s: %s", state_file, kind_of(exc))
            return False
        for preview in self._previews_of(state_file):
            try:
                preview.unlink(missing_ok=True)
            except OSError as exc:
                _logger.warning("Cannot delete the stored preview %s: %s", preview, kind_of(exc))
        return True

    @staticmethod
    def _previews_of(state_file: Path) -> list[Path]:
        """Return the preview images of the document *state_file* belongs to.

        They are named after the state record's stem and sit beside the state folder
        (``<stem>_preprocessed.png``, ``<stem>_p2.png``, ``<stem>_original.pdf``, …).  Matched on
        the whole name rather than with a glob, so a stem with pattern characters stays a name.
        """
        folder = state_file.parent.parent
        prefix = f"{state_file.stem}_"
        try:
            entries = list(folder.iterdir())
        except OSError as exc:
            _logger.warning("Cannot list the stored files of %s: %s", state_file.name, kind_of(exc))
            return []
        return [entry for entry in entries if entry.is_file() and entry.name.startswith(prefix)]
