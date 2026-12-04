"""The results a run stores, folder by folder: the state of its documents and their pages.

Adapter of :class:`~teachers_teammate.application.ports.ResultCache`.  A run asks for the cache
of the output folder it writes into, a reader for that folder's documents alone, and *Delete
stored results* for the root they all live under.
"""

from __future__ import annotations

from pathlib import Path

from ..application.ports import DocumentCache, OutputCache
from ..domain.storage import StorageRoot
from .preview_image_store import PreviewImageStore
from .state_repository import StateRepository
from .storage_root import artifacts_root, resolve_artifact_dir, resolve_storage_root


class ResultFolders:
    """The cache of every output folder: one state record per document, its pages beside it."""

    def for_output(self, output_dir: Path, *, debug: bool) -> OutputCache:
        """Return the cache of *output_dir*, its folder created."""
        folder = resolve_artifact_dir(output_dir)
        folder.mkdir(parents=True, exist_ok=True)
        return OutputCache(
            documents=self._documents_of_folder(folder),
            pages=PreviewImageStore(folder, keep_debug=debug),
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
        return artifacts_root()

    def _documents_of_folder(self, folder: Path) -> DocumentCache:
        """Return the store of the documents kept in *folder*."""
        return StateRepository(folder / "state")
