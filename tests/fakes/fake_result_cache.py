"""The results of earlier runs, over the stores a test hands in.

The real cache keeps a state record and its page images in a folder per output folder, under the
storage root.  A test hands in the stores its documents live in, and a folder its results are
said to live under, so what a run writes and what *Delete stored results* finds are the test's.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from teachers_teammate.application.ports import (
    DocumentCache,
    OutputCache,
    PreviewPages,
    ResultCache,
)
from teachers_teammate.domain.storage import StorageRoot, StoredSummary
from teachers_teammate.exceptions import StorageResolutionError


class FakePreviewPages:
    """The pages of one output folder, kept in a folder the test can read."""

    def __init__(self, folder: Path | None = None) -> None:
        self.folder = folder or Path()
        #: Every preview image that was stored, with the document it belongs to.
        self.previews: list[tuple[str, Path]] = []
        #: Every set of pages that was stored, with the document it belongs to.
        self.pages: list[tuple[str, tuple[Path, ...]]] = []
        #: Every document whose preview files were deleted.
        self.deleted: list[str] = []
        #: How often the intermediate images were cleaned up.
        self.cleanups = 0

    def persist_preview_image(self, *, stem: str, source_path: Path) -> Path:
        """Record the preview of *stem*, and return where it would be stored."""
        self.previews.append((stem, source_path))
        return self.folder / f"{stem}_preprocessed.png"

    def persist_page_images(self, *, stem: str, sources: Sequence[Path]) -> list[Path]:
        """Record the pages of *stem*, and return where they would be stored."""
        self.pages.append((stem, tuple(sources)))
        return [self.folder / f"{stem}_p{number}.png" for number, _ in enumerate(sources, start=1)]

    def persist_original_images(self, *, stem: str, sources: Sequence[Path]) -> list[Path]:
        """Record the pages as they were scanned, and return where they would be stored."""
        return [self.folder / f"{stem}_original.pdf" for _ in sources]

    def prune_original_images(self, stem: str, *, keep: Sequence[Path] = ()) -> None:
        """Keep everything: a fake has no files to delete."""

    def delete_preview_artifacts(
        self,
        preview_img: str,
        source_image: str,
        original_img: str = "",
        page_images: Sequence[str] = (),
        original_images: Sequence[str] = (),
    ) -> None:
        """Record that the preview files of one state were deleted."""
        self.deleted.append(preview_img or source_image)

    def cleanup_intermediate_images(self, *, keep_prepared_pages: bool = False) -> None:
        """Count the cleanup; a fake has no files to delete."""
        self.cleanups += 1


class FakeResultCache:
    """One cache for every output folder, over the stores a test hands in."""

    def __init__(
        self,
        documents: DocumentCache,
        *,
        pages: PreviewPages | None = None,
        root: Path | None = None,
        folder: Path | None = None,
    ) -> None:
        #: The store of every output folder's documents, as the test handed it in.
        self.documents = documents
        #: The pages of every output folder, as the test handed them in.
        self.pages = pages or FakePreviewPages()
        self._root = root
        self._folder = folder or Path()
        #: Every output folder a run asked a cache for, and whether the run was to be looked at.
        self.asked: list[tuple[Path, bool]] = []
        #: Every output folder a reader asked the documents of: a read creates no folder.
        self.reads: list[Path] = []
        #: How often *Delete stored results* emptied it.
        self.deletes = 0

    def for_output(self, output_dir: Path, *, debug: bool) -> OutputCache:
        """Return the stores this fake was given, recording the folder it was asked about."""
        self.asked.append((output_dir, debug))
        return OutputCache(documents=self.documents, pages=self.pages, folder=self._folder)

    def documents_of(self, output_dir: Path) -> DocumentCache:
        """Return the documents this fake was given, recording the read."""
        self.reads.append(output_dir)
        return self.documents

    def storage(self) -> StorageRoot:
        """Return the storage root this fake was given.

        Raises:
            StorageResolutionError: the test gave no folder, as a computer without a writable one.
        """
        if self._root is None:
            raise StorageResolutionError("the test gave no folder for stored results")
        return StorageRoot(path=self._root, source="test")

    def root(self) -> Path:
        """Return the folder this fake was given.

        Raises:
            StorageResolutionError: the test gave no folder, as a computer without a writable one.
        """
        if self._root is None:
            raise StorageResolutionError("the test gave no folder for stored results")
        return self._root

    def summary(self) -> StoredSummary:
        """Return nothing stored: a fake keeps no files."""
        return StoredSummary(documents=0, bytes_taken=0)

    def delete(self) -> None:
        """Count the deletion; a fake has no files to delete."""
        self.deletes += 1

    def expire(self, cutoff: float) -> int:
        """Expire nothing: a fake has no files."""
        return 0


def as_result_cache(cache: FakeResultCache) -> ResultCache:
    """Return *cache* as the port the services take, so the type checker holds the fake to it."""
    return cache
