"""The files a run reads: which ones a folder holds, and what one of them holds.

Adapter of :class:`~teachers_teammate.application.ports.InputFolder` and
:class:`~teachers_teammate.application.ports.InputFile`, over the file discovery, the input
providers that read a PDF, an image or a text file, and the hash a document is keyed by.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from ..domain.pdf_text_layer import PdfTextLayerMode
from .file_discovery import FileDiscovery
from .input_provider_factory import InputOptions, get_input_provider, supported_suffixes
from .input_providers import pdf_has_text_layer, pdf_page_count
from .state_repository import compute_file_hash

if TYPE_CHECKING:
    from ..config import Config, OcrConfig
    from ..domain.input_payload import InputPayload


class InputFiles:
    """The input files of this computer, and the pages or the text one of them holds."""

    def __init__(self, discovery: FileDiscovery | None = None) -> None:
        self._discovery = discovery or FileDiscovery()

    def files(self, config: Config) -> list[Path]:
        """Return the input files of *config*, in the order the queue shows them."""
        return self._discovery.collect_input_files(config)

    def files_below(self, input_dir: Path, *, recursive: bool) -> list[Path]:
        """Return the input files below *input_dir*, without a run's settings."""
        return self._discovery.collect_input_files_from_dir(input_dir, recursive)

    def suffixes(self) -> frozenset[str]:
        """Return every input suffix the app accepts."""
        return supported_suffixes()

    def load(self, file: Path, *, tmp_dir: Path, ocr: OcrConfig) -> InputPayload:
        """Read *file* into its pages or its text, writing the pages into *tmp_dir*."""
        options = InputOptions.from_ocr(ocr)
        return get_input_provider(file.suffix, tmp_dir=tmp_dir, options=options).load(file)

    def page_count(self, file: Path) -> int | None:
        """Return how many pages *file* has, or ``None`` when it cannot be read.

        An image or a text file is one page; a PDF as many as it has.
        """
        if file.suffix.lower() != ".pdf":
            return 1
        return pdf_page_count(file)

    def has_text_layer(self, file: Path, mode: PdfTextLayerMode) -> bool:
        """Return whether *file* carries text that replaces reading its pages, in *mode*."""
        return pdf_has_text_layer(file, mode)

    def content_hash(self, file: Path) -> str:
        """Return the hash of *file*'s bytes: the key of the teacher's work on it."""
        return compute_file_hash(file)

    def is_present(self, file: Path) -> bool:
        """Return whether *file* is still there."""
        return file.exists()

    def stamp(self, file: Path) -> tuple[int, int] | None:
        """Return *file*'s size and modification time in nanoseconds; ``None`` if unreadable."""
        try:
            stat = file.stat()
        except OSError:
            # A file that cannot be read has no stamp; the caller treats it as unknown.
            return None
        return stat.st_size, stat.st_mtime_ns
