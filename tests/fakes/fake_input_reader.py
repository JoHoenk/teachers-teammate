"""An input reader that answers what a test scripted, and records what it was asked.

The real reader walks a folder, opens a PDF for its page count and its text layer, and hashes a
file's bytes.  A test that is about what a run does with those answers hands them in here instead,
and reads back which file was loaded, counted, hashed or asked about.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from teachers_teammate.application.ports import InputReader
from teachers_teammate.domain.input_payload import SUPPORTED_SUFFIXES, InputPayload

if TYPE_CHECKING:
    from teachers_teammate.config import Config, OcrConfig
    from teachers_teammate.domain.pdf_text_layer import PdfTextLayerMode


class FakeInputReader:
    """The files of a made-up folder, and the pages or the text a made-up file holds."""

    def __init__(  # noqa: PLR0913  # one keyword per answer a test scripts
        self,
        files: Sequence[Path] = (),
        *,
        suffixes: Collection[str] = SUPPORTED_SUFFIXES,
        payload: InputPayload | None = None,
        page_counts: dict[Path, int | None] | None = None,
        text_layers: dict[Path, bool] | None = None,
        hashes: dict[Path, str] | None = None,
        unreadable: Collection[Path] = (),
        gone: Collection[Path] = (),
        stamps: dict[Path, tuple[int, int]] | None = None,
    ) -> None:
        self._files = list(files)
        self._suffixes = frozenset(suffixes)
        self._payload = payload
        self._page_counts = page_counts or {}
        self._text_layers = text_layers or {}
        self._hashes = hashes or {}
        self._stamps = stamps or {}
        self._unreadable = frozenset(unreadable)
        self._gone = frozenset(gone)
        #: The configs a folder was asked about, in the order the run asked.
        self.folders_asked: list[Config] = []
        #: The file of every :meth:`load`, with the settings it was read under.
        self.loaded: list[tuple[Path, OcrConfig]] = []
        #: Every file whose page count was asked for.
        self.counted: list[Path] = []
        #: Every file that was asked whether it carries a text layer, and in which mode.
        self.layers_asked: list[tuple[Path, PdfTextLayerMode]] = []
        #: Every file that was hashed.
        self.hashed: list[Path] = []
        #: Every file that was asked whether it is still there.
        self.presence_asked: list[Path] = []
        #: Every file whose stamp was asked for.
        self.stamped: list[Path] = []

    def files(self, config: Config) -> list[Path]:
        """Return the files this fake was given, recording the folder it was asked about."""
        self.folders_asked.append(config)
        return list(self._files)

    def files_below(self, input_dir: Path, *, recursive: bool) -> list[Path]:
        """Return the files this fake was given below *input_dir*."""
        return [file for file in self._files if input_dir in file.parents]

    def suffixes(self) -> frozenset[str]:
        """Return the input suffixes this fake accepts."""
        return self._suffixes

    def load(self, file: Path, *, tmp_dir: Path, ocr: OcrConfig) -> InputPayload:
        """Return the payload this fake was given, recording the file and its settings."""
        self.loaded.append((file, ocr))
        if self._payload is None:
            raise AssertionError(f"the test loads no file, but {file.name} was loaded")
        return self._payload

    def page_count(self, file: Path) -> int | None:
        """Return the page count this fake was given for *file*."""
        self.counted.append(file)
        return self._page_counts.get(file, 1)

    def has_text_layer(self, file: Path, mode: PdfTextLayerMode) -> bool:
        """Return whether *file* was told to carry a text layer; ``True`` unless told otherwise."""
        self.layers_asked.append((file, mode))
        if file in self._unreadable:
            raise RuntimeError(f"{file.name} cannot be read")
        return self._text_layers.get(file, True)

    def content_hash(self, file: Path) -> str:
        """Return the hash this fake was given for *file*, or one made from its name."""
        self.hashed.append(file)
        return self._hashes.get(file, f"hash of {file.name}")

    def is_present(self, file: Path) -> bool:
        """Return whether *file* was told to be there; there unless the test said it is gone."""
        self.presence_asked.append(file)
        return file not in self._gone

    def stamp(self, file: Path) -> tuple[int, int] | None:
        """Return a stamp this fake was given for *file*, ``None`` when it was told it is gone."""
        self.stamped.append(file)
        if file in self._gone:
            return None
        return self._stamps.get(file, (1, 1))


def as_input_reader(reader: FakeInputReader) -> InputReader:
    """Return *reader* as the port the services take, so the type checker holds the fake to it."""
    return reader
