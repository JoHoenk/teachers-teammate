"""An output writer that writes nothing, and keeps what it was asked to write.

The real writer makes a Word file or a text file in the teacher's folder.  A test that is about
what a run or an export hands over reads the :class:`OutputDocument` here instead of the file.
"""

from __future__ import annotations

from pathlib import Path

from teachers_teammate.application.ports import DocumentWriter
from teachers_teammate.domain.output_document import OutputDocument


class FakeDocumentWriter:
    """Keeps every output document it is given, in the order it was given them."""

    def __init__(self, *, error: Exception | None = None) -> None:
        #: The documents written, each one as the run or the export built it.
        self.written: list[OutputDocument] = []
        #: Raised by every write instead of keeping the document, for a test of a failure.
        self.error = error
        #: Every folder a run asked for before it started; none is created.
        self.folders: list[Path] = []

    def prepare_folder(self, folder: Path) -> None:
        """Keep *folder*; it is not created."""
        self.folders.append(folder)

    def write(self, document: OutputDocument) -> None:
        """Keep *document*; the file it names is not written.

        Raises:
            Exception: the test's own failure, when it set one.
        """
        if self.error is not None:
            raise self.error
        self.written.append(document)

    @property
    def words(self) -> list[OutputDocument]:
        """Return the Word documents written, in order."""
        return [document for document in self.written if document.kind == "word"]

    @property
    def texts(self) -> list[OutputDocument]:
        """Return the text files written, in order."""
        return [document for document in self.written if document.kind == "text"]


def as_document_writer(writer: FakeDocumentWriter) -> DocumentWriter:
    """Return *writer* as the port the services take, so the type checker holds the fake to it."""
    return writer
